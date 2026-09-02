"""Measure the quality-normalized efficiency of terminal-latent carrier directions.

For each low-frequency DCT direction u_j this diagnostic estimates:

    a_j -> b_j = u_j^T E_VAE(RGB(D_VAE(z0)))

from a clean cache, and the RGB MSE caused by a finite terminal displacement
along u_j.  A QIM bit with source-domain round-trip noise sigma_j needs a
spacing proportional to sigma_j for a target error rate, while its expected
local image cost is proportional to q_j * Delta_j^2.  The useful ranking is
therefore not SNR alone but roughly

    cost_proxy_j = q_j * (residual_std_j / |alpha_j|)^2.

This is still an identity/no-attack diagnostic.  It does not claim LPIPS,
security, or a global perceptual metric; RGB MSE is used here only to make the
next QIM carrier-selection ablation scientifically targeted.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from ctqim.injection.gaussian_transport import (
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
)
from ctqim.models.sd15 import SD15Runtime
from ctqim.models.sd35 import SD35Runtime

from .config import load_yaml, require
from .terminal_qim import _fit_scalar_roundtrip


def _chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


Runtime = SD15Runtime | SD35Runtime


def _runtime(config: dict[str, Any]) -> Runtime:
    architecture = str(require(config, "model").get("architecture", "sd15"))
    cls = SD35Runtime if architecture == "sd35" else SD15Runtime
    if architecture not in {"sd15", "sd35"}:
        raise ValueError(f"unsupported model architecture: {architecture}")
    return cls.load(
        model_path=require(config, "model", "path"),
        device=require(config, "runtime", "device"),
        dtype=require(config, "runtime", "dtype"),
        resolution=int(require(config, "model", "resolution")),
        steps=int(require(config, "model", "num_inference_steps")),
        guidance_scale=float(require(config, "model", "guidance_scale")),
        feature_pool_size=64,
        use_fp16_variant=bool(require(config, "model", "use_fp16_variant")),
    )


def _decode_in_chunks(runtime: Runtime, latents: torch.Tensor, *, decode_batch_size: int) -> torch.Tensor:
    pieces = [runtime.decode_terminal_tensors(piece) for piece in torch.split(latents, decode_batch_size, dim=0)]
    return torch.cat(pieces, dim=0)


def _estimate_rgb_quadratic_cost(
    *,
    runtime: Runtime,
    terminal_latents: np.ndarray,
    carrier_pool: np.ndarray,
    source_std: np.ndarray,
    sample_indices: np.ndarray,
    probe_multiplier: float,
    direction_batch_size: int,
    decode_batch_size: int,
) -> np.ndarray:
    """Estimate q_j = E[MSE(D(z+delta_j u_j),D(z))/delta_j^2] symmetrically."""
    if probe_multiplier <= 0:
        raise ValueError("probe multiplier must be positive")
    channels, height, width = terminal_latents.shape[1:]
    carrier_images = torch.from_numpy(carrier_pool.T.reshape(-1, channels, height, width).astype(np.float32))
    probe_steps = torch.from_numpy((probe_multiplier * source_std).astype(np.float32))
    sums = np.zeros(carrier_pool.shape[1], dtype=np.float64)
    counts = np.zeros(carrier_pool.shape[1], dtype=np.int64)

    for index_chunk in _chunks(sample_indices.tolist(), max(1, min(4, decode_batch_size))):
        base = torch.from_numpy(terminal_latents[np.asarray(index_chunk)].astype(np.float32, copy=False))
        reference = _decode_in_chunks(runtime, base, decode_batch_size=decode_batch_size)
        batch = base.shape[0]
        for start in range(0, carrier_pool.shape[1], direction_batch_size):
            stop = min(start + direction_batch_size, carrier_pool.shape[1])
            directions = carrier_images[start:stop]
            steps = probe_steps[start:stop]
            count = stop - start
            # [B,K,C,H,W] -> [B*K,C,H,W] for each symmetric perturbation.
            perturbation = steps.reshape(1, count, 1, 1, 1) * directions.reshape(1, count, channels, height, width)
            base_expanded = base.unsqueeze(1).expand(batch, count, channels, height, width)
            plus = (base_expanded + perturbation).reshape(batch * count, channels, height, width)
            minus = (base_expanded - perturbation).reshape(batch * count, channels, height, width)
            decoded_plus = _decode_in_chunks(runtime, plus, decode_batch_size=decode_batch_size)
            decoded_minus = _decode_in_chunks(runtime, minus, decode_batch_size=decode_batch_size)
            reference_expanded = reference.unsqueeze(1).expand(batch, count, *reference.shape[1:])
            plus_mse = ((decoded_plus.reshape(batch, count, *reference.shape[1:]) - reference_expanded) ** 2).mean(
                dim=(2, 3, 4)
            )
            minus_mse = ((decoded_minus.reshape(batch, count, *reference.shape[1:]) - reference_expanded) ** 2).mean(
                dim=(2, 3, 4)
            )
            normalized = (0.5 * (plus_mse + minus_mse) / (steps.reshape(1, count) ** 2)).cpu().numpy()
            sums[start:stop] += normalized.sum(axis=0)
            counts[start:stop] += batch
    if not np.all(counts > 0):
        raise RuntimeError("quality probe left carrier directions unmeasured")
    return sums / counts


def _tag(value: float) -> str:
    return f"{value:.4g}".replace(".", "p").replace("-", "m")


def _write_csv(
    path: Path,
    labels: Sequence[dict[str, int]],
    fit: dict[str, np.ndarray],
    q_values: dict[float, np.ndarray],
    cost_proxy: np.ndarray,
    selected: np.ndarray,
) -> None:
    fields = [
        "pool_index",
        "joint_selected",
        "channel",
        "frequency_h",
        "frequency_w",
        *fit.keys(),
        *[f"rgb_mse_per_latent_sq_probe_{_tag(value)}" for value in q_values],
        "qim_cost_proxy",
    ]
    selected_set = {int(index) for index in selected}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, label in enumerate(labels):
            row: dict[str, Any] = {
                "pool_index": index,
                "joint_selected": int(index in selected_set),
                **label,
                **{name: float(values[index]) for name, values in fit.items()},
                "qim_cost_proxy": float(cost_proxy[index]),
            }
            for multiplier, values in q_values.items():
                row[f"rgb_mse_per_latent_sq_probe_{_tag(multiplier)}"] = float(values[index])
            writer.writerow(row)


def run(config: dict[str, Any], *, output_override: str | None, overwrite: bool) -> Path:
    if require(config, "experiment", "attack") != "identity":
        raise ValueError("this entry point is intentionally limited to attack=identity")
    if require(config, "carrier", "family") != "low_frequency_dct":
        raise ValueError("only low_frequency_dct candidates are supported")

    run_dir = Path(output_override or require(config, "experiment", "output_root")) / str(
        require(config, "experiment", "name")
    )
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; use --overwrite to replace it")
        shutil.rmtree(run_dir)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)

    source_cache = Path(require(config, "experiment", "source_clean_roundtrip_cache"))
    with np.load(source_cache, allow_pickle=False) as cache:
        terminal = cache["calibration_terminal"].astype(np.float32, copy=False)
        observation = cache["calibration_observation"].astype(np.float32, copy=False)
    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    if tuple(terminal.shape[1:]) != latent_shape or tuple(observation.shape[1:]) != latent_shape:
        raise ValueError("source cache latent shape does not match model.latent_shape")
    channels, height, width = latent_shape

    runtime = _runtime(config)
    max_frequency = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    carrier_pool = make_low_frequency_dct_carriers(
        channels, height, width, max_frequency, include_dc=include_dc
    ).numpy()
    labels = low_frequency_dct_labels(channels, max_frequency, include_dc=include_dc)
    fit = _fit_scalar_roundtrip(terminal, observation, carrier_pool)
    estimated_source_noise = fit["residual_std"] / np.maximum(np.abs(fit["alpha"]), 1e-12)

    sample_count = int(require(config, "probe", "sample_count"))
    if sample_count <= 0 or sample_count > terminal.shape[0]:
        raise ValueError("probe.sample_count must be in [1, calibration cache size]")
    sample_indices = np.linspace(0, terminal.shape[0] - 1, sample_count, dtype=np.int64)
    probe_multipliers = [float(value) for value in require(config, "probe", "multipliers")]
    if not probe_multipliers or any(value <= 0 for value in probe_multipliers):
        raise ValueError("probe.multipliers must be a nonempty positive list")
    q_values: dict[float, np.ndarray] = {}
    for multiplier in probe_multipliers:
        q_values[multiplier] = _estimate_rgb_quadratic_cost(
            runtime=runtime,
            terminal_latents=terminal,
            carrier_pool=carrier_pool,
            source_std=fit["source_std"],
            sample_indices=sample_indices,
            probe_multiplier=multiplier,
            direction_batch_size=int(require(config, "runtime", "direction_batch_size")),
            decode_batch_size=int(require(config, "runtime", "decode_batch_size")),
        )
    selection_multiplier = float(require(config, "probe", "selection_multiplier"))
    if selection_multiplier not in q_values:
        raise ValueError("probe.selection_multiplier must appear in probe.multipliers exactly")
    cost_proxy = q_values[selection_multiplier] * estimated_source_noise**2
    valid = np.isfinite(cost_proxy) & (cost_proxy > 0) & np.isfinite(estimated_source_noise)
    candidate_indices = np.flatnonzero(valid)
    num_modes = int(require(config, "carrier", "num_modes"))
    if len(candidate_indices) < num_modes:
        raise RuntimeError("not enough valid quality-normalized carrier candidates")
    selected = candidate_indices[np.argsort(cost_proxy[candidate_indices], kind="stable")[:num_modes]]
    _write_csv(run_dir / "metrics" / "carrier_quality_probe.csv", labels, fit, q_values, cost_proxy, selected)
    selected_description = [
        {
            "pool_index": int(index),
            **labels[int(index)],
            **{name: float(values[int(index)]) for name, values in fit.items()},
            "estimated_source_noise": float(estimated_source_noise[int(index)]),
            "qim_cost_proxy": float(cost_proxy[int(index)]),
            **{
                f"rgb_mse_per_latent_sq_probe_{_tag(multiplier)}": float(values[int(index)])
                for multiplier, values in q_values.items()
            },
        }
        for index in selected
    ]
    np.savez_compressed(
        run_dir / "metrics" / "carrier_quality_probe.npz",
        selected_pool_indices=selected,
        source_std=fit["source_std"],
        alpha=fit["alpha"],
        beta=fit["beta"],
        residual_std=fit["residual_std"],
        estimated_source_noise=estimated_source_noise,
        cost_proxy=cost_proxy,
        **{f"q_probe_{_tag(multiplier)}": values for multiplier, values in q_values.items()},
    )
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "attack": "identity",
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "carrier": require(config, "carrier"),
        "probe": require(config, "probe"),
        "source_cache": str(source_cache),
        "sample_indices": [int(index) for index in sample_indices],
        "selected_carriers_by_qim_cost_proxy": selected_description,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "config.resolved.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "EVALUATION_COMPLETE").write_text("completed\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML terminal-carrier quality configuration")
    parser.add_argument("--output-root", default=None, help="Override experiment.output_root")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing same-name run directory")
    args = parser.parse_args()
    result = run(load_yaml(args.config), output_override=args.output_root, overwrite=args.overwrite)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
