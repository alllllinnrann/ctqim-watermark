"""No-attack terminal-latent QIM diagnostic with a one-VAE direct detector.

This entry point intentionally tests a narrow claim:

    terminal latent z0 -> QIM along selected orthogonal carriers -> VAE decode
    -> RGB/PIL quantization -> one VAE encode -> scalar affine correction
    -> QIM lattice-coset decision.

It does not use diffusion inversion, a U-Net reader, attacks, ECC, or a
learned high-dimensional decoder.  Carrier selection and affine calibration
use only a disjoint clean calibration split; QIM soft-score temperatures are
fit on a separate watermarked validation split and frozen for test reporting.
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

from ctqim.data.records import append_jsonl, save_images
from ctqim.injection.gaussian_transport import (
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
    project_latents,
)
from ctqim.injection.qim import qim_soft_scores, qim_transport, source_qim_symbols
from ctqim.metrics import psnr, summarize_channel, summarize_values
from ctqim.models.sd15 import SD15Runtime, make_initial_latents, make_prompts

from .config import load_yaml, require


def _chunks(items: Sequence[Any], size: int) -> Iterable[tuple[int, Sequence[Any]]]:
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def _records(split: str, count: int, *, seed: int, prompt_seed: int, offset: int) -> list[dict[str, Any]]:
    indices = list(range(offset, offset + count))
    prompts = make_prompts(indices, seed=prompt_seed)
    return [
        {
            "sample_id": f"{split}_{local_index:05d}",
            "split": split,
            "global_index": global_index,
            "seed": int(seed + global_index * 104729),
            "prompt": prompt,
        }
        for local_index, (global_index, prompt) in enumerate(zip(indices, prompts, strict=True))
    ]


def _source_noise(records: Sequence[dict[str, Any]], latent_shape: tuple[int, int, int]) -> torch.Tensor:
    return make_initial_latents(
        [int(record["seed"]) for record in records],
        channels=latent_shape[0],
        height=latent_shape[1],
        width=latent_shape[2],
    )


def _symbols_for_records(records: Sequence[dict[str, Any]], *, count: int, seed: int) -> np.ndarray:
    symbols = np.empty((len(records), count), dtype=np.int8)
    for row, record in enumerate(records):
        generator = np.random.default_rng(seed + int(record["global_index"]) * 1009)
        symbols[row] = generator.choice(np.asarray([-1, 1], dtype=np.int8), size=count)
    return symbols


def _relative_or_none(path: Path | None, root: Path) -> str | None:
    return None if path is None else path.relative_to(root).as_posix()


def _generate_clean_terminal_pairs(
    runtime: SD15Runtime,
    records: Sequence[dict[str, Any]],
    *,
    latent_shape: tuple[int, int, int],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return terminal z0 and RGB-quantized one-VAE-encode observations."""
    terminal_batches: list[np.ndarray] = []
    observation_batches: list[np.ndarray] = []
    for _, batch in _chunks(records, batch_size):
        source = _source_noise(batch, latent_shape)
        prompts = [str(record["prompt"]) for record in batch]
        terminal = runtime.denoise_to_terminal_latents(prompts, source)
        terminal_images, _ = runtime.decode_terminal_latents(terminal)
        observations, _ = runtime.encode_features(terminal_images)
        terminal_batches.append(terminal.numpy())
        observation_batches.append(observations.numpy())
    return np.concatenate(terminal_batches, axis=0), np.concatenate(observation_batches, axis=0)


def _fit_scalar_roundtrip(
    terminal_latents: np.ndarray,
    observed_latents: np.ndarray,
    carrier_pool: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit independent b_j = alpha_j a_j + beta_j regressions for a carrier pool."""
    source = terminal_latents.reshape(terminal_latents.shape[0], -1).astype(np.float64) @ carrier_pool
    observed = observed_latents.reshape(observed_latents.shape[0], -1).astype(np.float64) @ carrier_pool
    source_mean = source.mean(axis=0)
    observed_mean = observed.mean(axis=0)
    centered_source = source - source_mean
    centered_observed = observed - observed_mean
    source_variance = np.sum(centered_source**2, axis=0)
    alpha = np.sum(centered_source * centered_observed, axis=0) / np.maximum(source_variance, 1e-12)
    beta = observed_mean - alpha * source_mean
    residual = observed - (source * alpha + beta)
    source_std = np.std(source, axis=0, ddof=1)
    residual_std = np.std(residual, axis=0, ddof=1)
    observed_std = np.std(observed, axis=0, ddof=1)
    correlation = np.sum(centered_source * centered_observed, axis=0) / np.maximum(
        np.sqrt(source_variance * np.sum(centered_observed**2, axis=0)), 1e-12
    )
    signal_to_residual = np.abs(alpha) * source_std / np.maximum(residual_std, 1e-12)
    return {
        "alpha": alpha,
        "beta": beta,
        "source_std": source_std,
        "observed_std": observed_std,
        "residual_std": residual_std,
        "correlation": correlation,
        "signal_to_residual": signal_to_residual,
    }


def _select_carriers(fit: dict[str, np.ndarray], *, num_modes: int) -> np.ndarray:
    if num_modes <= 0 or num_modes > len(fit["alpha"]):
        raise ValueError("carrier.num_modes is outside the available pool")
    valid = (
        np.isfinite(fit["signal_to_residual"])
        & np.isfinite(fit["alpha"])
        & (np.abs(fit["alpha"]) > 1e-5)
        & (fit["source_std"] > 1e-6)
    )
    candidates = np.flatnonzero(valid)
    if len(candidates) < num_modes:
        raise RuntimeError("not enough non-degenerate observable terminal carrier candidates")
    ordered = candidates[np.argsort(-fit["signal_to_residual"][candidates], kind="stable")]
    return ordered[:num_modes]


def _write_pool_csv(
    path: Path,
    labels: Sequence[dict[str, int]],
    fit: dict[str, np.ndarray],
    selected: np.ndarray,
) -> None:
    selected_set = {int(value) for value in selected}
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["pool_index", "selected", "channel", "frequency_h", "frequency_w", *fit.keys()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow(
                {
                    "pool_index": index,
                    "selected": int(index in selected_set),
                    **label,
                    **{name: float(values[index]) for name, values in fit.items()},
                }
            )


def _tau_tag(multiplier: float) -> str:
    return f"tau_{multiplier:.4g}".replace(".", "p").replace("-", "m")


def _evaluate_qim_split(
    *,
    runtime: SD15Runtime,
    records: Sequence[dict[str, Any]],
    terminal_latents: np.ndarray,
    carriers: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    latent_shape: tuple[int, int, int],
    batch_size: int,
    symbol_seed: int,
    measure_quality: bool,
    run_dir: Path | None,
    preview_count: int,
    preview_tag: str,
    manifest_path: Path | None,
) -> dict[str, Any]:
    """Write a split, apply the real RGB/VAE round trip, then direct-decode it."""
    if terminal_latents.shape[0] != len(records):
        raise ValueError("terminal cache and record count differ")
    if tuple(terminal_latents.shape[1:]) != latent_shape:
        raise ValueError("terminal cache latent shape differs from model config")
    carrier_tensor = torch.from_numpy(carriers.astype(np.float32, copy=False))
    step_tensor = torch.from_numpy(steps.astype(np.float32, copy=False))
    dither_tensor = torch.from_numpy(dither.astype(np.float32, copy=False))
    expected_symbols = _symbols_for_records(records, count=carriers.shape[1], seed=symbol_seed)

    all_symbols: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_source_matches: list[np.ndarray] = []
    all_psnr: list[float] = []
    all_displacements: list[float] = []
    preview_written = 0

    for start, batch in _chunks(records, batch_size):
        stop = start + len(batch)
        clean_terminal = torch.from_numpy(terminal_latents[start:stop].astype(np.float32, copy=False))
        symbols = expected_symbols[start:stop]
        written_terminal = qim_transport(
            clean_terminal, carrier_tensor, symbols, steps=step_tensor, dither=dither_tensor
        )
        source_symbols = source_qim_symbols(
            written_terminal, carrier_tensor, steps=step_tensor, dither=dither_tensor
        ).numpy().astype(np.int8)
        source_matches = source_symbols == symbols
        if not bool(np.all(source_matches)):
            raise RuntimeError("source-side QIM decoding failed")

        watermarked_images, watermarked_tensor = runtime.decode_terminal_latents(written_terminal)
        observed_latents, _ = runtime.encode_features(watermarked_images)
        observed_projection = project_latents(observed_latents, carrier_tensor).numpy()
        estimated_projection = (observed_projection - beta.reshape(1, -1)) / alpha.reshape(1, -1)
        scores = qim_soft_scores(
            torch.from_numpy(estimated_projection.astype(np.float32, copy=False)),
            steps=step_tensor,
            dither=dither_tensor,
        ).numpy()

        clean_images = None
        clean_tensor = None
        if measure_quality or (run_dir is not None and preview_written < preview_count):
            clean_images, clean_tensor = runtime.decode_terminal_latents(clean_terminal)
        batch_psnr: list[float | None] = [None] * len(batch)
        if measure_quality:
            if clean_tensor is None:
                raise RuntimeError("clean RGB tensors are required for quality measurement")
            clean_numpy = clean_tensor.numpy()
            watermarked_numpy = watermarked_tensor.numpy()
            batch_psnr = [psnr(clean_numpy[row], watermarked_numpy[row]) for row in range(len(batch))]
            all_psnr.extend(float(value) for value in batch_psnr if value is not None)

        preview_clean_paths: list[Path | None] = [None] * len(batch)
        preview_watermarked_paths: list[Path | None] = [None] * len(batch)
        if run_dir is not None and preview_written < preview_count:
            remaining = min(preview_count - preview_written, len(batch))
            selected_rows = list(range(remaining))
            if clean_images is None:
                raise RuntimeError("clean preview images are required")
            clean_targets = [
                run_dir / "images" / "preview" / preview_tag / "clean" / f"{batch[row]['sample_id']}.png"
                for row in selected_rows
            ]
            watermarked_targets = [
                run_dir / "images" / "preview" / preview_tag / "watermarked" / f"{batch[row]['sample_id']}.png"
                for row in selected_rows
            ]
            save_images([clean_images[row] for row in selected_rows], clean_targets)
            save_images([watermarked_images[row] for row in selected_rows], watermarked_targets)
            for row, target in zip(selected_rows, clean_targets, strict=True):
                preview_clean_paths[row] = target
            for row, target in zip(selected_rows, watermarked_targets, strict=True):
                preview_watermarked_paths[row] = target
            preview_written += remaining

        flat_displacement = (written_terminal.flatten(start_dim=1) - clean_terminal.flatten(start_dim=1)).numpy()
        all_displacements.extend(np.linalg.norm(flat_displacement, axis=1).astype(float).tolist())
        if manifest_path is not None and run_dir is not None:
            append_jsonl(
                manifest_path,
                [
                    {
                        **record,
                        "attack": "identity",
                        "writer": "terminal_pre_vae_qim",
                        "qim_step_per_mode": [float(value) for value in steps],
                        "target_symbols": symbols[row].astype(int).tolist(),
                        "source_symbols": source_symbols[row].astype(int).tolist(),
                        "readout_scores": [float(value) for value in scores[row]],
                        "estimated_terminal_projections": [
                            float(value) for value in estimated_projection[row]
                        ],
                        "pair_psnr": batch_psnr[row],
                        "terminal_displacement_l2": all_displacements[-len(batch) + row],
                        "clean_preview": _relative_or_none(preview_clean_paths[row], run_dir),
                        "watermarked_preview": _relative_or_none(preview_watermarked_paths[row], run_dir),
                    }
                    for row, record in enumerate(batch)
                ],
            )

        all_symbols.append(symbols)
        all_scores.append(scores)
        all_source_matches.append(source_matches)

    return {
        "symbols": np.concatenate(all_symbols, axis=0),
        "scores": np.concatenate(all_scores, axis=0),
        "source_qim_accuracy": float(np.concatenate(all_source_matches, axis=0).mean()),
        "pair_psnr": all_psnr,
        "terminal_displacement_l2": all_displacements,
    }


def _write_summary_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# C-TQIM SD1.5 terminal pre-VAE QIM diagnostic",
        "",
        "Direct path: terminal diffusion latent -> QIM -> VAE decode -> RGB/PIL -> one VAE encode -> scalar affine correction -> QIM decision.",
        "",
        "| QIM multiplier | Test BER | Held-out GMI (bits) | Mean paired PSNR | Source QIM accuracy |",
        "|---:|---:|---:|---:|---:|",
    ]
    for tag, result in summary["qim_results"].items():
        quality = result["test"]["quality"]
        psnr_value = "n/a" if quality is None else f"{quality['mean']:.2f}"
        lines.append(
            f"| {result['multiplier']:.4g} | {result['test']['channel']['bit_error_rate']:.4f} | "
            f"{result['test']['channel']['sum_per_bit_gmi_bits']:.3f} | {psnr_value} | "
            f"{result['test']['source_qim_accuracy']:.4f} |"
        )
    lines += [
        "",
        "## Scope",
        "",
        "- Identity/no-attack only; no inversion, ECC, U-Net detector, robustness, or security claim.",
        "- DCT carrier selection and affine round-trip calibration use the clean calibration split only.",
        "- Soft-score GMI temperature is fitted on the separate watermarked validation split and fixed on test.",
        "- The fixed keyed dither is a QIM parameter, not a proof of cover-distribution preservation.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: dict[str, Any], *, output_override: str | None, overwrite: bool) -> Path:
    if require(config, "experiment", "attack") != "identity":
        raise ValueError("this entry point is intentionally limited to attack=identity")
    if require(config, "carrier", "family") != "low_frequency_dct":
        raise ValueError("only carrier.family=low_frequency_dct is supported in this diagnostic")

    experiment = require(config, "experiment")
    output_root = Path(output_override or require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; use --overwrite to replace it")
        shutil.rmtree(run_dir)
    for directory in ("cache", "models", "metrics", "images/preview"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    if len(latent_shape) != 3:
        raise ValueError("model.latent_shape must be [channels, height, width]")
    channels, height, width = latent_shape
    batch_size = int(require(config, "runtime", "batch_size"))
    runtime = SD15Runtime.load(
        model_path=require(config, "model", "path"),
        device=require(config, "runtime", "device"),
        dtype=require(config, "runtime", "dtype"),
        resolution=int(require(config, "model", "resolution")),
        steps=int(require(config, "model", "num_inference_steps")),
        guidance_scale=float(require(config, "model", "guidance_scale")),
        feature_pool_size=int(require(config, "reader", "feature_pool_size")),
        use_fp16_variant=bool(require(config, "model", "use_fp16_variant")),
    )

    prompt_seed = int(require(config, "experiment", "prompt_seed"))
    calibration_records = _records(
        "calibration",
        int(require(config, "splits", "calibration")),
        seed=seed + 101,
        prompt_seed=prompt_seed,
        offset=0,
    )
    validation_records = _records(
        "validation",
        int(require(config, "splits", "validation")),
        seed=seed + 101,
        prompt_seed=prompt_seed,
        offset=len(calibration_records),
    )
    test_records = _records(
        "test",
        int(require(config, "splits", "test")),
        seed=seed + 101,
        prompt_seed=prompt_seed,
        offset=len(calibration_records) + len(validation_records),
    )

    source_cache_value = experiment.get("reuse_clean_roundtrip_cache")
    if source_cache_value is None:
        calibration_terminal, calibration_observation = _generate_clean_terminal_pairs(
            runtime, calibration_records, latent_shape=latent_shape, batch_size=batch_size
        )
        validation_terminal, validation_observation = _generate_clean_terminal_pairs(
            runtime, validation_records, latent_shape=latent_shape, batch_size=batch_size
        )
        test_terminal, test_observation = _generate_clean_terminal_pairs(
            runtime, test_records, latent_shape=latent_shape, batch_size=batch_size
        )
        np.savez_compressed(
            run_dir / "cache" / "clean_terminal_roundtrip.npz",
            calibration_terminal=calibration_terminal,
            calibration_observation=calibration_observation,
            validation_terminal=validation_terminal,
            validation_observation=validation_observation,
            test_terminal=test_terminal,
            test_observation=test_observation,
        )
        reused_clean_cache = None
    else:
        reused_clean_cache = Path(str(source_cache_value))
        with np.load(reused_clean_cache, allow_pickle=False) as cache:
            calibration_terminal = cache["calibration_terminal"].astype(np.float32, copy=False)
            calibration_observation = cache["calibration_observation"].astype(np.float32, copy=False)
            validation_terminal = cache["validation_terminal"].astype(np.float32, copy=False)
            validation_observation = cache["validation_observation"].astype(np.float32, copy=False)
            test_terminal = cache["test_terminal"].astype(np.float32, copy=False)
            test_observation = cache["test_observation"].astype(np.float32, copy=False)
        expected_counts = (len(calibration_records), len(validation_records), len(test_records))
        actual_counts = (len(calibration_terminal), len(validation_terminal), len(test_terminal))
        if actual_counts != expected_counts:
            raise ValueError(
                f"reused clean cache split counts {actual_counts} do not match configured records {expected_counts}"
            )
        for array in (
            calibration_terminal,
            calibration_observation,
            validation_terminal,
            validation_observation,
            test_terminal,
            test_observation,
        ):
            if tuple(array.shape[1:]) != latent_shape:
                raise ValueError("reused clean cache latent shape differs from model config")
        (run_dir / "cache" / "reused_clean_roundtrip_cache.json").write_text(
            json.dumps({"source": str(reused_clean_cache)}, indent=2), encoding="utf-8"
        )

    max_frequency = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    pool_tensor = make_low_frequency_dct_carriers(
        channels, height, width, max_frequency, include_dc=include_dc
    )
    labels = low_frequency_dct_labels(channels, max_frequency, include_dc=include_dc)
    pool = pool_tensor.numpy()
    fit = _fit_scalar_roundtrip(calibration_terminal, calibration_observation, pool)
    explicit_indices = require(config, "carrier").get("selected_pool_indices")
    if explicit_indices is None:
        selected_indices = _select_carriers(fit, num_modes=int(require(config, "carrier", "num_modes")))
        carrier_selection = "calibration_signal_to_residual"
    else:
        selected_indices = np.asarray(explicit_indices, dtype=np.int64)
        if selected_indices.ndim != 1 or len(selected_indices) != int(require(config, "carrier", "num_modes")):
            raise ValueError("carrier.selected_pool_indices must contain exactly carrier.num_modes entries")
        if len(np.unique(selected_indices)) != len(selected_indices):
            raise ValueError("carrier.selected_pool_indices must be unique")
        if np.any(selected_indices < 0) or np.any(selected_indices >= len(labels)):
            raise ValueError("carrier.selected_pool_indices is outside the DCT candidate pool")
        carrier_selection = "explicit_pool_indices"
    selected_carriers = pool[:, selected_indices]
    selected_alpha = fit["alpha"][selected_indices]
    selected_beta = fit["beta"][selected_indices]
    selected_source_std = fit["source_std"][selected_indices]
    selected_estimated_source_noise = fit["residual_std"][selected_indices] / np.maximum(
        np.abs(selected_alpha), 1e-12
    )
    _write_pool_csv(run_dir / "metrics" / "carrier_pool_roundtrip.csv", labels, fit, selected_indices)
    selected_description = [
        {
            "pool_index": int(index),
            **labels[int(index)],
            **{name: float(values[int(index)]) for name, values in fit.items()},
        }
        for index in selected_indices
    ]

    dither_generator = np.random.default_rng(int(require(config, "qim", "dither_seed")))
    dither_fraction = dither_generator.uniform(0.0, 1.0, size=len(selected_indices))
    np.savez_compressed(
        run_dir / "models" / "selected_terminal_qim.npz",
        carriers=selected_carriers,
        selected_pool_indices=selected_indices,
        alpha=selected_alpha,
        beta=selected_beta,
        source_std=selected_source_std,
        estimated_source_noise=selected_estimated_source_noise,
        dither_fraction=dither_fraction,
    )
    (run_dir / "models" / "selected_carriers.json").write_text(
        json.dumps(selected_description, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    q_results: dict[str, Any] = {}
    symbol_seed = int(require(config, "qim", "symbol_seed"))
    preview_count = int(require(config, "qim", "preview_count"))
    manifest_path = run_dir / "manifest_watermarked_test.jsonl"
    step_reference = str(require(config, "qim").get("step_reference", "source_std"))
    if step_reference == "source_std":
        step_base = selected_source_std
    elif step_reference == "estimated_source_noise":
        step_base = selected_estimated_source_noise
    else:
        raise ValueError("qim.step_reference must be source_std or estimated_source_noise")
    for multiplier_value in require(config, "qim", "step_multipliers"):
        multiplier = float(multiplier_value)
        if multiplier <= 0:
            raise ValueError("every QIM step multiplier must be positive")
        tag = _tau_tag(multiplier)
        steps = (multiplier * step_base).astype(np.float64)
        dither = (dither_fraction * steps).astype(np.float64)
        validation_result = _evaluate_qim_split(
            runtime=runtime,
            records=validation_records,
            terminal_latents=validation_terminal,
            carriers=selected_carriers,
            alpha=selected_alpha,
            beta=selected_beta,
            steps=steps,
            dither=dither,
            latent_shape=latent_shape,
            batch_size=batch_size,
            symbol_seed=symbol_seed,
            measure_quality=False,
            run_dir=None,
            preview_count=0,
            preview_tag=tag,
            manifest_path=None,
        )
        validation_channel = summarize_channel(validation_result["symbols"], validation_result["scores"])
        test_result = _evaluate_qim_split(
            runtime=runtime,
            records=test_records,
            terminal_latents=test_terminal,
            carriers=selected_carriers,
            alpha=selected_alpha,
            beta=selected_beta,
            steps=steps,
            dither=dither,
            latent_shape=latent_shape,
            batch_size=batch_size,
            symbol_seed=symbol_seed,
            measure_quality=True,
            run_dir=run_dir,
            preview_count=preview_count,
            preview_tag=tag,
            manifest_path=manifest_path,
        )
        test_channel = summarize_channel(
            test_result["symbols"],
            test_result["scores"],
            gmi_calibration_temperatures=validation_channel["gmi_temperature_per_bit"],
        )
        q_results[tag] = {
            "multiplier": multiplier,
            "step_reference": step_reference,
            "steps_per_mode": [float(value) for value in steps],
            "dither_per_mode": [float(value) for value in dither],
            "validation": {
                "channel": validation_channel,
                "source_qim_accuracy": validation_result["source_qim_accuracy"],
            },
            "test": {
                "channel": test_channel,
                "source_qim_accuracy": test_result["source_qim_accuracy"],
                "quality": summarize_values(test_result["pair_psnr"]),
                "terminal_displacement_l2": summarize_values(test_result["terminal_displacement_l2"]),
            },
        }

    summary: dict[str, Any] = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "attack": "identity",
        "experiment": experiment,
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": require(config, "splits"),
        "carrier": require(config, "carrier"),
        "carrier_selection": carrier_selection,
        "reused_clean_roundtrip_cache": None if reused_clean_cache is None else str(reused_clean_cache),
        "qim": require(config, "qim"),
        "qim_step_reference": step_reference,
        "reader": {
            "kind": "same-carrier scalar affine inverse plus QIM distance",
            "one_vae_encode": True,
            "no_diffusion_inversion": True,
            "no_learned_neural_reader": True,
        },
        "selected_carriers": selected_description,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "qim_results": q_results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_summary_markdown(summary, run_dir / "summary.md")
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    append_jsonl(
        run_dir / "manifest_clean_splits.jsonl",
        [{**record, "attack": "identity", "kind": "clean_terminal_roundtrip"}
         for record in (calibration_records + validation_records + test_records)],
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML terminal-QIM configuration")
    parser.add_argument("--output-root", default=None, help="Override experiment.output_root")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing same-name run directory")
    args = parser.parse_args()
    result = run(load_yaml(args.config), output_override=args.output_root, overwrite=args.overwrite)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
