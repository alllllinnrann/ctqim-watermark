"""SD3.5 attack-aware C-TQIM pilot/tau robustness sweep.

Clean terminal latents and attacked-clean DCT projections are reused across all
workpoints.  Carrier ranking is fitted only on calibration hosts and combines
the SD3.5 decoder quality probe with worst-attack scalar round-trip noise.
Each completed workpoint is checkpointed independently for safe resume.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from ctqim.attacks import ImageAttack, apply_attack_batch, parse_attacks
from ctqim.injection.gaussian_transport import low_frequency_dct_labels, make_low_frequency_dct_carriers
from ctqim.metrics import summarize_values
from ctqim.models.sd35 import SD35Runtime

from .config import load_yaml, require
from .terminal_blur2_frontend_sweep import _partial_auc
from .terminal_blur2_spatial import _write_images
from .terminal_presence import _auc, _conservative_threshold
from .terminal_qim import _records
from .terminal_robustness import _attack_seeds, _decode_images
from .terminal_robustness_learned import _qim_scores


def _save_png_images(
    images: Sequence[Image.Image], directory: Path, *, compress_level: int
) -> None:
    """Checkpoint lossless RGB images atomically for long sweep runs."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        path = directory / f"test_{index:04d}.png"
        if path.exists():
            continue
        temporary = path.with_suffix(".tmp")
        image.convert("RGB").save(
            temporary, format="PNG", compress_level=int(compress_level)
        )
        os.replace(temporary, path)


def _dct_basis(length: int, maximum: int) -> np.ndarray:
    positions = np.arange(length, dtype=np.float64)[None, :]
    frequencies = np.arange(maximum, dtype=np.float64)[:, None]
    basis = np.cos(np.pi * (positions + 0.5) * frequencies / float(length))
    scale = np.full(maximum, np.sqrt(2.0 / float(length)), dtype=np.float64)
    scale[0] = np.sqrt(1.0 / float(length))
    return basis * scale[:, None]


def _project_dct(latent: np.ndarray, maximum: int, include_dc: bool) -> np.ndarray:
    values = np.asarray(latent, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError(f"expected [N,C,H,W] latent, got {values.shape}")
    basis_h = _dct_basis(values.shape[2], maximum).astype(np.float32)
    basis_w = _dct_basis(values.shape[3], maximum).astype(np.float32)
    horizontal = np.einsum("nchw,uh->ncuw", values, basis_h, optimize=True)
    coefficients = np.einsum("ncuw,vw->ncuv", horizontal, basis_w, optimize=True)
    flat = coefficients.reshape(values.shape[0], -1)
    if include_dc:
        return flat.astype(np.float64, copy=False)
    keep = np.ones((values.shape[1], maximum, maximum), dtype=bool)
    keep[:, 0, 0] = False
    return coefficients[:, keep].astype(np.float64, copy=False)


def _fit_projection(source: np.ndarray, observed: np.ndarray) -> dict[str, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    source_mean = source.mean(axis=0)
    observed_mean = observed.mean(axis=0)
    xs = source - source_mean
    ys = observed - observed_mean
    variance = np.sum(xs**2, axis=0)
    alpha = np.sum(xs * ys, axis=0) / np.maximum(variance, 1e-12)
    beta = observed_mean - alpha * source_mean
    residual = observed - (source * alpha + beta)
    source_std = np.std(source, axis=0, ddof=1)
    residual_std = np.std(residual, axis=0, ddof=1)
    return {
        "alpha": alpha,
        "beta": beta,
        "source_std": source_std,
        "residual_std": residual_std,
    }


def _encode_project(
    runtime: SD35Runtime,
    images: Sequence[Image.Image],
    *,
    batch_size: int,
    maximum: int,
    include_dc: bool,
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        latent, _ = runtime.encode_features(images[start : start + batch_size])
        pieces.append(_project_dct(latent.numpy(), maximum, include_dc))
    return np.concatenate(pieces, axis=0)


def _presence(
    projection: np.ndarray,
    *,
    indices: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    pilot: np.ndarray,
) -> np.ndarray:
    scores = _qim_scores(
        np.asarray(projection)[:, indices],
        alpha=alpha,
        beta=beta,
        steps=steps,
        dither=dither,
    )
    return np.mean(scores * pilot.reshape(1, -1), axis=1, dtype=np.float64)


def _runtime(config: dict[str, Any]) -> SD35Runtime:
    if str(require(config, "model", "architecture")) != "sd35":
        raise ValueError("this entry point requires model.architecture=sd35")
    return SD35Runtime.load(
        model_path=require(config, "model", "path"),
        device=require(config, "runtime", "device"),
        dtype=require(config, "runtime", "dtype"),
        resolution=int(require(config, "model", "resolution")),
        steps=int(require(config, "model", "num_inference_steps")),
        guidance_scale=float(require(config, "model", "guidance_scale")),
        feature_pool_size=int(require(config, "reader", "feature_pool_size")),
        use_fp16_variant=bool(require(config, "model", "use_fp16_variant")),
    )


def _load_clean_cache(config: dict[str, Any]) -> dict[str, np.ndarray]:
    path = Path(require(config, "experiment", "reuse_clean_roundtrip_cache"))
    limits = {key: int(value) for key, value in require(config, "splits").items()}
    output: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as cache:
        for split, count in limits.items():
            for suffix in ("terminal", "identity_observation"):
                key = f"{split}_{suffix}"
                if key not in cache:
                    raise KeyError(f"clean cache is missing {key}")
                output[key] = cache[key][:count].astype(np.float32, copy=False)
    return output


def _records_by_split(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    splits = {key: int(value) for key, value in require(config, "splits").items()}
    seed = int(require(config, "experiment", "seed")) + 101
    prompt_seed = int(require(config, "experiment", "prompt_seed"))
    offset = 0
    output: dict[str, list[dict[str, Any]]] = {}
    for split in ("calibration", "validation", "test"):
        output[split] = _records(
            split, splits[split], seed=seed, prompt_seed=prompt_seed, offset=offset
        )
        offset += splits[split]
    return output


def _ensure_clean_projections(
    run_dir: Path,
    runtime: SD35Runtime,
    cache: dict[str, np.ndarray],
    records: dict[str, list[dict[str, Any]]],
    attacks: Sequence[ImageAttack],
    *,
    maximum: int,
    include_dc: bool,
    batch_size: int,
    attack_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    directory = run_dir / "cache" / "clean_attack_projections"
    directory.mkdir(parents=True, exist_ok=True)
    output: dict[str, dict[str, np.ndarray]] = {}
    for split in ("calibration", "validation", "test"):
        output[split] = {}
        missing = [attack for attack in attacks if not (directory / f"{split}__{attack.name}.npy").exists()]
        clean_images = _decode_images(runtime, cache[f"{split}_terminal"], batch_size=batch_size) if missing else []
        for attack_index, attack in enumerate(attacks):
            path = directory / f"{split}__{attack.name}.npy"
            if not path.exists():
                print(f"stage=clean_projection split={split} attack={attack.name}", flush=True)
                if attack.kind == "identity":
                    projection = _project_dct(
                        cache[f"{split}_identity_observation"], maximum, include_dc
                    )
                else:
                    seeds = _attack_seeds(
                        records[split], attack_index=attack_index, seed=attack_seed
                    )
                    attacked = apply_attack_batch(clean_images, attack, seeds=seeds)
                    projection = _encode_project(
                        runtime,
                        attacked,
                        batch_size=batch_size,
                        maximum=maximum,
                        include_dc=include_dc,
                    )
                    del attacked
                np.save(path, projection.astype(np.float32))
                print(f"stage=clean_projection_complete split={split} attack={attack.name}", flush=True)
            output[split][attack.name] = np.load(path, mmap_mode="r")
        del clean_images
    return output


def _select_ranking(
    config: dict[str, Any],
    run_dir: Path,
    cache: dict[str, np.ndarray],
    projections: dict[str, dict[str, np.ndarray]],
    attacks: Sequence[ImageAttack],
    labels: Sequence[dict[str, int]],
    *,
    maximum: int,
    include_dc: bool,
    maximum_count: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    source = _project_dct(cache["calibration_terminal"], maximum, include_dc)
    fits = {
        attack.name: _fit_projection(source, projections["calibration"][attack.name])
        for attack in attacks
    }
    identity = next(attack.name for attack in attacks if attack.kind == "identity")
    quality_path = Path(require(config, "carrier", "quality_probe_npz"))
    key = str(require(config, "carrier", "quality_probe_key"))
    with np.load(quality_path, allow_pickle=False) as quality:
        rgb_cost = quality[key].astype(np.float64, copy=False)
    if len(rgb_cost) != len(labels):
        raise ValueError("quality probe and configured carrier pool differ")
    source_noises = np.stack(
        [fit["residual_std"] / np.maximum(np.abs(fit["alpha"]), 1e-12) for fit in fits.values()]
    )
    worst_noise = np.max(source_noises, axis=0)
    cost = rgb_cost * worst_noise**2
    base = fits[identity]
    valid = (
        np.isfinite(cost)
        & (cost > 0)
        & np.isfinite(base["source_std"])
        & (base["source_std"] > 1e-8)
        & (np.abs(base["alpha"]) > 1e-8)
    )
    candidates = np.flatnonzero(valid)
    if len(candidates) < maximum_count:
        raise RuntimeError(f"only {len(candidates)} valid carriers for {maximum_count} pilots")
    ranked = candidates[np.argsort(cost[candidates], kind="stable")][:maximum_count]
    rows = []
    for rank, index in enumerate(ranked):
        rows.append({
            "rank": rank,
            "pool_index": int(index),
            **labels[int(index)],
            "attack_aware_cost": float(cost[index]),
            "worst_source_noise": float(worst_noise[index]),
            "identity_alpha": float(base["alpha"][index]),
            "identity_beta": float(base["beta"][index]),
            "source_std": float(base["source_std"][index]),
        })
    with (run_dir / "models" / "carrier_ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "models" / "carrier_ranking.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        run_dir / "models" / "carrier_ranking.npz",
        selected_pool_indices=ranked,
        attack_aware_cost=cost,
        worst_source_noise=worst_noise,
        alpha=base["alpha"],
        beta=base["beta"],
        source_std=base["source_std"],
    )
    return ranked, base


def _tag(tau: float) -> str:
    return f"{tau:g}".replace(".", "p")


def _workpoint(
    config: dict[str, Any],
    run_dir: Path,
    runtime: SD35Runtime,
    cache: dict[str, np.ndarray],
    records: dict[str, list[dict[str, Any]]],
    projections: dict[str, dict[str, np.ndarray]],
    attacks: Sequence[ImageAttack],
    ranked: np.ndarray,
    fit: dict[str, np.ndarray],
    clean_test_images: Sequence[Image.Image],
    *,
    pilot_count: int,
    tau: float,
    maximum: int,
    include_dc: bool,
    batch_size: int,
    attack_seed: int,
    dither_fraction: np.ndarray,
    pilot_max: np.ndarray,
) -> dict[str, Any]:
    indices = ranked[:pilot_count]
    alpha = fit["alpha"][indices]
    beta = fit["beta"][indices]
    steps = tau * fit["source_std"][indices]
    dither = dither_fraction[:pilot_count] * steps
    pilot = pilot_max[:pilot_count]
    validation_clean = {
        attack.name: _presence(
            projections["validation"][attack.name], indices=indices, alpha=alpha,
            beta=beta, steps=steps, dither=dither, pilot=pilot,
        )
        for attack in attacks
    }
    per_attack_thresholds = {
        name: _conservative_threshold(values, float(require(config, "detector", "target_fpr")))
        for name, values in validation_clean.items()
    }
    threshold = max(per_attack_thresholds.values())

    carriers_full = make_low_frequency_dct_carriers(
        *tuple(int(value) for value in require(config, "model", "latent_shape")),
        maximum,
        include_dc=include_dc,
    ).numpy()[:, indices]
    written = _write_images(
        runtime,
        cache["test_terminal"],
        clean_test_images,
        carriers=carriers_full,
        pilot=pilot,
        steps=steps,
        dither=dither,
        batch_size=batch_size,
    )
    image_export = config.get("image_export", {})
    if bool(image_export.get("enabled", False)) and bool(
        image_export.get("save_watermark", True)
    ):
        stem = f"pilot_{pilot_count:03d}_tau_{_tag(tau)}"
        _save_png_images(
            written["images"],
            run_dir / "images" / stem / "watermark",
            compress_level=int(image_export.get("png_compress_level", 6)),
        )
    metrics: dict[str, Any] = {}
    score_arrays: dict[str, np.ndarray] = {}
    for attack_index, attack in enumerate(attacks):
        print(
            f"stage=workpoint_attack pilot={pilot_count} tau={tau:g} attack={attack.name}",
            flush=True,
        )
        seeds = _attack_seeds(records["test"], attack_index=attack_index, seed=attack_seed)
        attacked = apply_attack_batch(written["images"], attack, seeds=seeds)
        observed = _encode_project(
            runtime,
            attacked,
            batch_size=batch_size,
            maximum=maximum,
            include_dc=include_dc,
        )
        watermark = _presence(
            observed, indices=indices, alpha=alpha, beta=beta,
            steps=steps, dither=dither, pilot=pilot,
        )
        clean = _presence(
            projections["test"][attack.name], indices=indices, alpha=alpha,
            beta=beta, steps=steps, dither=dither, pilot=pilot,
        )
        metrics[attack.name] = {
            "auc": _auc(clean, watermark),
            "pauc_0p01": _partial_auc(clean, watermark, 0.01)["normalized_area"],
            "tpr": float(np.mean(watermark >= threshold)),
            "fpr": float(np.mean(clean >= threshold)),
        }
        score_arrays[f"clean__{attack.name}"] = clean.astype(np.float32)
        score_arrays[f"watermark__{attack.name}"] = watermark.astype(np.float32)
        del attacked, observed
    quality = summarize_values(written["embedding_psnr"])
    values = list(metrics.values())
    return {
        "pilot_count": pilot_count,
        "tau": tau,
        "threshold": float(threshold),
        "per_attack_validation_thresholds": per_attack_thresholds,
        "embedding_psnr": quality,
        "attacks": metrics,
        "macro_auc": float(np.mean([value["auc"] for value in values])),
        "macro_pauc_0p01": float(np.mean([value["pauc_0p01"] for value in values])),
        "macro_tpr": float(np.mean([value["tpr"] for value in values])),
        "macro_fpr": float(np.mean([value["fpr"] for value in values])),
        "worst_tpr": float(np.min([value["tpr"] for value in values])),
        "worst_fpr": float(np.max([value["fpr"] for value in values])),
        "score_arrays": score_arrays,
    }


def _write_summary_csv(path: Path, entries: Sequence[dict[str, Any]]) -> None:
    fields = [
        "pilot_count", "tau", "embedding_psnr_mean", "macro_auc", "macro_pauc_0p01",
        "macro_tpr", "macro_fpr", "worst_tpr", "worst_fpr", "threshold",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in entries:
            writer.writerow({
                **{key: entry.get(key) for key in fields},
                "embedding_psnr_mean": entry["embedding_psnr"]["mean"],
            })


def run(config: dict[str, Any], *, resume: bool) -> Path:
    output_root = Path(require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists() and not resume:
        raise FileExistsError(f"run directory exists: {run_dir}; use --resume")
    for name in ("cache", "metrics", "models", "workpoints"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pilot_counts = [int(value) for value in require(config, "grid", "pilot_counts")]
    taus = [float(value) for value in require(config, "grid", "taus")]
    if pilot_counts != sorted(set(pilot_counts)) or taus != sorted(set(taus)):
        raise ValueError("pilot counts and taus must be sorted and unique")
    maximum_count = max(pilot_counts)
    maximum = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    labels = low_frequency_dct_labels(
        int(require(config, "model", "latent_shape")[0]), maximum, include_dc=include_dc
    )
    if maximum_count > len(labels):
        raise ValueError("maximum pilot count exceeds carrier pool")
    attacks = parse_attacks(require(config, "attacks", "items"))
    cache = _load_clean_cache(config)
    records = _records_by_split(config)
    runtime = _runtime(config)
    batch_size = int(require(config, "runtime", "batch_size"))
    attack_seed = int(require(config, "attacks", "seed"))

    projections = _ensure_clean_projections(
        run_dir, runtime, cache, records, attacks,
        maximum=maximum, include_dc=include_dc, batch_size=batch_size,
        attack_seed=attack_seed,
    )
    ranked, fit = _select_ranking(
        config, run_dir, cache, projections, attacks, labels,
        maximum=maximum, include_dc=include_dc, maximum_count=maximum_count,
    )
    dither_fraction = np.random.default_rng(int(require(config, "qim", "dither_seed"))).uniform(
        0.0, 1.0, maximum_count
    )
    pilot_max = np.random.default_rng(int(require(config, "qim", "pilot_seed"))).choice(
        np.asarray([-1, 1], dtype=np.int8), maximum_count
    )
    np.savez_compressed(
        run_dir / "models" / "sweep_key.npz",
        selected_pool_indices=ranked,
        dither_fraction=dither_fraction,
        target_pilot=pilot_max,
    )
    clean_test_images = _decode_images(runtime, cache["test_terminal"], batch_size=batch_size)
    image_export = config.get("image_export", {})
    if bool(image_export.get("enabled", False)):
        image_root = run_dir / "images"
        image_root.mkdir(parents=True, exist_ok=True)
        if bool(image_export.get("save_clean", True)):
            _save_png_images(
                clean_test_images,
                image_root / "clean",
                compress_level=int(image_export.get("png_compress_level", 6)),
            )
        (image_root / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "lossless PNG",
                    "test_count": len(clean_test_images),
                    "save_clean": bool(image_export.get("save_clean", True)),
                    "save_watermark": bool(image_export.get("save_watermark", True)),
                    "save_attacked": False,
                    "note": "Attacked intermediates are deterministic but are not stored.",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    entries: list[dict[str, Any]] = []
    began = time.perf_counter()
    for pilot_count in pilot_counts:
        for tau in taus:
            stem = f"pilot_{pilot_count:03d}_tau_{_tag(tau)}"
            json_path = run_dir / "workpoints" / f"{stem}.json"
            npz_path = run_dir / "workpoints" / f"{stem}.npz"
            if json_path.exists() and npz_path.exists():
                entries.append(json.loads(json_path.read_text(encoding="utf-8")))
                print(f"stage=workpoint_skip pilot={pilot_count} tau={tau:g}", flush=True)
                continue
            print(f"stage=workpoint_start pilot={pilot_count} tau={tau:g}", flush=True)
            entry = _workpoint(
                config, run_dir, runtime, cache, records, projections, attacks, ranked, fit,
                clean_test_images, pilot_count=pilot_count, tau=tau,
                maximum=maximum, include_dc=include_dc, batch_size=batch_size,
                attack_seed=attack_seed, dither_fraction=dither_fraction, pilot_max=pilot_max,
            )
            arrays = entry.pop("score_arrays")
            np.savez_compressed(npz_path, **arrays)
            json_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
            entries.append(entry)
            _write_summary_csv(run_dir / "metrics" / "sweep_summary.csv", entries)
            print(
                f"stage=workpoint_complete pilot={pilot_count} tau={tau:g} "
                f"macro_auc={entry['macro_auc']:.6f} macro_tpr={entry['macro_tpr']:.6f}",
                flush=True,
            )
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds_this_invocation": time.perf_counter() - began,
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": require(config, "splits"),
        "carrier": require(config, "carrier"),
        "grid": require(config, "grid"),
        "qim": require(config, "qim"),
        "attacks": require(config, "attacks"),
        "detector": require(config, "detector"),
        "image_export": config.get("image_export", {"enabled": False}),
        "selection_protocol": "SD3.5 quality cost times calibration-only worst-attack source-noise variance",
        "threshold_protocol": "maximum per-attack conservative validation threshold; one threshold per workpoint",
        "results": entries,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "EVALUATION_COMPLETE").write_text("completed\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(load_yaml(args.config), resume=args.resume)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
