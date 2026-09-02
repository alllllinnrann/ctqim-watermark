"""Baseline-matched 5000-host SD3.5 C-TQIM evaluation.

This runner consumes the exact host manifests and clean PNGs produced by the
eight-baseline evaluation.  It reconstructs the original Gaussian latents
from the stored per-host seeds, uses the same SD3.5 generation parameters,
implements the baseline attack operators exactly, and fits one conservative
worst-condition threshold on the same 1000 calibration hosts before reporting
the same 4000 test hosts.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter

from ctqim.attacks import ImageAttack, parse_attacks
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers
from ctqim.models.sd35 import SD35Runtime

from .config import load_yaml, require
from .terminal_blur2_spatial import _write_images
from .terminal_sd35_locked_threshold_sweep import (
    _chunk_path,
    _generate_terminal,
    _load_chunks,
    _load_frozen,
    _summarize,
    _threshold_operating_points,
    _write_chunk,
    _write_csvs,
)
from .terminal_sd35_robustness_sweep import _encode_project, _presence, _runtime


def _baseline_attack(image: Image.Image, attack: ImageAttack, *, seed: int) -> Image.Image:
    """Apply the exact PIL/NumPy transform used by the formal baselines."""
    source = image.convert("RGB")
    width, height = source.size
    value = None if attack.value is None else float(attack.value)
    if attack.kind == "identity":
        return source.copy()
    if attack.kind == "jpeg":
        buffer = BytesIO()
        source.save(
            buffer,
            format="JPEG",
            quality=int(round(value)),
            subsampling=0,
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()
    if attack.kind == "resize":
        reduced = source.resize(
            (max(1, round(width * value)), max(1, round(height * value))),
            Image.Resampling.LANCZOS,
        )
        return reduced.resize((width, height), Image.Resampling.LANCZOS)
    if attack.kind == "gaussian_blur":
        return source.filter(ImageFilter.GaussianBlur(radius=value))
    if attack.kind == "gaussian_noise":
        array = np.asarray(source, dtype=np.float32) / 255.0
        noise = np.random.default_rng(int(seed)).normal(0.0, value, array.shape)
        attacked = np.clip(array + noise, 0.0, 1.0)
        return Image.fromarray(np.rint(attacked * 255.0).astype(np.uint8))
    raise ValueError(f"baseline protocol does not support attack kind {attack.kind!r}")


def _baseline_attack_batch(
    images: Sequence[Image.Image],
    attack: ImageAttack,
    *,
    seeds: Sequence[int],
) -> list[Image.Image]:
    if len(images) != len(seeds):
        raise ValueError("image and attack-seed counts differ")
    return [
        _baseline_attack(image, attack, seed=int(seed))
        for image, seed in zip(images, seeds, strict=True)
    ]


def _load_baseline_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    matched = require(config, "baseline_matched")
    run_dir = Path(require(matched, "baseline_run_dir"))
    shard_count = int(require(matched, "shard_count"))
    records: list[dict[str, Any]] = []
    for shard in range(shard_count):
        start = shard * int(require(matched, "hosts_per_shard"))
        shard_dir = run_dir / "latent" / f"shard_{shard:04d}_start_{start:04d}"
        manifest_path = shard_dir / "host_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest:
            record = dict(item)
            record["global_index"] = int(record["global_ordinal"])
            record["reference_clean_path"] = str(shard_dir / str(record["path"]))
            records.append(record)
    records.sort(key=lambda item: int(item["global_ordinal"]))
    if [int(item["global_ordinal"]) for item in records] != list(range(len(records))):
        raise ValueError("baseline manifests do not form a contiguous host sequence")
    calibration = [item for item in records if item["split"] == "calibration"]
    test = [item for item in records if item["split"] == "test"]
    calibration_count = int(require(matched, "calibration_count"))
    test_count = int(require(matched, "test_count"))
    if len(calibration) < calibration_count or len(test) < test_count:
        raise ValueError(
            f"baseline manifests contain {len(calibration)}/{len(test)} calibration/test hosts; "
            f"requested {calibration_count}/{test_count}"
        )
    selected = calibration[:calibration_count] + test[:test_count]
    selected.sort(key=lambda item: int(item["global_ordinal"]))
    for item in selected:
        if not Path(item["reference_clean_path"]).is_file():
            raise FileNotFoundError(item["reference_clean_path"])
    return selected


def _reference_images(records: Sequence[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for record in records:
        with Image.open(str(record["reference_clean_path"])) as image:
            images.append(image.convert("RGB").copy())
    return images


def _evaluate_chunk(
    config: dict[str, Any],
    runtime: SD35Runtime,
    records: Sequence[dict[str, Any]],
    attacks: Sequence[ImageAttack],
    writer: dict[str, np.ndarray],
    *,
    maximum: int,
    include_dc: bool,
    batch_size: int,
) -> dict[str, np.ndarray]:
    began = time.perf_counter()
    shape = [int(value) for value in require(config, "model", "latent_shape")]
    terminal = _generate_terminal(runtime, records, latent_shape=shape, batch_size=batch_size)
    clean_images = _reference_images(records)
    carriers = make_low_frequency_dct_carriers(
        *tuple(shape), maximum, include_dc=include_dc
    ).numpy()[:, writer["indices"]]
    written = _write_images(
        runtime,
        terminal,
        clean_images,
        carriers=carriers,
        pilot=writer["pilot"],
        steps=writer["steps"],
        dither=writer["dither"],
        batch_size=batch_size,
    )
    arrays: dict[str, np.ndarray] = {
        "embedding_psnr": np.asarray(written["embedding_psnr"], dtype=np.float32),
        "global_ordinal": np.asarray(
            [int(record["global_ordinal"]) for record in records], dtype=np.int32
        ),
        "is_calibration": np.asarray(
            [record["split"] == "calibration" for record in records], dtype=np.bool_
        ),
    }
    for attack_index, attack in enumerate(attacks):
        seeds = [int(record["seed"]) ^ (attack_index << 16) for record in records]
        clean_attacked = _baseline_attack_batch(clean_images, attack, seeds=seeds)
        watermark_attacked = _baseline_attack_batch(written["images"], attack, seeds=seeds)
        clean_projection = _encode_project(
            runtime,
            clean_attacked,
            batch_size=batch_size,
            maximum=maximum,
            include_dc=include_dc,
        )
        watermark_projection = _encode_project(
            runtime,
            watermark_attacked,
            batch_size=batch_size,
            maximum=maximum,
            include_dc=include_dc,
        )
        common = {
            "indices": writer["indices"],
            "alpha": writer["alpha"],
            "beta": writer["beta"],
            "steps": writer["steps"],
            "dither": writer["dither"],
            "pilot": writer["pilot"],
        }
        arrays[f"clean__{attack.name}"] = _presence(clean_projection, **common).astype(
            np.float32
        )
        arrays[f"watermark__{attack.name}"] = _presence(
            watermark_projection, **common
        ).astype(np.float32)
    arrays["elapsed_seconds"] = np.asarray(
        [time.perf_counter() - began], dtype=np.float64
    )
    return arrays


def run(config: dict[str, Any], *, resume: bool) -> Path:
    output_root = Path(require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists() and not resume:
        raise FileExistsError(f"run directory exists: {run_dir}; use --resume")
    chunk_dir = run_dir / "cache" / "matched_chunks"
    metrics_dir = run_dir / "metrics"
    model_dir = run_dir / "models"
    for directory in (chunk_dir, metrics_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)
    resolved = run_dir / "config.resolved.json"
    if resolved.exists():
        if json.loads(resolved.read_text(encoding="utf-8")) != config:
            raise ValueError("resume config differs from existing config")
    else:
        resolved.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    attacks = parse_attacks(require(config, "attacks", "items"))
    writer, _unused_source_threshold, verification = _load_frozen(config, attacks)
    verification["threshold_source"] = "same baseline calibration hosts (source threshold ignored)"
    (model_dir / "frozen_writer.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    records = _load_baseline_records(config)
    (run_dir / "cache" / "matched_host_manifest.json").write_text(
        json.dumps(
            [
                {key: value for key, value in record.items() if key != "reference_clean_path"}
                for record in records
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    runtime = _runtime(config)
    batch_size = int(require(config, "runtime", "batch_size"))
    maximum = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    chunk_size = int(require(config, "baseline_matched", "chunk_size"))
    chunk_paths: list[Path] = []
    began = time.perf_counter()
    for start in range(0, len(records), chunk_size):
        stop = min(start + chunk_size, len(records))
        path = _chunk_path(chunk_dir, start, stop)
        chunk_paths.append(path)
        if path.exists():
            print(f"stage=baseline_matched cached={stop}/{len(records)}", flush=True)
            continue
        arrays = _evaluate_chunk(
            config,
            runtime,
            records[start:stop],
            attacks,
            writer,
            maximum=maximum,
            include_dc=include_dc,
            batch_size=batch_size,
        )
        _write_chunk(path, arrays)
        print(f"stage=baseline_matched completed={stop}/{len(records)}", flush=True)

    scores_all, quality, chunk_compute_seconds = _load_chunks(chunk_paths, attacks)
    split_flags: list[np.ndarray] = []
    ordinals: list[np.ndarray] = []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as values:
            split_flags.append(values["is_calibration"].astype(bool, copy=False))
            ordinals.append(values["global_ordinal"].astype(np.int32, copy=False))
    calibration_mask = np.concatenate(split_flags)
    test_mask = ~calibration_mask
    global_ordinals = np.concatenate(ordinals)
    calibration_clean = {
        name: values["clean"][calibration_mask] for name, values in scores_all.items()
    }
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    default_target = float(require(config, "detector", "default_target_fpr"))
    threshold_points = _threshold_operating_points(calibration_clean, target_fprs)
    test_scores = {
        name: {kind: values[kind][test_mask] for kind in ("clean", "watermark")}
        for name, values in scores_all.items()
    }
    operating_points, default_point = _summarize(
        test_scores, threshold_points, default_target_fpr=default_target
    )
    _write_csvs(metrics_dir, operating_points)
    np.savez_compressed(
        run_dir / "cache" / "matched_scores.npz",
        global_ordinal=global_ordinals,
        is_calibration=calibration_mask,
        embedding_psnr=quality.astype(np.float32),
        **{
            f"{kind}__{attack}": values[kind].astype(np.float32)
            for attack, values in scores_all.items()
            for kind in ("clean", "watermark")
        },
    )
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds_this_invocation": float(time.perf_counter() - began),
        "chunk_compute_seconds": float(chunk_compute_seconds),
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "baseline_matched": require(config, "baseline_matched"),
        "attacks": require(config, "attacks"),
        "detector": require(config, "detector"),
        "frozen_verification": verification,
        "host_counts": {
            "total": int(len(records)),
            "calibration": int(np.sum(calibration_mask)),
            "test": int(np.sum(test_mask)),
        },
        "reproducibility": {
            "initial_noise": "exactly reconstructed from baseline host seed with CPU torch.Generator",
            "clean_images": "exact baseline PNG files reused",
            "generation": "same SD3.5 model, prompt, seed, 1024 resolution, 28 steps, guidance 4.5",
            "attacks": "exact baseline PIL/NumPy operators and per-host attack seeds",
            "threshold": "same 1000 calibration hosts; max conservative per-attack threshold",
        },
        "embedding_psnr": {
            "all_mean": float(np.mean(quality)),
            "test_mean": float(np.mean(quality[test_mask])),
            "test_median": float(np.median(quality[test_mask])),
            "test_min": float(np.min(quality[test_mask])),
            "test_max": float(np.max(quality[test_mask])),
        },
        "threshold_operating_points": threshold_points,
        "operating_points": operating_points,
        "default_operating_point": default_point,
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
    print(f"completed: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(load_yaml(args.config), resume=args.resume)


if __name__ == "__main__":
    main()
