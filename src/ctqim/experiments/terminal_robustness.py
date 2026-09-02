"""C-TQIM robustness evaluation for two frozen payload-plus-pilot workpoints.

The primary protocol fits the scalar reader and pilot threshold on identity
calibration/validation data, then freezes both across every attack.  A separate
diagnostic protocol refits only scalar alpha/beta on attacked clean calibration
images and recalibrates the threshold on attacked clean validation images.
Carrier ranking, payload/pilot symbols, writer steps, and dithers remain fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from ctqim.attacks import ImageAttack, apply_attack_batch, parse_attacks
from ctqim.data.records import append_jsonl, save_images
from ctqim.injection.gaussian_transport import (
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
)
from ctqim.injection.qim import qim_transport, source_qim_symbols
from ctqim.metrics import psnr, summarize_values, wilson_interval
from ctqim.models.sd15 import SD15Runtime

from .config import load_yaml, require
from .terminal_presence import _auc, _ber_summary, _conservative_threshold, _estimated_scores, _presence_scores
from .terminal_qim import _fit_scalar_roundtrip, _generate_clean_terminal_pairs, _records, _symbols_for_records


def _decode_images(runtime: SD15Runtime, terminal: np.ndarray, *, batch_size: int) -> list[Image.Image]:
    images: list[Image.Image] = []
    for start in range(0, len(terminal), batch_size):
        batch = torch.from_numpy(terminal[start : start + batch_size].astype(np.float32, copy=False))
        decoded, _ = runtime.decode_terminal_latents(batch)
        images.extend(decoded)
    return images


def _attack_seeds(records: Sequence[dict[str, Any]], *, attack_index: int, seed: int) -> list[int]:
    return [seed + attack_index * 1_000_003 + int(record["global_index"]) * 104_729 for record in records]


def _attack_and_encode(
    runtime: SD15Runtime,
    images: Sequence[Image.Image],
    attack: ImageAttack,
    *,
    seeds: Sequence[int],
    batch_size: int,
    retain_images: bool,
) -> tuple[np.ndarray, list[Image.Image] | None]:
    observations: list[np.ndarray] = []
    retained: list[Image.Image] | None = [] if retain_images else None
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        attacked = apply_attack_batch(images[start:stop], attack, seeds=seeds[start:stop])
        latent, _ = runtime.encode_features(attacked)
        observations.append(latent.numpy())
        if retained is not None:
            retained.extend(attacked)
    return np.concatenate(observations, axis=0), retained


def _calibrate_thresholds(scores: np.ndarray, target_fprs: Sequence[float]) -> list[dict[str, Any]]:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    return [
        {
            "target_fpr": float(target),
            "threshold": (threshold := _conservative_threshold(scores, float(target))),
            "validation_fpr": float(np.mean(scores >= threshold)),
            "validation_false_positives": int(np.sum(scores >= threshold)),
            "validation_count": int(scores.size),
        }
        for target in target_fprs
    ]


def _evaluate_detection(
    clean_scores: np.ndarray,
    watermark_scores: np.ndarray,
    calibrated_thresholds: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    watermark = np.asarray(watermark_scores, dtype=np.float64).reshape(-1)
    operating_points: list[dict[str, Any]] = []
    for calibrated in calibrated_thresholds:
        threshold = float(calibrated["threshold"])
        false_positives = int(np.sum(clean >= threshold))
        true_positives = int(np.sum(watermark >= threshold))
        operating_points.append(
            {
                **calibrated,
                "test_fpr": float(false_positives / clean.size),
                "test_tpr": float(true_positives / watermark.size),
                "test_false_positives": false_positives,
                "test_true_positives": true_positives,
                "test_fpr_wilson_95": list(wilson_interval(false_positives, int(clean.size))),
                "test_tpr_wilson_95": list(wilson_interval(true_positives, int(watermark.size))),
            }
        )
    return {
        "auc": _auc(clean, watermark),
        "test_clean_count": int(clean.size),
        "test_watermark_count": int(watermark.size),
        "operating_points": operating_points,
    }


def _paired_psnr(first: Sequence[Image.Image], second: Sequence[Image.Image]) -> np.ndarray:
    if len(first) != len(second):
        raise ValueError("paired image counts differ")
    return np.asarray(
        [
            psnr(
                np.asarray(left, dtype=np.float32) / 255.0,
                np.asarray(right, dtype=np.float32) / 255.0,
            )
            for left, right in zip(first, second, strict=True)
        ],
        dtype=np.float64,
    )


def _write_watermarked_test(
    runtime: SD15Runtime,
    terminal: np.ndarray,
    clean_images: Sequence[Image.Image],
    *,
    carriers: np.ndarray,
    symbols: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    carrier_tensor = torch.from_numpy(carriers.astype(np.float32, copy=False))
    step_tensor = torch.from_numpy(steps.astype(np.float32, copy=False))
    dither_tensor = torch.from_numpy(dither.astype(np.float32, copy=False))
    written = qim_transport(
        torch.from_numpy(terminal.astype(np.float32, copy=False)),
        carrier_tensor,
        symbols,
        steps=step_tensor,
        dither=dither_tensor,
    )
    source_symbols = source_qim_symbols(
        written, carrier_tensor, steps=step_tensor, dither=dither_tensor
    ).numpy().astype(np.int8)
    if not bool(np.all(source_symbols == symbols)):
        raise RuntimeError("source-side QIM decoding failed")
    images: list[Image.Image] = []
    observations: list[np.ndarray] = []
    for batch in torch.split(written, batch_size, dim=0):
        decoded, _ = runtime.decode_terminal_latents(batch)
        observed, _ = runtime.encode_features(decoded)
        images.extend(decoded)
        observations.append(observed.numpy())
    return {
        "images": images,
        "identity_observation": np.concatenate(observations, axis=0),
        "source_qim_accuracy": float(np.mean(source_symbols == symbols)),
        "embedding_pair_psnr": _paired_psnr(clean_images, images),
    }


def _difference_image(clean: Image.Image, watermarked: Image.Image, *, scale: float) -> Image.Image:
    clean_array = np.asarray(clean.convert("RGB"), dtype=np.int16)
    watermarked_array = np.asarray(watermarked.convert("RGB"), dtype=np.int16)
    difference = np.clip(np.abs(watermarked_array - clean_array) * float(scale), 0, 255)
    return Image.fromarray(np.rint(difference).astype(np.uint8))


def _preview_selection(combined_psnr: np.ndarray, *, count_per_category: int) -> list[tuple[str, int]]:
    values = np.asarray(combined_psnr, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return []
    requested = min(values.size, 3 * count_per_category)
    order = np.argsort(values, kind="stable")
    chosen: list[tuple[str, int]] = []
    used: set[int] = set()

    for index in order[:count_per_category]:
        chosen.append(("poor", int(index)))
        used.add(int(index))
    median = float(np.median(values))
    for index in np.argsort(np.abs(values - median), kind="stable"):
        if int(index) not in used:
            chosen.append(("median", int(index)))
            used.add(int(index))
            if len(chosen) >= requested or sum(category == "median" for category, _ in chosen) >= count_per_category:
                break
    if len(chosen) >= requested:
        return chosen
    mean = float(np.mean(values))
    for index in np.argsort(np.abs(values - mean), kind="stable"):
        if int(index) not in used:
            chosen.append(("typical", int(index)))
            used.add(int(index))
            if len(chosen) >= requested:
                break
    return chosen


def _save_previews(
    run_dir: Path,
    records: Sequence[dict[str, Any]],
    clean_images: Sequence[Image.Image],
    watermarked: dict[str, dict[str, Any]],
    workpoint_names: Sequence[str],
    *,
    count_per_category: int,
    difference_scale: float,
) -> list[dict[str, Any]]:
    first_name, second_name = workpoint_names
    combined = 0.5 * (
        watermarked[first_name]["embedding_pair_psnr"]
        + watermarked[second_name]["embedding_pair_psnr"]
    )
    selection = _preview_selection(combined, count_per_category=count_per_category)
    index_rows: list[dict[str, Any]] = []
    for ordinal, (category, row) in enumerate(selection, start=1):
        record = records[row]
        directory = run_dir / "images" / "preview" / f"{ordinal:02d}_{category}_{record['sample_id']}"
        clean = clean_images[row]
        first = watermarked[first_name]["images"][row]
        second = watermarked[second_name]["images"][row]
        save_images(
            [
                clean,
                first,
                second,
                _difference_image(clean, first, scale=difference_scale),
                _difference_image(clean, second, scale=difference_scale),
            ],
            [
                directory / "clean.png",
                directory / f"{first_name}.png",
                directory / f"{second_name}.png",
                directory / f"diff_{first_name}_x{difference_scale:g}.png",
                directory / f"diff_{second_name}_x{difference_scale:g}.png",
            ],
        )
        index_rows.append(
            {
                **record,
                "category": category,
                "directory": directory.relative_to(run_dir).as_posix(),
                "combined_psnr": float(combined[row]),
                f"{first_name}_psnr": float(watermarked[first_name]["embedding_pair_psnr"][row]),
                f"{second_name}_psnr": float(watermarked[second_name]["embedding_pair_psnr"][row]),
                "difference_scale": float(difference_scale),
            }
        )
    (run_dir / "images" / "preview_index.json").write_text(
        json.dumps(index_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return index_rows


def _op_value(summary: dict[str, Any], target: float, field: str) -> float | None:
    for point in summary["operating_points"]:
        if abs(float(point["target_fpr"]) - target) < 1e-12:
            return float(point[field])
    return None


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = [
        "workpoint",
        "pilot_tau",
        "attack",
        "primary_auc",
        "primary_tpr_0p05",
        "primary_fpr_0p05",
        "primary_tpr_0p01",
        "primary_fpr_0p01",
        "primary_payload_ber",
        "primary_pilot_ber",
        "diagnostic_auc",
        "diagnostic_tpr_0p05",
        "diagnostic_fpr_0p05",
        "diagnostic_tpr_0p01",
        "diagnostic_fpr_0p01",
        "diagnostic_payload_ber",
        "diagnostic_pilot_ber",
        "embedding_pair_psnr_mean",
        "attacked_pair_psnr_mean",
        "clean_attack_psnr_mean",
        "watermark_attack_psnr_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def run(config: dict[str, Any], *, output_override: str | None, overwrite: bool) -> Path:
    output_root = Path(output_override or require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; use --overwrite to replace it")
        shutil.rmtree(run_dir)
    for directory in ("cache", "metrics", "models", "images"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    attacks = parse_attacks(require(config, "attacks", "specs"))
    if attacks[0].kind != "identity":
        raise ValueError("identity must be the first configured attack")
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    payload_count = int(require(config, "qim", "payload_count"))
    pilot_count = int(require(config, "qim", "pilot_count"))
    total_modes = payload_count + pilot_count
    payload_tau = float(require(config, "qim", "payload_tau"))
    configured_workpoints = require(config, "workpoints")
    if len(configured_workpoints) != 2:
        raise ValueError("exactly two workpoints are required for paired previews")
    workpoint_names = [str(item["name"]) for item in configured_workpoints]
    if len(set(workpoint_names)) != 2:
        raise ValueError("workpoint names must be unique")

    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    channels, height, width = latent_shape
    pool_tensor = make_low_frequency_dct_carriers(
        channels,
        height,
        width,
        int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    )
    labels = low_frequency_dct_labels(
        channels,
        int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    )
    quality_path = Path(require(config, "carrier", "quality_probe_npz"))
    with np.load(quality_path, allow_pickle=False) as quality:
        cost_proxy = quality["cost_proxy"].astype(np.float64, copy=False)
    candidates = np.flatnonzero(np.isfinite(cost_proxy) & (cost_proxy > 0))
    ranked = candidates[np.argsort(cost_proxy[candidates], kind="stable")]
    if len(ranked) < total_modes:
        raise RuntimeError("quality probe does not contain enough frozen carrier candidates")
    selected_indices = ranked[:total_modes]
    pool = pool_tensor.numpy()
    carriers = pool[:, selected_indices]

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
    split_seed = seed + 101
    calibration_records = _records(
        "calibration", int(require(config, "splits", "calibration")),
        seed=split_seed, prompt_seed=prompt_seed, offset=0,
    )
    validation_records = _records(
        "validation", int(require(config, "splits", "validation")),
        seed=split_seed, prompt_seed=prompt_seed, offset=len(calibration_records),
    )
    test_records = _records(
        "test", int(require(config, "splits", "test")),
        seed=split_seed, prompt_seed=prompt_seed,
        offset=len(calibration_records) + len(validation_records),
    )
    all_records = calibration_records + validation_records + test_records
    if len(all_records) != int(require(config, "experiment", "base_sample_count")):
        raise ValueError("split sizes must sum to experiment.base_sample_count")

    print("stage=generate_clean_splits", flush=True)
    calibration_terminal, calibration_identity_observation = _generate_clean_terminal_pairs(
        runtime, calibration_records, latent_shape=latent_shape, batch_size=batch_size
    )
    validation_terminal, validation_identity_observation = _generate_clean_terminal_pairs(
        runtime, validation_records, latent_shape=latent_shape, batch_size=batch_size
    )
    test_terminal, test_identity_observation = _generate_clean_terminal_pairs(
        runtime, test_records, latent_shape=latent_shape, batch_size=batch_size
    )
    np.savez_compressed(
        run_dir / "cache" / "clean_terminal_roundtrip.npz",
        calibration_terminal=calibration_terminal,
        calibration_identity_observation=calibration_identity_observation,
        validation_terminal=validation_terminal,
        validation_identity_observation=validation_identity_observation,
        test_terminal=test_terminal,
        test_identity_observation=test_identity_observation,
    )

    identity_fit_full = _fit_scalar_roundtrip(calibration_terminal, calibration_identity_observation, pool)
    identity_reader = {
        "alpha": identity_fit_full["alpha"][selected_indices],
        "beta": identity_fit_full["beta"][selected_indices],
    }
    source_std = identity_fit_full["source_std"][selected_indices]
    if np.any(np.abs(identity_reader["alpha"]) <= 1e-8):
        raise RuntimeError("a frozen selected carrier has a degenerate identity affine slope")
    selected_description = [
        {
            "rank": rank,
            "pool_index": int(index),
            **labels[int(index)],
            "quality_cost_proxy": float(cost_proxy[int(index)]),
            **{name: float(values[int(index)]) for name, values in identity_fit_full.items()},
        }
        for rank, index in enumerate(selected_indices)
    ]
    (run_dir / "models" / "carrier_ranking.json").write_text(
        json.dumps(selected_description, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dither_rng = np.random.default_rng(int(require(config, "qim", "dither_seed")))
    dither_fraction = dither_rng.uniform(0.0, 1.0, size=total_modes)
    pilot_rng = np.random.default_rng(int(require(config, "qim", "pilot_seed")))
    pilot = pilot_rng.choice(np.asarray([-1, 1], dtype=np.int8), size=pilot_count)
    test_payload = _symbols_for_records(
        test_records, count=payload_count, seed=int(require(config, "qim", "symbol_seed"))
    )
    test_symbols = np.concatenate(
        (test_payload, np.broadcast_to(pilot.reshape(1, -1), (len(test_records), pilot_count))), axis=1
    ).astype(np.int8, copy=False)
    workpoints: dict[str, dict[str, Any]] = {}
    for item in configured_workpoints:
        name = str(item["name"])
        pilot_tau = float(item["pilot_tau"])
        steps = np.concatenate(
            (payload_tau * source_std[:payload_count], pilot_tau * source_std[payload_count:])
        ).astype(np.float64)
        workpoints[name] = {
            "name": name,
            "pilot_tau": pilot_tau,
            "steps": steps,
            "dither": (dither_fraction * steps).astype(np.float64),
        }

    attack_seed = int(require(config, "attacks", "seed"))
    attack_readers: dict[str, dict[str, np.ndarray]] = {"identity": identity_reader}
    calibration_images = _decode_images(runtime, calibration_terminal, batch_size=batch_size)
    for attack_index, attack in enumerate(attacks[1:], start=1):
        print(f"stage=attacked_calibration attack={attack.name}", flush=True)
        observed, _ = _attack_and_encode(
            runtime,
            calibration_images,
            attack,
            seeds=_attack_seeds(calibration_records, attack_index=attack_index, seed=attack_seed),
            batch_size=batch_size,
            retain_images=False,
        )
        fit = _fit_scalar_roundtrip(calibration_terminal, observed, carriers)
        if np.any(~np.isfinite(fit["alpha"])) or np.any(np.abs(fit["alpha"]) <= 1e-8):
            raise RuntimeError(f"attack-specific scalar reader is degenerate for {attack.name}")
        attack_readers[attack.name] = {"alpha": fit["alpha"], "beta": fit["beta"]}
    del calibration_images

    identity_thresholds: dict[str, list[dict[str, Any]]] = {}
    diagnostic_thresholds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    validation_images = _decode_images(runtime, validation_terminal, batch_size=batch_size)
    for attack_index, attack in enumerate(attacks):
        print(f"stage=attacked_validation attack={attack.name}", flush=True)
        if attack.kind == "identity":
            observed = validation_identity_observation
        else:
            observed, _ = _attack_and_encode(
                runtime,
                validation_images,
                attack,
                seeds=_attack_seeds(validation_records, attack_index=attack_index, seed=attack_seed),
                batch_size=batch_size,
                retain_images=False,
            )
        diagnostic_thresholds[attack.name] = {}
        reader = attack_readers[attack.name]
        for name, workpoint in workpoints.items():
            diagnostic_scores = _estimated_scores(
                observed,
                carriers,
                reader["alpha"],
                reader["beta"],
                workpoint["steps"],
                workpoint["dither"],
            )
            diagnostic_presence = _presence_scores(
                diagnostic_scores, pilot=pilot, expected_symbols=None, payload_count=payload_count
            )["pilot_soft_mean"]
            diagnostic_thresholds[attack.name][name] = _calibrate_thresholds(
                diagnostic_presence, target_fprs
            )
            if attack.kind == "identity":
                identity_thresholds[name] = diagnostic_thresholds[attack.name][name]
    del validation_images

    test_clean_images = _decode_images(runtime, test_terminal, batch_size=batch_size)
    watermarked: dict[str, dict[str, Any]] = {}
    for name, workpoint in workpoints.items():
        print(f"stage=write_watermark workpoint={name}", flush=True)
        watermarked[name] = _write_watermarked_test(
            runtime,
            test_terminal,
            test_clean_images,
            carriers=carriers,
            symbols=test_symbols,
            steps=workpoint["steps"],
            dither=workpoint["dither"],
            batch_size=batch_size,
        )
    preview_index = _save_previews(
        run_dir,
        test_records,
        test_clean_images,
        watermarked,
        workpoint_names,
        count_per_category=int(require(config, "preview", "count_per_category")),
        difference_scale=float(require(config, "preview", "difference_scale")),
    )

    results: dict[str, Any] = {name: {} for name in workpoint_names}
    csv_rows: list[dict[str, Any]] = []
    manifest_path = run_dir / "manifest_test.jsonl"
    for attack_index, attack in enumerate(attacks):
        print(f"stage=attacked_test attack={attack.name}", flush=True)
        seeds = _attack_seeds(test_records, attack_index=attack_index, seed=attack_seed)
        if attack.kind == "identity":
            clean_observed = test_identity_observation
            attacked_clean_images = [image.copy() for image in test_clean_images]
        else:
            clean_observed, retained = _attack_and_encode(
                runtime,
                test_clean_images,
                attack,
                seeds=seeds,
                batch_size=batch_size,
                retain_images=True,
            )
            if retained is None:
                raise AssertionError("retained attacked clean images are missing")
            attacked_clean_images = retained

        for name, workpoint in workpoints.items():
            if attack.kind == "identity":
                watermark_observed = watermarked[name]["identity_observation"]
                attacked_watermark_images = [image.copy() for image in watermarked[name]["images"]]
            else:
                watermark_observed, retained = _attack_and_encode(
                    runtime,
                    watermarked[name]["images"],
                    attack,
                    seeds=seeds,
                    batch_size=batch_size,
                    retain_images=True,
                )
                if retained is None:
                    raise AssertionError("retained attacked watermark images are missing")
                attacked_watermark_images = retained

            primary_clean_scores = _estimated_scores(
                clean_observed,
                carriers,
                identity_reader["alpha"],
                identity_reader["beta"],
                workpoint["steps"],
                workpoint["dither"],
            )
            primary_watermark_scores = _estimated_scores(
                watermark_observed,
                carriers,
                identity_reader["alpha"],
                identity_reader["beta"],
                workpoint["steps"],
                workpoint["dither"],
            )
            diagnostic_reader = attack_readers[attack.name]
            diagnostic_clean_scores = _estimated_scores(
                clean_observed,
                carriers,
                diagnostic_reader["alpha"],
                diagnostic_reader["beta"],
                workpoint["steps"],
                workpoint["dither"],
            )
            diagnostic_watermark_scores = _estimated_scores(
                watermark_observed,
                carriers,
                diagnostic_reader["alpha"],
                diagnostic_reader["beta"],
                workpoint["steps"],
                workpoint["dither"],
            )
            primary_clean_presence = _presence_scores(
                primary_clean_scores, pilot=pilot, expected_symbols=None, payload_count=payload_count
            )["pilot_soft_mean"]
            primary_watermark_presence = _presence_scores(
                primary_watermark_scores, pilot=pilot, expected_symbols=None, payload_count=payload_count
            )["pilot_soft_mean"]
            diagnostic_clean_presence = _presence_scores(
                diagnostic_clean_scores, pilot=pilot, expected_symbols=None, payload_count=payload_count
            )["pilot_soft_mean"]
            diagnostic_watermark_presence = _presence_scores(
                diagnostic_watermark_scores, pilot=pilot, expected_symbols=None, payload_count=payload_count
            )["pilot_soft_mean"]

            primary_detection = _evaluate_detection(
                primary_clean_presence, primary_watermark_presence, identity_thresholds[name]
            )
            diagnostic_detection = _evaluate_detection(
                diagnostic_clean_presence,
                diagnostic_watermark_presence,
                diagnostic_thresholds[attack.name][name],
            )
            primary_payload = _ber_summary(test_symbols[:, :payload_count], primary_watermark_scores[:, :payload_count])
            primary_pilot = _ber_summary(test_symbols[:, payload_count:], primary_watermark_scores[:, payload_count:])
            diagnostic_payload = _ber_summary(
                test_symbols[:, :payload_count], diagnostic_watermark_scores[:, :payload_count]
            )
            diagnostic_pilot = _ber_summary(
                test_symbols[:, payload_count:], diagnostic_watermark_scores[:, payload_count:]
            )
            attacked_pair_psnr = _paired_psnr(attacked_clean_images, attacked_watermark_images)
            clean_attack_psnr = None if attack.kind == "identity" else _paired_psnr(
                test_clean_images, attacked_clean_images
            )
            watermark_attack_psnr = None if attack.kind == "identity" else _paired_psnr(
                watermarked[name]["images"], attacked_watermark_images
            )
            quality = {
                "embedding_pair_psnr": summarize_values(watermarked[name]["embedding_pair_psnr"]),
                "attacked_pair_psnr": summarize_values(attacked_pair_psnr),
                "clean_attack_psnr": None if clean_attack_psnr is None else summarize_values(clean_attack_psnr),
                "watermark_attack_psnr": (
                    None if watermark_attack_psnr is None else summarize_values(watermark_attack_psnr)
                ),
            }
            entry = {
                "attack": {"name": attack.name, "kind": attack.kind, "value": attack.value},
                "primary_identity_calibration": {
                    "reader_calibration": "identity clean calibration",
                    "threshold_calibration": "identity clean validation; frozen across attacks",
                    "detection": primary_detection,
                    "payload_channel": primary_payload,
                    "pilot_channel": primary_pilot,
                },
                "diagnostic_attack_calibration": {
                    "reader_calibration": f"{attack.name} clean calibration",
                    "threshold_calibration": f"{attack.name} clean validation",
                    "detection": diagnostic_detection,
                    "payload_channel": diagnostic_payload,
                    "pilot_channel": diagnostic_pilot,
                },
                "quality": quality,
                "source_qim_accuracy": watermarked[name]["source_qim_accuracy"],
            }
            results[name][attack.name] = entry
            csv_rows.append(
                {
                    "workpoint": name,
                    "pilot_tau": workpoint["pilot_tau"],
                    "attack": attack.name,
                    "primary_auc": primary_detection["auc"],
                    "primary_tpr_0p05": _op_value(primary_detection, 0.05, "test_tpr"),
                    "primary_fpr_0p05": _op_value(primary_detection, 0.05, "test_fpr"),
                    "primary_tpr_0p01": _op_value(primary_detection, 0.01, "test_tpr"),
                    "primary_fpr_0p01": _op_value(primary_detection, 0.01, "test_fpr"),
                    "primary_payload_ber": primary_payload["bit_error_rate"],
                    "primary_pilot_ber": primary_pilot["bit_error_rate"],
                    "diagnostic_auc": diagnostic_detection["auc"],
                    "diagnostic_tpr_0p05": _op_value(diagnostic_detection, 0.05, "test_tpr"),
                    "diagnostic_fpr_0p05": _op_value(diagnostic_detection, 0.05, "test_fpr"),
                    "diagnostic_tpr_0p01": _op_value(diagnostic_detection, 0.01, "test_tpr"),
                    "diagnostic_fpr_0p01": _op_value(diagnostic_detection, 0.01, "test_fpr"),
                    "diagnostic_payload_ber": diagnostic_payload["bit_error_rate"],
                    "diagnostic_pilot_ber": diagnostic_pilot["bit_error_rate"],
                    "embedding_pair_psnr_mean": quality["embedding_pair_psnr"]["mean"],
                    "attacked_pair_psnr_mean": quality["attacked_pair_psnr"]["mean"],
                    "clean_attack_psnr_mean": (
                        None if quality["clean_attack_psnr"] is None else quality["clean_attack_psnr"]["mean"]
                    ),
                    "watermark_attack_psnr_mean": (
                        None
                        if quality["watermark_attack_psnr"] is None
                        else quality["watermark_attack_psnr"]["mean"]
                    ),
                }
            )
            append_jsonl(
                manifest_path,
                [
                    {
                        **record,
                        "attack": attack.name,
                        "workpoint": name,
                        "target_symbols": test_symbols[row].astype(int).tolist(),
                        "primary_scores": primary_watermark_scores[row].astype(float).tolist(),
                        "diagnostic_scores": diagnostic_watermark_scores[row].astype(float).tolist(),
                        "embedding_pair_psnr": float(watermarked[name]["embedding_pair_psnr"][row]),
                        "attacked_pair_psnr": float(attacked_pair_psnr[row]),
                    }
                    for row, record in enumerate(test_records)
                ],
            )
            del attacked_watermark_images
        del attacked_clean_images

    _write_csv(run_dir / "metrics" / "robustness_summary.csv", csv_rows)
    reader_names = [attack.name for attack in attacks]
    np.savez_compressed(
        run_dir / "models" / "robustness_readers.npz",
        carriers=carriers,
        selected_pool_indices=selected_indices,
        source_std=source_std,
        dither_fraction=dither_fraction,
        pilot=pilot,
        attack_names=np.asarray(reader_names),
        diagnostic_alpha=np.stack([attack_readers[name]["alpha"] for name in reader_names]),
        diagnostic_beta=np.stack([attack_readers[name]["beta"] for name in reader_names]),
    )
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "C-TQIM two-workpoint robustness with frozen identity thresholds and attack-calibrated diagnostics",
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": require(config, "splits"),
        "carrier": require(config, "carrier"),
        "qim": require(config, "qim"),
        "workpoints": configured_workpoints,
        "attacks": require(config, "attacks"),
        "detector": require(config, "detector"),
        "primary_protocol": "identity reader plus identity-validation threshold frozen across all attacks",
        "diagnostic_protocol": "attack-specific clean calibration reader plus attacked-clean-validation threshold",
        "crop_fraction_definition": "retained side length before bicubic restoration",
        "gaussian_noise_definition": "RGB standard deviation in normalized [0,1]; paired clean/watermark use the same per-sample field",
        "selected_carriers": selected_description,
        "preview_index": preview_index,
        "results": results,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    append_jsonl(
        run_dir / "manifest_clean_splits.jsonl",
        [{**record, "kind": "clean_terminal_roundtrip"} for record in all_records],
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML robustness configuration")
    parser.add_argument("--output-root", default=None, help="Override experiment.output_root")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing same-name run directory")
    args = parser.parse_args()
    result = run(load_yaml(args.config), output_override=args.output_root, overwrite=args.overwrite)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
