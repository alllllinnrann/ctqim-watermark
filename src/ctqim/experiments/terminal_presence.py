"""Identity-channel C-TQIM presence grid with paired payload-only controls.

The experiment keeps the first four QIM symbols as payload and varies a
keyed, fixed pilot length.  For every ``4 payload + k pilot`` configuration it
runs a distortion-matched ``4+k payload`` control with the same carriers,
steps, dithers, base images, and first four payload symbols.

Presence detection is calibrated on clean validation images and evaluated on
held-out clean/watermarked test images.  The primary detector is the mean
pilot-aligned QIM soft score.  Hard pilot match rate and message-agnostic
nearest-lattice confidence are retained as interpretable baselines.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ctqim.data.records import append_jsonl
from ctqim.injection.gaussian_transport import (
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
    project_latents,
)
from ctqim.injection.qim import qim_soft_scores, qim_transport, source_qim_symbols
from ctqim.metrics import bit_error_rate, psnr, summarize_values, wilson_interval
from ctqim.models.sd15 import SD15Runtime

from .config import load_yaml, require
from .terminal_qim import (
    _fit_scalar_roundtrip,
    _generate_clean_terminal_pairs,
    _records,
    _symbols_for_records,
    _tau_tag,
)


def _auc(clean_scores: np.ndarray, watermark_scores: np.ndarray) -> float:
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    watermark = np.asarray(watermark_scores, dtype=np.float64).reshape(-1)
    if clean.size == 0 or watermark.size == 0:
        raise ValueError("AUC requires nonempty clean and watermark scores")
    comparisons = watermark[:, None] - clean[None, :]
    return float(np.mean(comparisons > 0.0) + 0.5 * np.mean(comparisons == 0.0))


def _conservative_threshold(clean_scores: np.ndarray, target_fpr: float) -> float:
    """Choose a threshold with empirical ``score >= threshold`` FPR <= target."""
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    if clean.size == 0:
        raise ValueError("clean threshold calibration scores are empty")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target FPR must be in [0,1)")
    allowed = int(math.floor(target_fpr * clean.size + 1e-12))
    ordered = np.sort(clean)[::-1]
    if allowed <= 0:
        return float(np.nextafter(ordered[0], np.inf))
    if allowed >= clean.size:
        return float(-np.inf)
    # Exclude the (allowed+1)-th largest score. Ties are conservatively
    # excluded together, so the realized calibration FPR cannot exceed target.
    return float(np.nextafter(ordered[allowed], np.inf))


def _detection_summary(
    validation_clean: np.ndarray,
    test_clean: np.ndarray,
    test_watermark: np.ndarray,
    *,
    target_fprs: Sequence[float],
) -> dict[str, Any]:
    validation_clean = np.asarray(validation_clean, dtype=np.float64).reshape(-1)
    test_clean = np.asarray(test_clean, dtype=np.float64).reshape(-1)
    test_watermark = np.asarray(test_watermark, dtype=np.float64).reshape(-1)
    operating_points: list[dict[str, Any]] = []
    for target in target_fprs:
        threshold = _conservative_threshold(validation_clean, float(target))
        validation_fp = int(np.sum(validation_clean >= threshold))
        test_fp = int(np.sum(test_clean >= threshold))
        test_tp = int(np.sum(test_watermark >= threshold))
        operating_points.append(
            {
                "target_fpr": float(target),
                "threshold": threshold,
                "validation_fpr": float(validation_fp / len(validation_clean)),
                "test_fpr": float(test_fp / len(test_clean)),
                "test_fpr_wilson_95": list(wilson_interval(test_fp, len(test_clean))),
                "test_tpr": float(test_tp / len(test_watermark)),
                "test_tpr_wilson_95": list(wilson_interval(test_tp, len(test_watermark))),
                "test_false_positives": test_fp,
                "test_true_positives": test_tp,
            }
        )
    return {
        "auc": _auc(test_clean, test_watermark),
        "validation_clean_count": int(validation_clean.size),
        "test_clean_count": int(test_clean.size),
        "test_watermark_count": int(test_watermark.size),
        "operating_points": operating_points,
    }


def _hard_match_curve(
    validation_clean_matches: np.ndarray,
    test_clean_matches: np.ndarray,
    test_watermark_matches: np.ndarray,
    *,
    pilot_count: int,
) -> list[dict[str, Any]]:
    curve: list[dict[str, Any]] = []
    for threshold in range(0, pilot_count + 2):
        curve.append(
            {
                "minimum_matches": threshold,
                "minimum_match_fraction": float(threshold / pilot_count),
                "validation_fpr": float(np.mean(validation_clean_matches >= threshold)),
                "test_fpr": float(np.mean(test_clean_matches >= threshold)),
                "test_tpr": float(np.mean(test_watermark_matches >= threshold)),
            }
        )
    return curve


def _estimated_scores(
    observed_latents: np.ndarray,
    carriers: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
) -> np.ndarray:
    carrier_tensor = torch.from_numpy(carriers.astype(np.float32, copy=False))
    observed = torch.from_numpy(observed_latents.astype(np.float32, copy=False))
    projection = project_latents(observed, carrier_tensor).numpy()
    estimated = (projection - beta.reshape(1, -1)) / alpha.reshape(1, -1)
    return qim_soft_scores(
        torch.from_numpy(estimated.astype(np.float32, copy=False)),
        steps=torch.from_numpy(steps.astype(np.float32, copy=False)),
        dither=torch.from_numpy(dither.astype(np.float32, copy=False)),
    ).numpy()


def _presence_scores(
    scores: np.ndarray,
    *,
    pilot: np.ndarray | None,
    expected_symbols: np.ndarray | None,
    payload_count: int,
) -> dict[str, np.ndarray]:
    result = {"lattice_any_coset": np.mean(np.abs(scores), axis=1)}
    if pilot is not None:
        pilot_scores = scores[:, payload_count:]
        aligned = pilot_scores * pilot.reshape(1, -1)
        result["pilot_soft_mean"] = np.mean(aligned, axis=1)
        result["pilot_match_count"] = np.sum(aligned >= 0.0, axis=1).astype(np.int64)
        result["pilot_match_fraction"] = np.mean(aligned >= 0.0, axis=1)
    if expected_symbols is not None:
        result["oracle_payload_soft_mean"] = np.mean(scores * expected_symbols, axis=1)
    return result


def _decode_roundtrip(
    runtime: SD15Runtime,
    written: torch.Tensor,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    observed: list[np.ndarray] = []
    decoded_rgb: list[np.ndarray] = []
    for batch in torch.split(written, batch_size, dim=0):
        images, rgb = runtime.decode_terminal_latents(batch)
        latent, _ = runtime.encode_features(images)
        observed.append(latent.numpy())
        decoded_rgb.append(rgb.numpy())
    return np.concatenate(observed, axis=0), np.concatenate(decoded_rgb, axis=0)


def _decode_clean_rgb(
    runtime: SD15Runtime,
    terminal: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for start in range(0, len(terminal), batch_size):
        batch = torch.from_numpy(terminal[start : start + batch_size].astype(np.float32, copy=False))
        pieces.append(runtime.decode_terminal_tensors(batch).numpy().astype(np.float16))
    return np.concatenate(pieces, axis=0)


def _watermark_branch(
    *,
    runtime: SD15Runtime,
    records: Sequence[dict[str, Any]],
    terminal: np.ndarray,
    clean_rgb: np.ndarray,
    carriers: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    symbols: np.ndarray,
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
    observed, watermarked_rgb = _decode_roundtrip(runtime, written, batch_size=batch_size)
    scores = _estimated_scores(observed, carriers, alpha, beta, steps, dither)
    pair_psnr = np.asarray(
        [
            psnr(clean_rgb[index].astype(np.float32), watermarked_rgb[index])
            for index in range(len(records))
        ],
        dtype=np.float64,
    )
    return {
        "scores": scores,
        "source_symbols": source_symbols,
        "source_qim_accuracy": float(np.mean(source_symbols == symbols)),
        "pair_psnr": pair_psnr,
    }


def _ber_summary(symbols: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    ber, per_bit = bit_error_rate(symbols, scores)
    correct = int(np.sum(np.where(scores >= 0.0, 1, -1) == symbols))
    total = int(symbols.size)
    return {
        "bit_error_rate": ber,
        "per_bit_error_rate": per_bit,
        "correct": correct,
        "total": total,
        "bit_accuracy_wilson_95": list(wilson_interval(correct, total)),
    }


def _write_grid_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = [
        "pilot_count",
        "total_modes",
        "pilot_tau",
        "branch",
        "payload_bit_error_rate",
        "extra_bit_error_rate",
        "all_bit_error_rate",
        "mean_pair_psnr",
        "pilot_soft_auc",
        "pilot_hard_auc",
        "lattice_auc",
        "oracle_payload_auc",
        "soft_tpr_at_target_0p05",
        "soft_test_fpr_at_target_0p05",
        "soft_tpr_at_target_0p01",
        "soft_test_fpr_at_target_0p01",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _op_value(summary: dict[str, Any] | None, target: float, field: str) -> float | None:
    if summary is None:
        return None
    for point in summary["operating_points"]:
        if abs(float(point["target_fpr"]) - target) < 1e-12:
            return float(point[field])
    return None


def run(config: dict[str, Any], *, output_override: str | None, overwrite: bool) -> Path:
    if require(config, "experiment", "attack") != "identity":
        raise ValueError("this experiment is intentionally identity/no-attack only")
    if require(config, "carrier", "family") != "low_frequency_dct":
        raise ValueError("only low_frequency_dct carriers are supported")

    output_root = Path(output_override or require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; use --overwrite to replace it")
        shutil.rmtree(run_dir)
    for directory in ("cache", "metrics", "models"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    payload_count = int(require(config, "grid", "payload_count"))
    pilot_counts = [int(value) for value in require(config, "grid", "pilot_counts")]
    pilot_taus = [float(value) for value in require(config, "grid", "pilot_taus")]
    payload_tau = float(require(config, "grid", "payload_tau"))
    if payload_count <= 0 or not pilot_counts or not pilot_taus:
        raise ValueError("payload count, pilot counts, and pilot taus must be positive")
    if pilot_counts != sorted(set(pilot_counts)) or any(value <= 0 for value in pilot_counts):
        raise ValueError("pilot_counts must be unique, sorted, and positive")
    if any(value <= 0 for value in pilot_taus) or payload_tau <= 0:
        raise ValueError("all QIM taus must be positive")
    max_total = payload_count + max(pilot_counts)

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
    valid = np.isfinite(cost_proxy) & (cost_proxy > 0)
    candidates = np.flatnonzero(valid)
    ranked = candidates[np.argsort(cost_proxy[candidates], kind="stable")]
    if len(ranked) < max_total:
        raise RuntimeError("quality probe does not contain enough valid carrier candidates")
    selected_max = ranked[:max_total]
    pool = pool_tensor.numpy()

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
        "calibration", int(require(config, "splits", "calibration")),
        seed=seed + 101, prompt_seed=prompt_seed, offset=0,
    )
    validation_records = _records(
        "validation", int(require(config, "splits", "validation")),
        seed=seed + 101, prompt_seed=prompt_seed, offset=len(calibration_records),
    )
    test_records = _records(
        "test", int(require(config, "splits", "test")),
        seed=seed + 101, prompt_seed=prompt_seed,
        offset=len(calibration_records) + len(validation_records),
    )
    all_records = calibration_records + validation_records + test_records
    if len(all_records) != int(require(config, "grid", "base_sample_count")):
        raise ValueError("split sizes must sum to grid.base_sample_count")

    cache_value = require(config, "experiment").get("reuse_clean_roundtrip_cache")
    if cache_value is None:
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
        reused_cache = None
    else:
        reused_cache = Path(str(cache_value))
        with np.load(reused_cache, allow_pickle=False) as cache:
            calibration_terminal = cache["calibration_terminal"].astype(np.float32, copy=False)
            calibration_observation = cache["calibration_observation"].astype(np.float32, copy=False)
            validation_terminal = cache["validation_terminal"].astype(np.float32, copy=False)
            validation_observation = cache["validation_observation"].astype(np.float32, copy=False)
            test_terminal = cache["test_terminal"].astype(np.float32, copy=False)
            test_observation = cache["test_observation"].astype(np.float32, copy=False)

    fit = _fit_scalar_roundtrip(calibration_terminal, calibration_observation, pool)
    if np.any(np.abs(fit["alpha"][selected_max]) <= 1e-8):
        raise RuntimeError("selected carrier has a degenerate affine slope")
    selected_description = [
        {
            "rank": rank,
            "pool_index": int(index),
            **labels[int(index)],
            "quality_cost_proxy": float(cost_proxy[int(index)]),
            **{name: float(values[int(index)]) for name, values in fit.items()},
        }
        for rank, index in enumerate(selected_max)
    ]
    (run_dir / "models" / "carrier_ranking.json").write_text(
        json.dumps(selected_description, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dither_rng = np.random.default_rng(int(require(config, "qim", "dither_seed")))
    dither_fraction_max = dither_rng.uniform(0.0, 1.0, size=max_total)
    pilot_rng = np.random.default_rng(int(require(config, "qim", "pilot_seed")))
    pilot_max = pilot_rng.choice(np.asarray([-1, 1], dtype=np.int8), size=max(pilot_counts))
    validation_payload_max = _symbols_for_records(
        validation_records, count=max_total, seed=int(require(config, "qim", "symbol_seed"))
    )
    test_payload_max = _symbols_for_records(
        test_records, count=max_total, seed=int(require(config, "qim", "symbol_seed"))
    )
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    if not target_fprs or any(not 0.0 <= value < 1.0 for value in target_fprs):
        raise ValueError("detector.target_fprs must be a nonempty list in [0,1)")

    # Decode the held-out clean reference once; every branch uses the same base
    # terminal samples, so quality comparisons are exactly paired.
    clean_test_rgb = _decode_clean_rgb(runtime, test_terminal, batch_size=batch_size)

    results: dict[str, Any] = {}
    grid_rows: list[dict[str, Any]] = []
    manifest_path = run_dir / "manifest_test.jsonl"

    for pilot_count in pilot_counts:
        total_modes = payload_count + pilot_count
        indices = selected_max[:total_modes]
        carriers = pool[:, indices]
        alpha = fit["alpha"][indices]
        beta = fit["beta"][indices]
        source_std = fit["source_std"][indices]
        pilot = pilot_max[:pilot_count]
        validation_payload = validation_payload_max[:, :total_modes]
        test_payload = test_payload_max[:, :total_modes]
        mixed_validation_symbols = validation_payload.copy()
        mixed_validation_symbols[:, payload_count:] = pilot.reshape(1, -1)
        mixed_test_symbols = test_payload.copy()
        mixed_test_symbols[:, payload_count:] = pilot.reshape(1, -1)

        count_results: dict[str, Any] = {}
        for pilot_tau in pilot_taus:
            steps = np.concatenate(
                (
                    payload_tau * source_std[:payload_count],
                    pilot_tau * source_std[payload_count:],
                )
            ).astype(np.float64)
            dither = (dither_fraction_max[:total_modes] * steps).astype(np.float64)

            validation_clean_scores = _estimated_scores(
                validation_observation, carriers, alpha, beta, steps, dither
            )
            test_clean_scores = _estimated_scores(test_observation, carriers, alpha, beta, steps, dither)
            validation_clean_mixed = _presence_scores(
                validation_clean_scores,
                pilot=pilot,
                expected_symbols=mixed_validation_symbols,
                payload_count=payload_count,
            )
            test_clean_mixed = _presence_scores(
                test_clean_scores,
                pilot=pilot,
                expected_symbols=mixed_test_symbols,
                payload_count=payload_count,
            )
            validation_clean_pure = _presence_scores(
                validation_clean_scores,
                pilot=None,
                expected_symbols=validation_payload,
                payload_count=payload_count,
            )
            test_clean_pure = _presence_scores(
                test_clean_scores,
                pilot=None,
                expected_symbols=test_payload,
                payload_count=payload_count,
            )

            mixed = _watermark_branch(
                runtime=runtime,
                records=test_records,
                terminal=test_terminal,
                clean_rgb=clean_test_rgb,
                carriers=carriers,
                alpha=alpha,
                beta=beta,
                steps=steps,
                dither=dither,
                symbols=mixed_test_symbols,
                batch_size=batch_size,
            )
            pure = _watermark_branch(
                runtime=runtime,
                records=test_records,
                terminal=test_terminal,
                clean_rgb=clean_test_rgb,
                carriers=carriers,
                alpha=alpha,
                beta=beta,
                steps=steps,
                dither=dither,
                symbols=test_payload,
                batch_size=batch_size,
            )
            mixed_presence = _presence_scores(
                mixed["scores"], pilot=pilot, expected_symbols=mixed_test_symbols, payload_count=payload_count
            )
            pure_presence = _presence_scores(
                pure["scores"], pilot=None, expected_symbols=test_payload, payload_count=payload_count
            )

            mixed_pilot_soft = _detection_summary(
                validation_clean_mixed["pilot_soft_mean"],
                test_clean_mixed["pilot_soft_mean"],
                mixed_presence["pilot_soft_mean"],
                target_fprs=target_fprs,
            )
            mixed_pilot_hard = _detection_summary(
                validation_clean_mixed["pilot_match_fraction"],
                test_clean_mixed["pilot_match_fraction"],
                mixed_presence["pilot_match_fraction"],
                target_fprs=target_fprs,
            )
            mixed_lattice = _detection_summary(
                validation_clean_mixed["lattice_any_coset"],
                test_clean_mixed["lattice_any_coset"],
                mixed_presence["lattice_any_coset"],
                target_fprs=target_fprs,
            )
            pure_lattice = _detection_summary(
                validation_clean_pure["lattice_any_coset"],
                test_clean_pure["lattice_any_coset"],
                pure_presence["lattice_any_coset"],
                target_fprs=target_fprs,
            )
            pure_oracle = _detection_summary(
                validation_clean_pure["oracle_payload_soft_mean"],
                test_clean_pure["oracle_payload_soft_mean"],
                pure_presence["oracle_payload_soft_mean"],
                target_fprs=target_fprs,
            )

            mixed_payload_ber = _ber_summary(
                mixed_test_symbols[:, :payload_count], mixed["scores"][:, :payload_count]
            )
            mixed_pilot_ber = _ber_summary(
                mixed_test_symbols[:, payload_count:], mixed["scores"][:, payload_count:]
            )
            mixed_all_ber = _ber_summary(mixed_test_symbols, mixed["scores"])
            pure_payload_ber = _ber_summary(test_payload, pure["scores"])
            pure_first_ber = _ber_summary(
                test_payload[:, :payload_count], pure["scores"][:, :payload_count]
            )
            pure_extra_ber = _ber_summary(
                test_payload[:, payload_count:], pure["scores"][:, payload_count:]
            )

            tag = _tau_tag(pilot_tau)
            entry = {
                "pilot_count": pilot_count,
                "total_modes": total_modes,
                "payload_tau": payload_tau,
                "pilot_tau": pilot_tau,
                "selected_pool_indices": [int(value) for value in indices],
                "steps_per_mode": [float(value) for value in steps],
                "pilot_symbols": pilot.astype(int).tolist(),
                "mixed": {
                    "payload_channel": mixed_payload_ber,
                    "pilot_channel": mixed_pilot_ber,
                    "all_channel": mixed_all_ber,
                    "source_qim_accuracy": mixed["source_qim_accuracy"],
                    "quality": summarize_values(mixed["pair_psnr"]),
                    "presence": {
                        "pilot_soft": mixed_pilot_soft,
                        "pilot_hard": mixed_pilot_hard,
                        "pilot_hard_full_curve": _hard_match_curve(
                            validation_clean_mixed["pilot_match_count"],
                            test_clean_mixed["pilot_match_count"],
                            mixed_presence["pilot_match_count"],
                            pilot_count=pilot_count,
                        ),
                        "lattice_any_coset": mixed_lattice,
                    },
                },
                "pure_payload": {
                    "first_four_channel": pure_first_ber,
                    "extra_channel": pure_extra_ber,
                    "all_channel": pure_payload_ber,
                    "source_qim_accuracy": pure["source_qim_accuracy"],
                    "quality": summarize_values(pure["pair_psnr"]),
                    "presence": {
                        "lattice_any_coset": pure_lattice,
                        "oracle_payload_soft": pure_oracle,
                        "oracle_warning": "requires the expected per-image payload and is not blind presence detection",
                    },
                },
            }
            count_results[tag] = entry

            for branch, branch_data in (("mixed", entry["mixed"]), ("pure_payload", entry["pure_payload"])):
                if branch == "mixed":
                    soft = branch_data["presence"]["pilot_soft"]
                    pilot_soft_auc = soft["auc"]
                    pilot_hard_auc = branch_data["presence"]["pilot_hard"]["auc"]
                    oracle_auc = None
                    payload_ber = branch_data["payload_channel"]["bit_error_rate"]
                    extra_ber = branch_data["pilot_channel"]["bit_error_rate"]
                    all_ber = branch_data["all_channel"]["bit_error_rate"]
                else:
                    soft = None
                    pilot_soft_auc = None
                    pilot_hard_auc = None
                    oracle_auc = branch_data["presence"]["oracle_payload_soft"]["auc"]
                    payload_ber = branch_data["first_four_channel"]["bit_error_rate"]
                    extra_ber = branch_data["extra_channel"]["bit_error_rate"]
                    all_ber = branch_data["all_channel"]["bit_error_rate"]
                grid_rows.append(
                    {
                        "pilot_count": pilot_count,
                        "total_modes": total_modes,
                        "pilot_tau": pilot_tau,
                        "branch": branch,
                        "payload_bit_error_rate": payload_ber,
                        "extra_bit_error_rate": extra_ber,
                        "all_bit_error_rate": all_ber,
                        "mean_pair_psnr": branch_data["quality"]["mean"],
                        "pilot_soft_auc": pilot_soft_auc,
                        "pilot_hard_auc": pilot_hard_auc,
                        "lattice_auc": branch_data["presence"]["lattice_any_coset"]["auc"],
                        "oracle_payload_auc": oracle_auc,
                        "soft_tpr_at_target_0p05": _op_value(soft, 0.05, "test_tpr"),
                        "soft_test_fpr_at_target_0p05": _op_value(soft, 0.05, "test_fpr"),
                        "soft_tpr_at_target_0p01": _op_value(soft, 0.01, "test_tpr"),
                        "soft_test_fpr_at_target_0p01": _op_value(soft, 0.01, "test_fpr"),
                    }
                )

            append_jsonl(
                manifest_path,
                [
                    {
                        **record,
                        "pilot_count": pilot_count,
                        "total_modes": total_modes,
                        "pilot_tau": pilot_tau,
                        "branch": branch,
                        "target_symbols": symbols[row].astype(int).tolist(),
                        "readout_scores": result["scores"][row].astype(float).tolist(),
                        "pair_psnr": float(result["pair_psnr"][row]),
                    }
                    for branch, symbols, result in (
                        ("mixed", mixed_test_symbols, mixed),
                        ("pure_payload", test_payload, pure),
                    )
                    for row, record in enumerate(test_records)
                ],
            )
        results[f"pilot_{pilot_count}"] = count_results

    _write_grid_csv(run_dir / "metrics" / "grid_summary.csv", grid_rows)
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "identity/no-attack presence and payload-capacity grid",
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": require(config, "splits"),
        "carrier": require(config, "carrier"),
        "grid": require(config, "grid"),
        "qim": require(config, "qim"),
        "detector": require(config, "detector"),
        "reused_clean_roundtrip_cache": None if reused_cache is None else str(reused_cache),
        "paired_control": (
            "4 payload + k fixed pilot versus 4+k random payload; identical carriers, "
            "steps, dithers, base images, and first four payload symbols"
        ),
        "carrier_ranking": selected_description,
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
        [{**record, "attack": "identity", "kind": "clean_terminal_roundtrip"} for record in all_records],
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML presence-grid configuration")
    parser.add_argument("--output-root", default=None, help="Override experiment.output_root")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing same-name run directory")
    args = parser.parse_args()
    result = run(load_yaml(args.config), output_override=args.output_root, overwrite=args.overwrite)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
