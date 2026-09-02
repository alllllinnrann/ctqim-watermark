"""Locked SD3.5 C-TQIM evaluation with a clean-only threshold sweep.

The writer and reader parameters are loaded from a completed SD3.5 robustness
sweep.  Clean scores from its frozen 1000-host threshold split choose one
worst-condition threshold for each requested target FPR.  A disjoint 5000-host
test is then generated in restartable chunks without retaining RGB images.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ctqim.attacks import ImageAttack, apply_attack_batch, parse_attacks
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers
from ctqim.models.sd15 import make_initial_latents
from ctqim.models.sd35 import SD35Runtime

from .config import load_yaml, require
from .terminal_blur2_spatial import _write_images
from .terminal_presence import _conservative_threshold
from .terminal_qim import _records
from .terminal_robustness import _attack_seeds, _decode_images
from .terminal_sd35_robustness_sweep import _encode_project, _presence, _runtime, _tag


def _auc_fast(clean_scores: np.ndarray, watermark_scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    watermark = np.asarray(watermark_scores, dtype=np.float64).reshape(-1)
    if clean.size == 0 or watermark.size == 0:
        raise ValueError("AUC requires nonempty score arrays")
    values = np.concatenate([clean, watermark])
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    rank_sum = float(np.sum(ranks[clean.size :]))
    return float(
        (rank_sum - watermark.size * (watermark.size + 1) / 2.0)
        / (clean.size * watermark.size)
    )


def _partial_auc_fast(
    clean_scores: np.ndarray, watermark_scores: np.ndarray, max_fpr: float
) -> dict[str, float]:
    """Normalized trapezoidal partial AUC with tied scores grouped together."""
    clean = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    watermark = np.asarray(watermark_scores, dtype=np.float64).reshape(-1)
    if clean.size == 0 or watermark.size == 0:
        raise ValueError("partial AUC requires nonempty score arrays")
    if not 0.0 < max_fpr <= 1.0:
        raise ValueError("max_fpr must be in (0,1]")
    values = np.concatenate([clean, watermark])
    labels = np.concatenate(
        [np.zeros(clean.size, dtype=np.int8), np.ones(watermark.size, dtype=np.int8)]
    )
    order = np.argsort(-values, kind="stable")
    values = values[order]
    labels = labels[order]
    fpr = [0.0]
    tpr = [0.0]
    false_positives = 0
    true_positives = 0
    start = 0
    while start < len(values) and fpr[-1] < max_fpr:
        stop = start + 1
        while stop < len(values) and values[stop] == values[start]:
            stop += 1
        group = labels[start:stop]
        false_positives += int(np.sum(group == 0))
        true_positives += int(np.sum(group == 1))
        fpr.append(false_positives / float(clean.size))
        tpr.append(true_positives / float(watermark.size))
        start = stop
    x = np.asarray(fpr, dtype=np.float64)
    y = np.asarray(tpr, dtype=np.float64)
    if x[-1] < max_fpr:
        x = np.append(x, max_fpr)
        y = np.append(y, y[-1])
    elif x[-1] > max_fpr:
        before = len(x) - 2
        fraction = (max_fpr - x[before]) / (x[-1] - x[before])
        y[-1] = y[before] + fraction * (y[-1] - y[before])
        x[-1] = max_fpr
    raw = float(np.trapezoid(y, x))
    return {
        "max_fpr": float(max_fpr),
        "raw_area": raw,
        "normalized_area": float(raw / max_fpr),
    }


def _workpoint_stem(pilot_count: int, tau: float) -> str:
    return f"pilot_{pilot_count:03d}_tau_{_tag(tau)}"


def _load_frozen(
    config: dict[str, Any], attacks: Sequence[ImageAttack]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    frozen = require(config, "frozen_source")
    source_dir = Path(require(frozen, "run_dir"))
    if not (source_dir / "EVALUATION_COMPLETE").is_file():
        raise FileNotFoundError(f"frozen source is incomplete: {source_dir}")
    summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    source_config = json.loads(
        (source_dir / "config.resolved.json").read_text(encoding="utf-8")
    )
    if summary.get("status") != "completed":
        raise ValueError("frozen source summary is not completed")
    if source_config["model"] != require(config, "model"):
        raise ValueError("frozen source model differs from locked config")
    if source_config["attacks"]["items"] != require(config, "attacks", "items"):
        raise ValueError("frozen source attacks differ from locked config")

    pilot_count = int(require(frozen, "pilot_count"))
    tau = float(require(frozen, "tau"))
    ranking_path = source_dir / "models" / "carrier_ranking.npz"
    key_path = source_dir / "models" / "sweep_key.npz"
    with np.load(ranking_path, allow_pickle=False) as ranking:
        ranked = ranking["selected_pool_indices"].astype(np.int64, copy=False)
        alpha_all = ranking["alpha"].astype(np.float64, copy=False)
        beta_all = ranking["beta"].astype(np.float64, copy=False)
        source_std_all = ranking["source_std"].astype(np.float64, copy=False)
    with np.load(key_path, allow_pickle=False) as key:
        dither_fraction = key["dither_fraction"].astype(np.float64, copy=False)
        target_pilot = key["target_pilot"].astype(np.int8, copy=False)
    if pilot_count > len(ranked) or pilot_count > len(dither_fraction):
        raise ValueError("frozen source does not contain the requested pilot count")
    indices = ranked[:pilot_count]
    steps = tau * source_std_all[indices]
    writer = {
        "indices": indices,
        "alpha": alpha_all[indices],
        "beta": beta_all[indices],
        "steps": steps,
        "dither": dither_fraction[:pilot_count] * steps,
        "pilot": target_pilot[:pilot_count],
    }

    workpoint = _workpoint_stem(pilot_count, tau)
    score_path = source_dir / "workpoints" / f"{workpoint}.npz"
    metadata_path = source_dir / "workpoints" / f"{workpoint}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["pilot_count"] != pilot_count or float(metadata["tau"]) != tau:
        raise ValueError("frozen workpoint metadata disagrees with config")
    threshold_count = int(require(frozen, "threshold_clean_count"))
    threshold_clean: dict[str, np.ndarray] = {}
    with np.load(score_path, allow_pickle=False) as scores:
        for attack in attacks:
            key_name = f"clean__{attack.name}"
            if key_name not in scores.files:
                raise KeyError(f"frozen workpoint is missing {key_name}")
            values = scores[key_name].astype(np.float64, copy=False)
            if len(values) != threshold_count:
                raise ValueError(
                    f"{key_name} has {len(values)} scores, expected {threshold_count}"
                )
            threshold_clean[attack.name] = values
    verification = {
        "source_dir": str(source_dir),
        "source_status": summary["status"],
        "source_created_utc": summary.get("created_utc"),
        "workpoint": workpoint,
        "pilot_count": pilot_count,
        "tau": tau,
        "threshold_clean_count": threshold_count,
        "ranking_count": int(len(ranked)),
        "selected_pool_indices": indices.tolist(),
        "steps": steps.tolist(),
        "dither": writer["dither"].tolist(),
        "pilot": writer["pilot"].tolist(),
        "source_workpoint_psnr": metadata.get("embedding_psnr"),
    }
    return writer, threshold_clean, verification


def _threshold_operating_points(
    threshold_clean: dict[str, np.ndarray], target_fprs: Sequence[float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in target_fprs:
        per_attack_thresholds = {
            name: _conservative_threshold(values, float(target))
            for name, values in threshold_clean.items()
        }
        threshold = max(per_attack_thresholds.values())
        calibration = {
            name: {
                "false_positives": int(np.sum(values >= threshold)),
                "fpr": float(np.mean(values >= threshold)),
            }
            for name, values in threshold_clean.items()
        }
        output.append(
            {
                "target_fpr": float(target),
                "threshold": float(threshold),
                "per_attack_thresholds": per_attack_thresholds,
                "threshold_calibration": calibration,
                "worst_threshold_calibration_fpr": float(
                    max(value["fpr"] for value in calibration.values())
                ),
            }
        )
    return output


def _chunk_path(directory: Path, start: int, stop: int) -> Path:
    return directory / f"locked_{start:05d}_{stop:05d}.npz"


def _write_chunk(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _generate_terminal(
    runtime: SD35Runtime,
    records: Sequence[dict[str, Any]],
    *,
    latent_shape: Sequence[int],
    batch_size: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        source = make_initial_latents(
            [int(item["seed"]) for item in batch],
            channels=int(latent_shape[0]),
            height=int(latent_shape[1]),
            width=int(latent_shape[2]),
        )
        terminal = runtime.denoise_to_terminal_latents(
            [str(item["prompt"]) for item in batch], source
        )
        parts.append(terminal.numpy().astype(np.float32, copy=False))
    return np.concatenate(parts, axis=0)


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
    attack_seed: int,
) -> dict[str, np.ndarray]:
    began = time.perf_counter()
    shape = [int(value) for value in require(config, "model", "latent_shape")]
    terminal = _generate_terminal(
        runtime, records, latent_shape=shape, batch_size=batch_size
    )
    clean_images = _decode_images(runtime, terminal, batch_size=batch_size)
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
        "embedding_psnr": np.asarray(written["embedding_psnr"], dtype=np.float32)
    }
    for attack_index, attack in enumerate(attacks):
        seeds = _attack_seeds(records, attack_index=attack_index, seed=attack_seed)
        clean_attacked = apply_attack_batch(clean_images, attack, seeds=seeds)
        watermark_attacked = apply_attack_batch(written["images"], attack, seeds=seeds)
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
        arrays[f"clean__{attack.name}"] = _presence(
            clean_projection,
            indices=writer["indices"],
            alpha=writer["alpha"],
            beta=writer["beta"],
            steps=writer["steps"],
            dither=writer["dither"],
            pilot=writer["pilot"],
        ).astype(np.float32)
        arrays[f"watermark__{attack.name}"] = _presence(
            watermark_projection,
            indices=writer["indices"],
            alpha=writer["alpha"],
            beta=writer["beta"],
            steps=writer["steps"],
            dither=writer["dither"],
            pilot=writer["pilot"],
        ).astype(np.float32)
        del clean_attacked, watermark_attacked, clean_projection, watermark_projection
    arrays["elapsed_seconds"] = np.asarray(
        [time.perf_counter() - began], dtype=np.float64
    )
    return arrays


def _load_chunks(
    chunk_paths: Sequence[Path], attacks: Sequence[ImageAttack]
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, float]:
    pieces: dict[str, dict[str, list[np.ndarray]]] = {
        attack.name: {"clean": [], "watermark": []} for attack in attacks
    }
    quality: list[np.ndarray] = []
    elapsed = 0.0
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as values:
            for attack in attacks:
                pieces[attack.name]["clean"].append(values[f"clean__{attack.name}"])
                pieces[attack.name]["watermark"].append(
                    values[f"watermark__{attack.name}"]
                )
            quality.append(values["embedding_psnr"])
            elapsed += float(values["elapsed_seconds"][0])
    scores = {
        attack.name: {
            kind: np.concatenate(pieces[attack.name][kind]).astype(
                np.float64, copy=False
            )
            for kind in ("clean", "watermark")
        }
        for attack in attacks
    }
    return scores, np.concatenate(quality).astype(np.float64, copy=False), elapsed


def _summarize(
    scores: dict[str, dict[str, np.ndarray]],
    threshold_points: Sequence[dict[str, Any]],
    *,
    default_target_fpr: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ranking_metrics = {
        name: {
            "auc": _auc_fast(values["clean"], values["watermark"]),
            "pauc_0p01": _partial_auc_fast(
                values["clean"], values["watermark"], 0.01
            )["normalized_area"],
        }
        for name, values in scores.items()
    }
    operating_points: list[dict[str, Any]] = []
    for threshold_point in threshold_points:
        target = float(threshold_point["target_fpr"])
        threshold = float(threshold_point["threshold"])
        per_attack: dict[str, Any] = {}
        for name, values in scores.items():
            clean = values["clean"]
            watermark = values["watermark"]
            false_positives = int(np.sum(clean >= threshold))
            true_positives = int(np.sum(watermark >= threshold))
            per_attack[name] = {
                **ranking_metrics[name],
                "pauc_at_target_fpr": _partial_auc_fast(
                    clean, watermark, target
                )["normalized_area"],
                "tpr": float(true_positives / len(watermark)),
                "fpr": float(false_positives / len(clean)),
                "true_positives": true_positives,
                "false_positives": false_positives,
                "clean_count": int(len(clean)),
                "watermark_count": int(len(watermark)),
                "threshold_calibration_false_positives": threshold_point[
                    "threshold_calibration"
                ][name]["false_positives"],
                "threshold_calibration_fpr": threshold_point[
                    "threshold_calibration"
                ][name]["fpr"],
            }
        values = list(per_attack.values())
        min_tpr = min(value["tpr"] for value in values)
        max_fpr = max(value["fpr"] for value in values)
        operating_points.append(
            {
                "target_fpr": target,
                "is_default": bool(abs(target - default_target_fpr) < 1e-12),
                "threshold": threshold,
                "macro_auc": float(np.mean([value["auc"] for value in values])),
                "macro_pauc_0p01": float(
                    np.mean([value["pauc_0p01"] for value in values])
                ),
                "macro_pauc_at_target_fpr": float(
                    np.mean([value["pauc_at_target_fpr"] for value in values])
                ),
                "macro_tpr": float(np.mean([value["tpr"] for value in values])),
                "macro_fpr": float(np.mean([value["fpr"] for value in values])),
                "worst_tpr": float(min_tpr),
                "worst_tpr_conditions": [
                    name for name, value in per_attack.items() if value["tpr"] == min_tpr
                ],
                "worst_fpr": float(max_fpr),
                "worst_fpr_conditions": [
                    name for name, value in per_attack.items() if value["fpr"] == max_fpr
                ],
                "worst_threshold_calibration_fpr": threshold_point[
                    "worst_threshold_calibration_fpr"
                ],
                "per_attack": per_attack,
            }
        )
    default = next(point for point in operating_points if point["is_default"])
    return operating_points, default


def _write_csvs(
    metrics_dir: Path, operating_points: Sequence[dict[str, Any]]
) -> None:
    summary_fields = [
        "target_fpr",
        "is_default",
        "threshold",
        "macro_auc",
        "macro_pauc_0p01",
        "macro_pauc_at_target_fpr",
        "macro_tpr",
        "macro_fpr",
        "worst_tpr",
        "worst_tpr_conditions",
        "worst_fpr",
        "worst_fpr_conditions",
        "worst_threshold_calibration_fpr",
    ]
    with (metrics_dir / "operating_points_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for point in operating_points:
            writer.writerow(
                {
                    key: ";".join(point[key])
                    if key.endswith("_conditions")
                    else point[key]
                    for key in summary_fields
                }
            )
    attack_fields = [
        "target_fpr",
        "is_default",
        "threshold",
        "attack",
        "auc",
        "pauc_0p01",
        "pauc_at_target_fpr",
        "tpr",
        "fpr",
        "true_positives",
        "false_positives",
        "clean_count",
        "watermark_count",
        "threshold_calibration_fpr",
        "threshold_calibration_false_positives",
    ]
    with (metrics_dir / "per_attack_operating_points.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=attack_fields)
        writer.writeheader()
        for point in operating_points:
            for attack, metrics in point["per_attack"].items():
                writer.writerow(
                    {
                        "target_fpr": point["target_fpr"],
                        "is_default": point["is_default"],
                        "threshold": point["threshold"],
                        "attack": attack,
                        **metrics,
                    }
                )
    curve_fields = [
        "target_fpr",
        "threshold",
        "series",
        "tpr",
        "fpr",
        "false_positives",
    ]
    with (metrics_dir / "tpr_fpr_operating_curve.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=curve_fields)
        writer.writeheader()
        for point in operating_points:
            writer.writerow(
                {
                    "target_fpr": point["target_fpr"],
                    "threshold": point["threshold"],
                    "series": "macro",
                    "tpr": point["macro_tpr"],
                    "fpr": point["macro_fpr"],
                    "false_positives": sum(
                        value["false_positives"]
                        for value in point["per_attack"].values()
                    ),
                }
            )
            for attack, metrics in point["per_attack"].items():
                writer.writerow(
                    {
                        "target_fpr": point["target_fpr"],
                        "threshold": point["threshold"],
                        "series": attack,
                        "tpr": metrics["tpr"],
                        "fpr": metrics["fpr"],
                        "false_positives": metrics["false_positives"],
                    }
                )


def run(config: dict[str, Any], *, resume: bool) -> Path:
    output_root = Path(require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists() and not resume:
        raise FileExistsError(f"run directory exists: {run_dir}; use --resume")
    chunk_dir = run_dir / "cache" / "locked_chunks"
    metrics_dir = run_dir / "metrics"
    model_dir = run_dir / "models"
    for directory in (chunk_dir, metrics_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)
    resolved = run_dir / "config.resolved.json"
    if resolved.exists():
        if json.loads(resolved.read_text(encoding="utf-8")) != config:
            raise ValueError("resume config differs from existing config")
    else:
        resolved.write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    attacks = parse_attacks(require(config, "attacks", "items"))
    writer, threshold_clean, verification = _load_frozen(config, attacks)
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    default_target = float(require(config, "detector", "default_target_fpr"))
    if target_fprs != sorted(set(target_fprs)):
        raise ValueError("target_fprs must be sorted and unique")
    if not any(abs(value - default_target) < 1e-12 for value in target_fprs):
        raise ValueError("default_target_fpr must be included in target_fprs")
    threshold_points = _threshold_operating_points(threshold_clean, target_fprs)
    np.savez_compressed(
        run_dir / "cache" / "threshold_clean_scores.npz",
        **{f"clean__{name}": values.astype(np.float32) for name, values in threshold_clean.items()},
    )
    (model_dir / "frozen_writer.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    locked = require(config, "locked_test")
    count = int(require(locked, "count"))
    chunk_size = int(require(locked, "chunk_size"))
    records = _records(
        "locked_test",
        count,
        seed=int(require(locked, "seed")),
        prompt_seed=int(require(locked, "prompt_seed")),
        offset=int(require(locked, "global_offset")),
    )
    runtime = _runtime(config)
    batch_size = int(require(config, "runtime", "batch_size"))
    maximum = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    attack_seed = int(require(config, "attacks", "seed"))
    chunk_paths: list[Path] = []
    began = time.perf_counter()
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        path = _chunk_path(chunk_dir, start, stop)
        chunk_paths.append(path)
        if path.exists():
            print(f"stage=locked_test cached={stop}/{count}", flush=True)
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
            attack_seed=attack_seed,
        )
        _write_chunk(path, arrays)
        print(f"stage=locked_test completed={stop}/{count}", flush=True)

    scores, quality, chunk_compute_seconds = _load_chunks(chunk_paths, attacks)
    np.savez_compressed(
        run_dir / "cache" / "locked_scores.npz",
        **{
            f"{kind}__{attack}": values[kind].astype(np.float32)
            for attack, values in scores.items()
            for kind in ("clean", "watermark")
        },
        embedding_psnr=quality.astype(np.float32),
    )
    operating_points, default_point = _summarize(
        scores, threshold_points, default_target_fpr=default_target
    )
    _write_csvs(metrics_dir, operating_points)
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds_this_invocation": float(time.perf_counter() - began),
        "chunk_compute_seconds": float(chunk_compute_seconds),
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "carrier": require(config, "carrier"),
        "attacks": require(config, "attacks"),
        "detector": require(config, "detector"),
        "locked_test": require(config, "locked_test"),
        "frozen_verification": verification,
        "threshold_protocol": "clean-only 1000-host per-attack conservative thresholds; maximum threshold shared across attacks",
        "threshold_operating_points": threshold_points,
        "embedding_psnr": {
            "mean": float(np.mean(quality)),
            "median": float(np.median(quality)),
            "min": float(np.min(quality)),
            "max": float(np.max(quality)),
        },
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
