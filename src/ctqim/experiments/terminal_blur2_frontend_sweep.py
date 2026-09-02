"""Blur2 correction-front-end sweep over cached RGB pairs.

Candidate selection is restricted to cross-validation inside calibration.
Validation is used only for thresholds; test remains held out.  Reported
detectors all end in one VAE encode per branch plus the original 16-pilot
analytic QIM reader.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter

from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers
from ctqim.models.sd15 import SD15Runtime

from .config import load_yaml, require
from .terminal_presence import _auc
from .terminal_qim import _fit_scalar_roundtrip
from .terminal_robustness import _calibrate_thresholds, _evaluate_detection
from .terminal_robustness_learned import _fit_binary_logistic, _load_cache, _logistic_score, _project, _qim_scores


def _qim_presence(
    latent: np.ndarray,
    *,
    pool: np.ndarray,
    selected_indices: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    pilot: np.ndarray,
) -> np.ndarray:
    projection = _project(latent, pool)[:, selected_indices]
    score = _qim_scores(projection, alpha=alpha, beta=beta, steps=steps, dither=dither)
    return (score * pilot.reshape(1, -1)).mean(axis=1, dtype=np.float32)


def _wiener_batch(rgb: np.ndarray, *, sigma: float, regularization: float) -> np.ndarray:
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    channels_first = values.transpose(0, 3, 1, 2)
    height, width = channels_first.shape[-2:]
    fy = np.fft.fftfreq(height).reshape(height, 1)
    fx = np.fft.rfftfreq(width).reshape(1, width // 2 + 1)
    transfer = np.exp(-2.0 * np.pi**2 * sigma**2 * (fy**2 + fx**2))
    inverse = transfer / (transfer**2 + float(regularization))
    restored = np.fft.irfft2(
        np.fft.rfft2(channels_first, axes=(-2, -1)) * inverse.reshape(1, 1, height, -1),
        s=(height, width),
        axes=(-2, -1),
    )
    restored = np.clip(restored.transpose(0, 2, 3, 1), 0.0, 1.0)
    return np.rint(restored * 255.0).astype(np.uint8)


def _preprocess_batch(rgb: np.ndarray, candidate: dict[str, Any], blur_sigma: float) -> list[Image.Image]:
    kind = str(candidate["kind"])
    if kind == "unsharp":
        radius = float(candidate["radius"])
        percent = int(candidate["percent"])
        return [
            Image.fromarray(array).filter(
                ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=0)
            )
            for array in rgb
        ]
    if kind == "wiener":
        restored = _wiener_batch(rgb, sigma=blur_sigma, regularization=float(candidate["regularization"]))
        return [Image.fromarray(array) for array in restored]
    raise ValueError(f"unsupported frontend kind: {kind}")


def _score_candidate(
    runtime: SD15Runtime,
    rgb: np.ndarray,
    candidate: dict[str, Any],
    *,
    blur_sigma: float,
    batch_size: int,
    qim: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]]:
    scores: list[np.ndarray] = []
    elapsed = 0.0
    calls = 0
    for start in range(0, len(rgb), batch_size):
        batch = rgb[start : start + batch_size]
        images = _preprocess_batch(batch, candidate, blur_sigma)
        began = time.perf_counter()
        latent, _ = runtime.encode_features(images)
        elapsed += time.perf_counter() - began
        calls += 1
        scores.append(_qim_presence(latent.numpy(), **qim))
    return np.concatenate(scores), {
        "images_encoded": float(len(rgb)),
        "vae_batch_calls": float(calls),
        "vae_seconds": float(elapsed),
        "seconds_per_image": float(elapsed / max(len(rgb), 1)),
    }


def _cross_validated_auc(
    clean: np.ndarray,
    watermark: np.ndarray,
    folds: list[np.ndarray],
) -> tuple[float, float, list[float]]:
    values = [float(_auc(clean[index], watermark[index])) for index in folds]
    return float(np.mean(values)), float(np.std(values, ddof=1) if len(values) > 1 else 0.0), values


def _partial_auc(clean: np.ndarray, watermark: np.ndarray, max_fpr: float) -> dict[str, float]:
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    watermark = np.asarray(watermark, dtype=np.float64).reshape(-1)
    thresholds = np.unique(np.concatenate([clean, watermark]))[::-1]
    fpr = [0.0]
    tpr = [0.0]
    for threshold in thresholds:
        fpr.append(float(np.mean(clean >= threshold)))
        tpr.append(float(np.mean(watermark >= threshold)))
        if fpr[-1] > max_fpr:
            break
    fpr_array = np.asarray(fpr, dtype=np.float64)
    tpr_array = np.asarray(tpr, dtype=np.float64)
    if fpr_array[-1] < max_fpr:
        fpr_array = np.append(fpr_array, max_fpr)
        tpr_array = np.append(tpr_array, tpr_array[-1])
    elif fpr_array[-1] > max_fpr:
        before = len(fpr_array) - 2
        fraction = (max_fpr - fpr_array[before]) / (fpr_array[-1] - fpr_array[before])
        interpolated = tpr_array[before] + fraction * (tpr_array[-1] - tpr_array[before])
        fpr_array[-1] = max_fpr
        tpr_array[-1] = interpolated
    raw = float(np.trapezoid(tpr_array, fpr_array))
    return {"max_fpr": float(max_fpr), "raw_area": raw, "normalized_area": float(raw / max_fpr)}


def _empirical_quantile(reference_clean: np.ndarray, values: np.ndarray) -> np.ndarray:
    reference = np.sort(np.asarray(reference_clean, dtype=np.float64).reshape(-1))
    return np.searchsorted(reference, np.asarray(values, dtype=np.float64), side="right") / float(len(reference))


def _bootstrap_gain(
    baseline_clean: np.ndarray,
    baseline_watermark: np.ndarray,
    method_clean: np.ndarray,
    method_watermark: np.ndarray,
    *,
    baseline_threshold: float,
    method_threshold: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    auc_gain = np.empty(replicates, dtype=np.float64)
    tpr_gain = np.empty(replicates, dtype=np.float64)
    fpr_gain = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        clean_indices = rng.integers(0, len(baseline_clean), len(baseline_clean))
        watermark_indices = rng.integers(0, len(baseline_watermark), len(baseline_watermark))
        auc_gain[index] = _auc(method_clean[clean_indices], method_watermark[watermark_indices]) - _auc(
            baseline_clean[clean_indices], baseline_watermark[watermark_indices]
        )
        tpr_gain[index] = np.mean(method_watermark[watermark_indices] >= method_threshold) - np.mean(
            baseline_watermark[watermark_indices] >= baseline_threshold
        )
        fpr_gain[index] = np.mean(method_clean[clean_indices] >= method_threshold) - np.mean(
            baseline_clean[clean_indices] >= baseline_threshold
        )
    def interval(values: np.ndarray) -> dict[str, float]:
        low, high = np.quantile(values, [0.025, 0.975])
        return {"mean": float(np.mean(values)), "low_95": float(low), "high_95": float(high)}
    return {"auc_gain": interval(auc_gain), "tpr_at_1pct_gain": interval(tpr_gain), "fpr_at_1pct_gain": interval(fpr_gain)}


def _load_spatial_cache(path: Path, limit: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name][:limit] for name in ("clean_rgb", "watermark_rgb", "clean_latent", "watermark_latent")}


def run(config: dict[str, Any], *, overwrite: bool) -> Path:
    run_dir = Path(require(config, "experiment", "output_root")) / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory exists: {run_dir}")
        shutil.rmtree(run_dir)
    for name in ("cache", "metrics", "models"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    source_splits = {name: int(value) for name, value in require(config, "splits").items()}
    configured_limits = config.get("limits", source_splits)
    limits = {name: int(configured_limits.get(name, source_splits[name])) for name in source_splits}
    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    pool = make_low_frequency_dct_carriers(
        *latent_shape, int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    ).numpy().astype(np.float64, copy=False)
    with np.load(Path(require(config, "carrier", "quality_probe_npz")), allow_pickle=False) as quality:
        cost = quality["cost_proxy"].astype(np.float64, copy=False)
    candidates_index = np.flatnonzero(np.isfinite(cost) & (cost > 0))
    pilot_count = int(require(config, "qim", "pilot_count"))
    selected_indices = candidates_index[np.argsort(cost[candidates_index], kind="stable")[:pilot_count]]
    roundtrip = _load_cache(Path(require(config, "experiment", "reuse_clean_roundtrip_cache")), limits=limits)
    fit = _fit_scalar_roundtrip(roundtrip["calibration_terminal"], roundtrip["calibration_identity_observation"], pool)
    alpha = fit["alpha"][selected_indices]
    beta = fit["beta"][selected_indices]
    steps = float(require(config, "qim", "pilot_tau")) * fit["source_std"][selected_indices]
    dither = np.random.default_rng(int(require(config, "qim", "dither_seed"))).uniform(0, 1, pilot_count) * steps
    pilot = np.random.default_rng(int(require(config, "qim", "pilot_seed"))).choice(np.asarray([-1, 1], dtype=np.int8), pilot_count)
    qim = {"pool": pool, "selected_indices": selected_indices, "alpha": alpha, "beta": beta, "steps": steps, "dither": dither, "pilot": pilot}

    runtime = SD15Runtime.load(
        model_path=require(config, "model", "path"), device=require(config, "runtime", "device"),
        dtype=require(config, "runtime", "dtype"), resolution=int(require(config, "model", "resolution")),
        steps=int(require(config, "model", "num_inference_steps")), guidance_scale=float(require(config, "model", "guidance_scale")),
        feature_pool_size=int(require(config, "reader", "feature_pool_size")), use_fp16_variant=bool(require(config, "model", "use_fp16_variant")),
    )
    batch_size = int(require(config, "runtime", "batch_size"))
    blur_sigma = float(require(config, "frontend", "blur_sigma"))
    candidates = list(require(config, "frontend", "candidates"))
    cache_root = Path(require(config, "experiment", "spatial_cache_root"))
    telemetry: dict[str, Any] = {}

    print("stage=calibration_candidate_sweep", flush=True)
    calibration = _load_spatial_cache(cache_root / "blur2_spatial_calibration.npz", limits["calibration"])
    calibration_scores: dict[str, dict[str, np.ndarray]] = {
        "noop": {
            "clean": _qim_presence(calibration["clean_latent"], **qim),
            "watermark": _qim_presence(calibration["watermark_latent"], **qim),
        }
    }
    telemetry["noop"] = {"images_encoded": 0.0, "vae_batch_calls": 0.0, "vae_seconds": 0.0, "seconds_per_image": 0.0}
    for candidate in candidates:
        name = str(candidate["name"])
        print(f"stage=calibration_candidate name={name}", flush=True)
        clean_score, clean_cost = _score_candidate(runtime, calibration["clean_rgb"], candidate, blur_sigma=blur_sigma, batch_size=batch_size, qim=qim)
        watermark_score, watermark_cost = _score_candidate(runtime, calibration["watermark_rgb"], candidate, blur_sigma=blur_sigma, batch_size=batch_size, qim=qim)
        calibration_scores[name] = {"clean": clean_score, "watermark": watermark_score}
        telemetry[name] = {key: float(clean_cost[key] + watermark_cost[key]) for key in clean_cost if key != "seconds_per_image"}
        telemetry[name]["seconds_per_image"] = telemetry[name]["vae_seconds"] / telemetry[name]["images_encoded"]

    folds_count = int(require(config, "selection", "folds"))
    shuffled_indices = np.random.default_rng(seed + 11).permutation(limits["calibration"])
    folds = [np.asarray(value, dtype=np.int64) for value in np.array_split(shuffled_indices, folds_count)]
    cv = {}
    for name, values in calibration_scores.items():
        mean_auc, std_auc, fold_auc = _cross_validated_auc(values["clean"], values["watermark"], folds)
        cv[name] = {"mean_auc": mean_auc, "std_auc": std_auc, "fold_auc": fold_auc}
    corrected_names = [str(candidate["name"]) for candidate in candidates]
    selected = max(corrected_names, key=lambda name: cv[name]["mean_auc"])
    selected_spec = next(candidate for candidate in candidates if str(candidate["name"]) == selected)
    print(f"stage=selected_frontend name={selected}", flush=True)

    fusion_config = require(config, "fusion")
    train_two = np.stack([calibration_scores["noop"]["clean"], calibration_scores[selected]["clean"]], axis=1)
    train_two_watermark = np.stack([calibration_scores["noop"]["watermark"], calibration_scores[selected]["watermark"]], axis=1)
    fusion_reader = _fit_binary_logistic(
        np.concatenate([train_two, train_two_watermark], axis=0),
        np.concatenate([np.zeros(len(train_two)), np.ones(len(train_two_watermark))]).astype(np.float32),
        epochs=int(require(fusion_config, "epochs")), learning_rate=float(require(fusion_config, "learning_rate")),
        weight_decay=float(require(fusion_config, "weight_decay")), seed=seed + 12, device=str(require(fusion_config, "device")),
    )

    split_scores: dict[str, dict[str, dict[str, np.ndarray]]] = {"calibration": {"noop": calibration_scores["noop"], "selected": calibration_scores[selected]}}
    for split in ("validation", "test"):
        print(f"stage=encode_selected split={split}", flush=True)
        values = _load_spatial_cache(cache_root / f"blur2_spatial_{split}.npz", limits[split])
        noop = {"clean": _qim_presence(values["clean_latent"], **qim), "watermark": _qim_presence(values["watermark_latent"], **qim)}
        selected_values = {}
        split_cost = {}
        for kind in ("clean", "watermark"):
            selected_values[kind], split_cost[kind] = _score_candidate(runtime, values[f"{kind}_rgb"], selected_spec, blur_sigma=blur_sigma, batch_size=batch_size, qim=qim)
        telemetry[f"selected_{split}"] = {
            "images_encoded": float(sum(item["images_encoded"] for item in split_cost.values())),
            "vae_batch_calls": float(sum(item["vae_batch_calls"] for item in split_cost.values())),
            "vae_seconds": float(sum(item["vae_seconds"] for item in split_cost.values())),
        }
        telemetry[f"selected_{split}"]["seconds_per_image"] = telemetry[f"selected_{split}"]["vae_seconds"] / telemetry[f"selected_{split}"]["images_encoded"]
        split_scores[split] = {"noop": noop, "selected": selected_values}
        del values

    methods: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    methods["analytic_blur2"] = {split: split_scores[split]["noop"] for split in split_scores}
    methods[f"selected_{selected}"] = {split: split_scores[split]["selected"] for split in split_scores}
    methods["linear_fusion"] = {}
    methods["quantile_max"] = {}
    for split in split_scores:
        methods["linear_fusion"][split] = {}
        methods["quantile_max"][split] = {}
        for kind in ("clean", "watermark"):
            pair = np.stack([split_scores[split]["noop"][kind], split_scores[split]["selected"][kind]], axis=1)
            methods["linear_fusion"][split][kind] = _logistic_score(pair, fusion_reader)
            normalized_noop = _empirical_quantile(calibration_scores["noop"]["clean"], pair[:, 0])
            normalized_selected = _empirical_quantile(calibration_scores[selected]["clean"], pair[:, 1])
            methods["quantile_max"][split][kind] = np.maximum(normalized_noop, normalized_selected)

    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    thresholds_by_method = {}
    for name, split_values in methods.items():
        thresholds = _calibrate_thresholds(split_values["validation"]["clean"], target_fprs)
        thresholds_by_method[name] = thresholds
        result = _evaluate_detection(split_values["test"]["clean"], split_values["test"]["watermark"], thresholds)
        result["partial_auc"] = [_partial_auc(split_values["test"]["clean"], split_values["test"]["watermark"], value) for value in (0.01, 0.05)]
        results[name] = result
        row: dict[str, Any] = {"method": name, "auc": result["auc"], "pauc_0p01": result["partial_auc"][0]["normalized_area"], "pauc_0p05": result["partial_auc"][1]["normalized_area"]}
        for point in result["operating_points"]:
            tag = f"{point['target_fpr']:.2f}".replace(".", "p")
            row[f"tpr_{tag}"] = point["test_tpr"]
            row[f"fpr_{tag}"] = point["test_fpr"]
        rows.append(row)

    baseline_threshold = next(point["threshold"] for point in thresholds_by_method["analytic_blur2"] if abs(point["target_fpr"] - 0.01) < 1e-9)
    bootstrap = {}
    for offset, name in enumerate(methods):
        if name == "analytic_blur2":
            continue
        method_threshold = next(point["threshold"] for point in thresholds_by_method[name] if abs(point["target_fpr"] - 0.01) < 1e-9)
        bootstrap[name] = _bootstrap_gain(
            methods["analytic_blur2"]["test"]["clean"], methods["analytic_blur2"]["test"]["watermark"],
            methods[name]["test"]["clean"], methods[name]["test"]["watermark"],
            baseline_threshold=baseline_threshold, method_threshold=method_threshold,
            replicates=int(require(config, "bootstrap", "replicates")), seed=seed + 100 + offset,
        )

    with (run_dir / "metrics" / "reader_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (run_dir / "metrics" / "candidate_cv.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "mean_auc", "std_auc", "kind", "radius", "percent", "regularization"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        specs = {"noop": {"kind": "noop"}, **{str(item["name"]): item for item in candidates}}
        for name, item in cv.items():
            writer.writerow({"candidate": name, "mean_auc": item["mean_auc"], "std_auc": item["std_auc"], **{key: specs[name].get(key) for key in fields[3:]}})
    np.savez_compressed(run_dir / "cache" / "scores.npz", **{
        f"{split}__{method}__{kind}": values[kind]
        for method, split_values in methods.items() for split, values in split_values.items() for kind in ("clean", "watermark")
    })
    summary = {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "blur2 cached-RGB correction frontend sweep; frozen pure16 analytic QIM backend",
        "experiment": require(config, "experiment"), "limits": limits,
        "selection_protocol": f"{folds_count}-fold calibration-only CV by mean fold AUC; validation used only for thresholds",
        "candidate_cv": cv, "selected_frontend": selected, "selected_spec": selected_spec,
        "fusion_reader": {key: value for key, value in fusion_reader.items() if key not in {"mean", "scale", "weight"}},
        "results": results, "paired_bootstrap_gain_vs_baseline": bootstrap,
        "runtime_telemetry": telemetry,
        "deployment_vae_encodes_per_image": {"analytic_blur2": 1, f"selected_{selected}": 1, "linear_fusion": 2, "quantile_max": 2},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "cuda": True},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "EVALUATION_COMPLETE").write_text("completed\n", encoding="utf-8")
    print(f"completed: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(load_yaml(args.config), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
