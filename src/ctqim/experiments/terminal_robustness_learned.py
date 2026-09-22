"""Low-capacity learned readers for pure-pilot terminal C-TQIM.

The writer is frozen: 16 quality-ranked terminal DCT pilots at a fixed QIM
strength are decoded through one VAE encode.  This experiment asks two narrow
questions before introducing an MLP or CNN:

1. Does attack processing move watermark evidence outside the 16 written DCT
   coordinates?
2. Can a unified, key-conditioned supervised linear reader improve the
   analytic equal-weight pilot aggregation without receiving an attack label?

All classifier fitting is restricted to the calibration split.  A *single*
threshold per reader is selected from all non-crop attacked clean validation
samples: for each target FPR it takes the maximum per-attack clean quantile.
Test images are not used for feature scaling, fitting, or threshold selection.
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
import torch.nn.functional as functional

from ctqim.attacks import ImageAttack, parse_attacks
from ctqim.injection.gaussian_transport import (
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
)
from ctqim.injection.qim import qim_soft_scores
from ctqim.metrics import summarize_values
from ctqim.models.sd15 import SD15Runtime

from .config import load_yaml, require
from .terminal_presence import _auc, _conservative_threshold
from .terminal_qim import _fit_scalar_roundtrip, _records
from .terminal_robustness import (
    _attack_and_encode,
    _attack_seeds,
    _decode_images,
    _evaluate_detection,
    _op_value,
    _write_watermarked_test,
)


def _project(latents: np.ndarray, carriers: np.ndarray) -> np.ndarray:
    values = np.asarray(latents, dtype=np.float64)
    matrix = np.asarray(carriers, dtype=np.float64)
    return values.reshape(values.shape[0], -1) @ matrix


def _load_cache(path: Path, *, limits: dict[str, int]) -> dict[str, np.ndarray]:
    required = {
        "calibration_terminal",
        "calibration_identity_observation",
        "validation_terminal",
        "validation_identity_observation",
        "test_terminal",
        "test_identity_observation",
    }
    with np.load(path, allow_pickle=False) as cache:
        missing = required.difference(cache.files)
        if missing:
            raise KeyError(f"clean round-trip cache is missing {sorted(missing)}")
        return {
            key: cache[key][: limits[key.split("_", 1)[0]]].astype(np.float32, copy=False)
            for key in required
        }


def _qim_scores(
    projection: np.ndarray,
    *,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
) -> np.ndarray:
    from .deployment_ranking import identity_coordinates
    estimate = identity_coordinates(projection, alpha.reshape(1, -1), beta.reshape(1, -1))
    return qim_soft_scores(
        torch.from_numpy(estimate.astype(np.float32, copy=False)),
        steps=torch.from_numpy(steps.astype(np.float32, copy=False)),
        dither=torch.from_numpy(dither.astype(np.float32, copy=False)),
    ).numpy().astype(np.float32, copy=False)


def _radial_power_features(latents: np.ndarray, *, bands: int) -> np.ndarray:
    """Per-channel rFFT power in fixed radial bands; an attack descriptor."""
    values = np.asarray(latents, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError("latents must be [N,C,H,W]")
    _, channels, height, width = values.shape
    if bands <= 0:
        raise ValueError("bands must be positive")
    spectrum = np.fft.rfft2(values, axes=(-2, -1))
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32, copy=False)
    vertical = np.fft.fftfreq(height).reshape(height, 1)
    horizontal = np.fft.rfftfreq(width).reshape(1, width // 2 + 1)
    radius = np.sqrt(vertical**2 + horizontal**2)
    edges = np.linspace(0.0, float(radius.max()) + 1e-8, bands + 1)
    entries = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (radius >= lower) & (radius < upper)
        if not bool(np.any(mask)):
            entries.append(np.zeros((values.shape[0], channels), dtype=np.float32))
        else:
            entries.append(power[:, :, mask].mean(axis=-1, dtype=np.float32))
    return np.concatenate(entries, axis=1)


def _pooled_carrier_projection(
    latents: np.ndarray,
    carriers: np.ndarray,
    *,
    scale: int,
) -> np.ndarray:
    """Project average-pooled latents onto equally pooled carrier templates."""
    values = np.asarray(latents, dtype=np.float32)
    matrix = np.asarray(carriers, dtype=np.float32)
    count, channels, height, width = values.shape
    if height % scale or width % scale:
        raise ValueError("pool scale must divide latent spatial dimensions")
    carrier_count = matrix.shape[1]
    pooled = values.reshape(count, channels, height // scale, scale, width // scale, scale).mean(axis=(3, 5))
    template = matrix.T.reshape(carrier_count, channels, height, width)
    pooled_template = template.reshape(
        carrier_count, channels, height // scale, scale, width // scale, scale
    ).mean(axis=(3, 5))
    flat_template = pooled_template.reshape(carrier_count, -1)
    norms = np.linalg.norm(flat_template, axis=1)
    if np.any(norms <= 1e-12):
        raise RuntimeError("pooled carrier is degenerate")
    return pooled.reshape(count, -1) @ (flat_template / norms.reshape(-1, 1)).T


def _latent_descriptor(
    latents: np.ndarray,
    *,
    selected_carriers: np.ndarray,
    pilot: np.ndarray,
    radial_bands: int,
    pool_scales: Sequence[int],
) -> np.ndarray:
    """Key-free attack descriptors plus keyed multi-scale correlations."""
    values = np.asarray(latents, dtype=np.float32)
    channel_energy = np.mean(values**2, axis=(2, 3), dtype=np.float32)
    grad_y = np.mean(np.diff(values, axis=2) ** 2, axis=(2, 3), dtype=np.float32)
    grad_x = np.mean(np.diff(values, axis=3) ** 2, axis=(2, 3), dtype=np.float32)
    radial = _radial_power_features(values, bands=radial_bands)
    multi_scale = [
        _pooled_carrier_projection(values, selected_carriers, scale=int(scale))
        * pilot.reshape(1, -1)
        for scale in pool_scales
    ]
    return np.concatenate([channel_energy, grad_y, grad_x, radial, *multi_scale], axis=1).astype(
        np.float32, copy=False
    )


def _feature_dict(
    latents: np.ndarray,
    projection: np.ndarray,
    *,
    selected_indices: np.ndarray,
    selected_carriers: np.ndarray,
    pilot: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    radial_bands: int,
    pool_scales: Sequence[int],
) -> dict[str, np.ndarray]:
    selected_projection = projection[:, selected_indices]
    aligned_qim = _qim_scores(
        selected_projection,
        alpha=alpha,
        beta=beta,
        steps=steps,
        dither=dither,
    ) * pilot.reshape(1, -1)
    descriptor = _latent_descriptor(
        latents,
        selected_carriers=selected_carriers,
        pilot=pilot,
        radial_bands=radial_bands,
        pool_scales=pool_scales,
    )
    return {
        "analytic": aligned_qim.mean(axis=1, dtype=np.float32),
        "pilot16": aligned_qim.astype(np.float32, copy=False),
        "full256": np.concatenate([aligned_qim, projection.astype(np.float32, copy=False), descriptor], axis=1),
        "projection": projection.astype(np.float32, copy=False),
        "descriptor": descriptor,
    }


def _fit_binary_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Fit a standardized low-capacity logistic reader with full-batch AdamW."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32).reshape(-1, 1)
    if x.ndim != 2 or x.shape[0] != y.shape[0] or not np.all((y == 0) | (y == 1)):
        raise ValueError("features must be [N,D] and labels must be binary [N]")
    if epochs <= 0 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("invalid logistic optimization settings")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    normalized = (x - mean.reshape(1, -1)) / scale.reshape(1, -1)
    torch.manual_seed(seed)
    model = torch.nn.Linear(normalized.shape[1], 1, bias=True, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    values = torch.from_numpy(normalized).to(device=device)
    targets = torch.from_numpy(y).to(device=device)
    loss_value = float("nan")
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(values)
        loss = functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
    return {
        "mean": mean,
        "scale": scale,
        "weight": model.weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
        "bias": float(model.bias.detach().cpu()),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "training_loss": loss_value,
    }


def _logistic_score(features: np.ndarray, reader: dict[str, Any]) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    normalized = (values - reader["mean"].reshape(1, -1)) / reader["scale"].reshape(1, -1)
    return normalized @ reader["weight"] + float(reader["bias"])


def _global_thresholds(
    clean_by_attack: dict[str, np.ndarray], target_fprs: Sequence[float]
) -> list[dict[str, Any]]:
    """One threshold robust to every configured attack on validation clean data."""
    if not clean_by_attack:
        raise ValueError("clean scores are required")
    # ``_conservative_threshold`` uses a strict nextafter operation.  Retain
    # float64 here as well: comparing a float32 score array to that threshold
    # can otherwise round the threshold back onto the excluded sample.
    clean_by_attack = {
        name: np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in clean_by_attack.items()
    }
    result = []
    for target in target_fprs:
        per_attack = {
            name: float(_conservative_threshold(values, float(target)))
            for name, values in clean_by_attack.items()
        }
        threshold = max(per_attack.values())
        validation_fprs = {
            name: float(np.mean(np.asarray(values) >= threshold))
            for name, values in clean_by_attack.items()
        }
        result.append(
            {
                "target_fpr": float(target),
                "threshold": float(threshold),
                "validation_worst_fpr": float(max(validation_fprs.values())),
                "validation_mean_fpr": float(np.mean(list(validation_fprs.values()))),
                "validation_fpr_by_attack": validation_fprs,
                "validation_quantile_by_attack": per_attack,
            }
        )
    return result


def _diagnostic_row(
    clean_projection: np.ndarray,
    watermark_projection: np.ndarray,
    *,
    selected_indices: np.ndarray,
) -> dict[str, float]:
    delta = np.asarray(watermark_projection - clean_projection, dtype=np.float64)
    total_power = float(np.mean(delta**2))
    selected_power = float(np.mean(delta[:, selected_indices] ** 2))
    mask = np.ones(delta.shape[1], dtype=bool)
    mask[selected_indices] = False
    leaked_power = float(np.mean(delta[:, mask] ** 2))
    return {
        "watermark_delta_power_all": total_power,
        "watermark_delta_power_selected": selected_power,
        "watermark_delta_power_unselected": leaked_power,
        "selected_power_fraction": float(
            np.sum(delta[:, selected_indices] ** 2) / max(np.sum(delta**2), 1e-12)
        ),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = [
        "method",
        "attack",
        "auc",
        "tpr_0p05",
        "fpr_0p05",
        "tpr_0p01",
        "fpr_0p01",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key) for key in fields} for row in rows])


def run(config: dict[str, Any], *, output_override: str | None, overwrite: bool) -> Path:
    output_root = Path(output_override or require(config, "experiment", "output_root"))
    run_dir = output_root / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; use --overwrite")
        shutil.rmtree(run_dir)
    for directory in ("cache", "metrics", "models"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    source_splits = {name: int(value) for name, value in require(config, "splits").items()}
    configured_limits = config.get("limits", source_splits)
    limits = {name: int(configured_limits.get(name, source_splits[name])) for name in source_splits}
    for name in source_splits:
        if limits[name] <= 0 or limits[name] > source_splits[name]:
            raise ValueError(f"limits.{name} must be in [1, splits.{name}]")

    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    channels, height, width = latent_shape
    pool = make_low_frequency_dct_carriers(
        channels,
        height,
        width,
        int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    ).numpy().astype(np.float64, copy=False)
    labels = low_frequency_dct_labels(
        channels,
        int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    )
    pilot_count = int(require(config, "qim", "pilot_count"))
    pilot_tau = float(require(config, "qim", "pilot_tau"))
    if pilot_count <= 0 or pilot_count > pool.shape[1]:
        raise ValueError("qim.pilot_count is outside the carrier pool")

    quality_path = Path(require(config, "carrier", "quality_probe_npz"))
    with np.load(quality_path, allow_pickle=False) as quality:
        quality_cost = quality["cost_proxy"].astype(np.float64, copy=False)
    candidates = np.flatnonzero(np.isfinite(quality_cost) & (quality_cost > 0))
    selected_indices = candidates[np.argsort(quality_cost[candidates], kind="stable")[:pilot_count]]
    selected_carriers = pool[:, selected_indices]

    cache = _load_cache(Path(require(config, "experiment", "reuse_clean_roundtrip_cache")), limits=limits)
    source_projection = {
        split: _project(cache[f"{split}_terminal"], pool) for split in ("calibration", "validation", "test")
    }
    identity_fit = _fit_scalar_roundtrip(
        cache["calibration_terminal"], cache["calibration_identity_observation"], pool
    )
    alpha = identity_fit["alpha"][selected_indices]
    beta = identity_fit["beta"][selected_indices]
    if np.any(np.abs(alpha) <= 1e-8):
        raise RuntimeError("identity scalar reader is degenerate")
    steps = pilot_tau * identity_fit["source_std"][selected_indices]
    dither_rng = np.random.default_rng(int(require(config, "qim", "dither_seed")))
    dither = dither_rng.uniform(0.0, 1.0, size=pilot_count) * steps
    pilot_rng = np.random.default_rng(int(require(config, "qim", "pilot_seed")))
    pilot = pilot_rng.choice(np.asarray([-1, 1], dtype=np.int8), size=pilot_count)

    attacks = parse_attacks(require(config, "attacks", "specs"))
    if not attacks or attacks[0].kind != "identity" or any(attack.kind == "center_crop" for attack in attacks):
        raise ValueError("attacks must start with identity and must exclude crop")
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    radial_bands = int(require(config, "features", "radial_bands"))
    pool_scales = [int(value) for value in require(config, "features", "pool_scales")]
    if not pool_scales or any(value <= 0 or height % value or width % value for value in pool_scales):
        raise ValueError("features.pool_scales must be non-empty divisors of latent height and width")
    batch_size = int(require(config, "runtime", "batch_size"))
    attack_seed = int(require(config, "attacks", "seed"))
    prompt_seed = int(require(config, "experiment", "prompt_seed"))
    split_seed = seed + 101
    offsets = {
        "calibration": 0,
        "validation": source_splits["calibration"],
        "test": source_splits["calibration"] + source_splits["validation"],
    }
    records = {
        split: _records(split, limits[split], seed=split_seed, prompt_seed=prompt_seed, offset=offsets[split])
        for split in ("calibration", "validation", "test")
    }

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

    features: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    diagnostics: dict[str, dict[str, dict[str, float]]] = {}
    embedding_psnr: dict[str, dict[str, float]] = {}
    print("stage=extract_features", flush=True)
    for split in ("calibration", "validation", "test"):
        print(f"stage=decode_and_write split={split}", flush=True)
        clean_images = _decode_images(runtime, cache[f"{split}_terminal"], batch_size=batch_size)
        symbols = np.broadcast_to(pilot.reshape(1, -1), (limits[split], pilot_count)).copy()
        watermarked = _write_watermarked_test(
            runtime,
            cache[f"{split}_terminal"],
            clean_images,
            carriers=selected_carriers,
            symbols=symbols,
            steps=steps,
            dither=dither,
            batch_size=batch_size,
        )
        embedding_psnr[split] = summarize_values(watermarked["embedding_pair_psnr"])
        features[split] = {}
        diagnostics[split] = {}
        for attack_index, attack in enumerate(attacks):
            print(f"stage=encode split={split} attack={attack.name}", flush=True)
            seeds = _attack_seeds(records[split], attack_index=attack_index, seed=attack_seed)
            if attack.kind == "identity":
                clean_observed = cache[f"{split}_identity_observation"]
                watermark_observed = watermarked["identity_observation"]
            else:
                clean_observed, _ = _attack_and_encode(
                    runtime, clean_images, attack, seeds=seeds, batch_size=batch_size, retain_images=False
                )
                watermark_observed, _ = _attack_and_encode(
                    runtime, watermarked["images"], attack, seeds=seeds, batch_size=batch_size, retain_images=False
                )
            clean_projection = _project(clean_observed, pool)
            watermark_projection = _project(watermark_observed, pool)
            clean_features = _feature_dict(
                clean_observed,
                clean_projection,
                selected_indices=selected_indices,
                selected_carriers=selected_carriers,
                pilot=pilot,
                alpha=alpha,
                beta=beta,
                steps=steps,
                dither=dither,
                radial_bands=radial_bands,
                pool_scales=pool_scales,
            )
            watermark_features = _feature_dict(
                watermark_observed,
                watermark_projection,
                selected_indices=selected_indices,
                selected_carriers=selected_carriers,
                pilot=pilot,
                alpha=alpha,
                beta=beta,
                steps=steps,
                dither=dither,
                radial_bands=radial_bands,
                pool_scales=pool_scales,
            )
            features[split][attack.name] = {"clean": clean_features, "watermark": watermark_features}
            diagnostics[split][attack.name] = _diagnostic_row(
                clean_projection, watermark_projection, selected_indices=selected_indices
            )
        del watermarked, clean_images

    cache_arrays: dict[str, np.ndarray] = {}
    for split, attack_values in features.items():
        for attack_name, classes in attack_values.items():
            for class_name, values in classes.items():
                for feature_name, array in values.items():
                    if feature_name in {"projection", "descriptor"}:
                        continue
                    cache_arrays[f"{split}__{attack_name}__{class_name}__{feature_name}"] = array
    np.savez_compressed(run_dir / "cache" / "learned_reader_features.npz", **cache_arrays)

    print("stage=fit_linear_readers", flush=True)
    train_attacks = [attack.name for attack in attacks]
    train_labels = np.concatenate(
        [
            np.zeros(limits["calibration"], dtype=np.float32),
            np.ones(limits["calibration"], dtype=np.float32),
        ]
        * len(train_attacks)
    )
    logistic_config = require(config, "learned_reader", "logistic")
    device = str(require(config, "runtime", "device"))
    learned: dict[str, dict[str, Any]] = {}
    for name, feature_name in (("supervised_pilot16", "pilot16"), ("supervised_full256", "full256")):
        train_values = []
        for attack_name in train_attacks:
            values = features["calibration"][attack_name]
            train_values.extend([values["clean"][feature_name], values["watermark"][feature_name]])
        learned[name] = _fit_binary_logistic(
            np.concatenate(train_values, axis=0),
            train_labels,
            epochs=int(logistic_config["epochs"]),
            learning_rate=float(logistic_config["learning_rate"]),
            weight_decay=float(logistic_config["weight_decay"]),
            seed=seed + (1 if name.endswith("16") else 2),
            device=device,
        )

    methods = {
        "analytic_equal": lambda item: item["analytic"],
        "supervised_pilot16": lambda item: _logistic_score(item["pilot16"], learned["supervised_pilot16"]),
        "supervised_full256": lambda item: _logistic_score(item["full256"], learned["supervised_full256"]),
    }
    validation_thresholds = {
        name: _global_thresholds(
            {attack.name: method(features["validation"][attack.name]["clean"]) for attack in attacks},
            target_fprs,
        )
        for name, method in methods.items()
    }

    results: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    print("stage=evaluate_test", flush=True)
    for method_name, method in methods.items():
        results[method_name] = {}
        for attack in attacks:
            values = features["test"][attack.name]
            detection = _evaluate_detection(
                method(values["clean"]), method(values["watermark"]), validation_thresholds[method_name]
            )
            results[method_name][attack.name] = detection
            csv_rows.append(
                {
                    "method": method_name,
                    "attack": attack.name,
                    "auc": detection["auc"],
                    "tpr_0p05": _op_value(detection, 0.05, "test_tpr"),
                    "fpr_0p05": _op_value(detection, 0.05, "test_fpr"),
                    "tpr_0p01": _op_value(detection, 0.01, "test_tpr"),
                    "fpr_0p01": _op_value(detection, 0.01, "test_fpr"),
                }
            )
    _write_csv(run_dir / "metrics" / "learned_reader_summary.csv", csv_rows)
    with (run_dir / "metrics" / "latent_transfer_diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
    with (run_dir / "models" / "learned_reader.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                name: {
                    **{key: value for key, value in reader.items() if key not in {"mean", "scale", "weight"}},
                    "feature_dimension": int(reader["weight"].size),
                    "mean": reader["mean"].tolist(),
                    "scale": reader["scale"].tolist(),
                    "weight": reader["weight"].tolist(),
                }
                for name, reader in learned.items()
            },
            handle,
            indent=2,
        )
    np.savez_compressed(
        run_dir / "models" / "learned_reader_weights.npz",
        **{
            f"{name}_{field}": np.asarray(reader[field])
            for name, reader in learned.items()
            for field in ("mean", "scale", "weight")
        },
    )

    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "non-crop pure-16-pilot learned-reader diagnostic",
        "experiment": require(config, "experiment"),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": source_splits,
        "limits": limits,
        "carrier": require(config, "carrier"),
        "qim": require(config, "qim"),
        "attacks": require(config, "attacks"),
        "features": require(config, "features"),
        "learned_reader": require(config, "learned_reader"),
        "detector": require(config, "detector"),
        "selected_carriers": [
            {"pool_index": int(index), **labels[int(index)]} for index in selected_indices
        ],
        "pilot": pilot.astype(int).tolist(),
        "identity_scalar_reader": {"alpha": alpha.tolist(), "beta": beta.tolist()},
        "embedding_psnr": embedding_psnr,
        "diagnostics": diagnostics,
        "threshold_protocol": "one per-reader threshold: maximum of per-attack clean-validation conservative quantiles",
        "validation_thresholds": validation_thresholds,
        "results": results,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "config.resolved.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = run(load_yaml(args.config), output_override=args.output_root, overwrite=args.overwrite)
    print(f"completed: {result}")


if __name__ == "__main__":
    main()
