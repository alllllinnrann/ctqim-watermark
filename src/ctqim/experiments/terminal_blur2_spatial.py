"""Blur-sigma=2 spatial oracle/readers for the frozen pure-16 C-TQIM writer.

Paired clean/watermark differences are used only to learn attack-effective
templates and diagnostics. Every reported detector scores one attacked image.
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
import torch.nn.functional as functional
from PIL import Image, ImageFilter

from ctqim.attacks import ImageAttack
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers
from ctqim.injection.qim import qim_transport
from ctqim.metrics import summarize_values
from ctqim.models.sd15 import SD15Runtime

from .config import load_yaml, require
from .terminal_presence import _auc
from .terminal_qim import _fit_scalar_roundtrip, _records
from .terminal_robustness import (
    _attack_and_encode,
    _attack_seeds,
    _calibrate_thresholds,
    _decode_images,
    _evaluate_detection,
    _paired_psnr,
)
from .terminal_robustness_learned import (
    _fit_binary_logistic,
    _load_cache,
    _logistic_score,
    _project,
    _qim_scores,
)


def _encode_images(runtime: SD15Runtime, images: Sequence[Image.Image], batch_size: int) -> np.ndarray:
    values: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        latent, _ = runtime.encode_features(images[start : start + batch_size])
        values.append(latent.numpy())
    return np.concatenate(values, axis=0).astype(np.float32, copy=False)


def _unsharp(images: Sequence[Image.Image], *, radius: float, percent: int) -> list[Image.Image]:
    if percent == 0:
        return [image.copy() for image in images]
    return [
        image.filter(ImageFilter.UnsharpMask(radius=float(radius), percent=int(percent), threshold=0))
        for image in images
    ]


def _pil_uint8(images: Sequence[Image.Image]) -> np.ndarray:
    return np.stack([np.asarray(image.convert("RGB"), dtype=np.uint8) for image in images], axis=0)


def _write_images(
    runtime: SD15Runtime,
    terminal: np.ndarray,
    clean_images: Sequence[Image.Image],
    *,
    carriers: np.ndarray,
    pilot: np.ndarray,
    steps: np.ndarray,
    dither: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    terminal_tensor = torch.from_numpy(terminal.astype(np.float32, copy=False))
    written = qim_transport(
        terminal_tensor,
        torch.from_numpy(carriers.astype(np.float32, copy=False)),
        np.broadcast_to(pilot.reshape(1, -1), (len(terminal), len(pilot))).copy(),
        steps=torch.from_numpy(steps.astype(np.float32, copy=False)),
        dither=torch.from_numpy(dither.astype(np.float32, copy=False)),
    )
    delta = _project((written - terminal_tensor).numpy(), carriers)
    images: list[Image.Image] = []
    for batch in torch.split(written, batch_size, dim=0):
        decoded, _ = runtime.decode_terminal_latents(batch)
        images.extend(decoded)
    return {
        "images": images,
        "source_delta": delta.astype(np.float32, copy=False),
        "embedding_psnr": _paired_psnr(clean_images, images),
    }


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


def _fit_effective_templates(
    difference: np.ndarray,
    source_delta: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    delta = np.asarray(source_delta, dtype=np.float64)
    target = np.asarray(difference, dtype=np.float64).reshape(len(difference), -1)
    gram = delta.T @ delta + ridge * np.eye(delta.shape[1], dtype=np.float64)
    return np.linalg.solve(gram, delta.T @ target).astype(np.float32)


def _explained_fraction(difference: np.ndarray, delta: np.ndarray, templates: np.ndarray) -> float:
    target = np.asarray(difference, dtype=np.float64).reshape(len(difference), -1)
    prediction = np.asarray(delta, dtype=np.float64) @ np.asarray(templates, dtype=np.float64)
    denominator = float(np.sum(target**2))
    return float(1.0 - np.sum((target - prediction) ** 2) / denominator) if denominator > 0 else float("nan")


def _template_response(latent: np.ndarray, clean_mean: np.ndarray, templates: np.ndarray) -> np.ndarray:
    centered = np.asarray(latent, dtype=np.float32) - clean_mean.reshape(1, *clean_mean.shape)
    flat_template = templates.reshape(templates.shape[0], -1)
    norm = np.maximum(np.linalg.norm(flat_template, axis=1), 1e-8)
    return centered.reshape(len(centered), -1) @ (flat_template / norm.reshape(-1, 1)).T


def _local_maps(latent: np.ndarray, clean_mean: np.ndarray, templates: np.ndarray) -> np.ndarray:
    centered = np.asarray(latent, dtype=np.float32) - clean_mean.reshape(1, *clean_mean.shape)
    return np.einsum("nchw,jchw->njhw", centered, templates, optimize=True).astype(np.float32, copy=False)


class _SpatialReader(torch.nn.Module):
    def __init__(self, channels: int, outputs: int, temperature: float) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(channels, 24, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            torch.nn.SiLU(),
            torch.nn.Conv2d(24, outputs, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        spatial = self.body(values).flatten(2)
        temperature = self.temperature
        return temperature * torch.logsumexp(spatial / temperature, dim=2) - temperature * math.log(spatial.shape[2])


def _cnn_inputs(
    latent: np.ndarray,
    *,
    clean_mean: np.ndarray,
    latent_scale: np.ndarray,
    templates: np.ndarray,
    map_scale: np.ndarray,
) -> np.ndarray:
    centered = np.asarray(latent, dtype=np.float32) - clean_mean.reshape(1, *clean_mean.shape)
    normalized_latent = centered / latent_scale.reshape(1, -1, 1, 1)
    maps = _local_maps(latent, clean_mean, templates) / map_scale.reshape(1, -1, 1, 1)
    return np.concatenate([normalized_latent, maps], axis=1).astype(np.float32, copy=False)


def _wrong_templates(templates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(templates))
    wrong = templates[order].copy()
    for index in range(len(wrong)):
        shift_y = int(rng.integers(5, wrong.shape[-2] - 4))
        shift_x = int(rng.integers(5, wrong.shape[-1] - 4))
        wrong[index] = np.roll(wrong[index], (shift_y, shift_x), axis=(-2, -1))
        wrong[index] *= float(rng.choice([-1.0, 1.0]))
    return wrong


def _fit_spatial_reader(
    clean_input: np.ndarray,
    watermark_input: np.ndarray,
    wrong_key_input: np.ndarray,
    *,
    pilot: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    pilot_weight: float,
    temperature: float,
    seed: int,
    device: str,
) -> tuple[_SpatialReader, dict[str, float]]:
    torch.manual_seed(seed)
    values = np.concatenate([clean_input, watermark_input, wrong_key_input], axis=0)
    count = len(clean_input)
    labels = np.concatenate([
        np.zeros(count, dtype=np.float32),
        np.ones(count, dtype=np.float32),
        np.zeros(count, dtype=np.float32),
    ])
    correct_watermark = np.concatenate([
        np.zeros(count, dtype=bool), np.ones(count, dtype=bool), np.zeros(count, dtype=bool)
    ])
    pilot_target = torch.from_numpy((pilot > 0).astype(np.float32)).to(device)
    model = _SpatialReader(values.shape[1], len(pilot) + 1, temperature).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    last_loss = float("nan")
    for _ in range(epochs):
        for indices in np.array_split(rng.permutation(len(values)), math.ceil(len(values) / batch_size)):
            x = torch.from_numpy(values[indices]).to(device)
            y = torch.from_numpy(labels[indices]).to(device)
            output = model(x)
            loss = functional.binary_cross_entropy_with_logits(output[:, -1], y)
            pilot_mask = torch.from_numpy(correct_watermark[indices]).to(device)
            if bool(pilot_mask.any()) and pilot_weight > 0:
                target = pilot_target.reshape(1, -1).expand(int(pilot_mask.sum()), -1)
                loss = loss + pilot_weight * functional.binary_cross_entropy_with_logits(output[pilot_mask, :-1], target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().cpu())
    return model.cpu(), {"training_loss": last_loss, "parameter_count": float(sum(p.numel() for p in model.parameters()))}


def _spatial_score(model: _SpatialReader, values: np.ndarray, batch_size: int) -> np.ndarray:
    output: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            logits = model(torch.from_numpy(values[start : start + batch_size]))
            output.append(logits[:, -1].numpy())
    return np.concatenate(output).astype(np.float32, copy=False)


def _fit_reader(features_clean: np.ndarray, features_watermark: np.ndarray, config: dict[str, Any], seed: int) -> dict[str, Any]:
    features = np.concatenate([features_clean, features_watermark], axis=0)
    labels = np.concatenate([np.zeros(len(features_clean)), np.ones(len(features_watermark))]).astype(np.float32)
    return _fit_binary_logistic(
        features,
        labels,
        epochs=int(require(config, "epochs")),
        learning_rate=float(require(config, "learning_rate")),
        weight_decay=float(require(config, "weight_decay")),
        seed=seed,
        device=str(require(config, "device")),
    )


def run(config: dict[str, Any], *, overwrite: bool) -> Path:
    run_dir = Path(require(config, "experiment", "output_root")) / str(require(config, "experiment", "name"))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory exists: {run_dir}")
        shutil.rmtree(run_dir)
    for name in ("cache", "metrics", "models"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    source_splits = {name: int(value) for name, value in require(config, "splits").items()}
    configured_limits = config.get("limits", source_splits)
    limits = {name: int(configured_limits.get(name, source_splits[name])) for name in source_splits}
    latent_shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    channels, height, width = latent_shape
    pool = make_low_frequency_dct_carriers(
        channels, height, width, int(require(config, "carrier", "max_frequency")),
        include_dc=bool(require(config, "carrier", "include_dc")),
    ).numpy().astype(np.float64, copy=False)
    with np.load(Path(require(config, "carrier", "quality_probe_npz")), allow_pickle=False) as quality:
        cost = quality["cost_proxy"].astype(np.float64, copy=False)
    candidates = np.flatnonzero(np.isfinite(cost) & (cost > 0))
    pilot_count = int(require(config, "qim", "pilot_count"))
    selected_indices = candidates[np.argsort(cost[candidates], kind="stable")[:pilot_count]]
    selected_carriers = pool[:, selected_indices]
    cache = _load_cache(Path(require(config, "experiment", "reuse_clean_roundtrip_cache")), limits=limits)
    identity_fit = _fit_scalar_roundtrip(cache["calibration_terminal"], cache["calibration_identity_observation"], pool)
    alpha = identity_fit["alpha"][selected_indices]
    beta = identity_fit["beta"][selected_indices]
    steps = float(require(config, "qim", "pilot_tau")) * identity_fit["source_std"][selected_indices]
    dither = np.random.default_rng(int(require(config, "qim", "dither_seed"))).uniform(0, 1, pilot_count) * steps
    pilot = np.random.default_rng(int(require(config, "qim", "pilot_seed"))).choice(np.asarray([-1, 1], dtype=np.int8), pilot_count)

    runtime = SD15Runtime.load(
        model_path=require(config, "model", "path"), device=require(config, "runtime", "device"),
        dtype=require(config, "runtime", "dtype"), resolution=int(require(config, "model", "resolution")),
        steps=int(require(config, "model", "num_inference_steps")), guidance_scale=float(require(config, "model", "guidance_scale")),
        feature_pool_size=int(require(config, "reader", "feature_pool_size")), use_fp16_variant=bool(require(config, "model", "use_fp16_variant")),
    )
    batch_size = int(require(config, "runtime", "batch_size"))
    attack = ImageAttack("blur_sigma_2", "gaussian_blur", float(require(config, "attack", "sigma")))
    split_seed = seed + 101
    offsets = {"calibration": 0, "validation": source_splits["calibration"], "test": source_splits["calibration"] + source_splits["validation"]}
    records = {split: _records(split, limits[split], seed=split_seed, prompt_seed=int(require(config, "experiment", "prompt_seed")), offset=offsets[split]) for split in ("calibration", "validation", "test")}
    unsharp_specs = list(require(config, "deblur", "candidates"))
    data: dict[str, dict[str, Any]] = {}
    embedding_psnr: dict[str, dict[str, float]] = {}
    print("stage=build_full_spatial_cache", flush=True)
    for split in ("calibration", "validation", "test"):
        print(f"stage=decode_write_blur split={split}", flush=True)
        clean_images = _decode_images(runtime, cache[f"{split}_terminal"], batch_size=batch_size)
        written = _write_images(runtime, cache[f"{split}_terminal"], clean_images, carriers=selected_carriers, pilot=pilot, steps=steps, dither=dither, batch_size=batch_size)
        embedding_psnr[split] = summarize_values(written["embedding_psnr"])
        seeds = _attack_seeds(records[split], attack_index=0, seed=int(require(config, "attack", "seed")))
        clean_latent, blurred_clean = _attack_and_encode(runtime, clean_images, attack, seeds=seeds, batch_size=batch_size, retain_images=True)
        watermark_latent, blurred_watermark = _attack_and_encode(runtime, written["images"], attack, seeds=seeds, batch_size=batch_size, retain_images=True)
        assert blurred_clean is not None and blurred_watermark is not None
        deblur_scores: dict[str, dict[str, np.ndarray]] = {}
        for candidate in unsharp_specs:
            name = str(candidate["name"])
            radius = float(candidate["radius"])
            percent = int(candidate["percent"])
            if percent == 0:
                candidate_clean, candidate_watermark = clean_latent, watermark_latent
            else:
                candidate_clean = _encode_images(runtime, _unsharp(blurred_clean, radius=radius, percent=percent), batch_size)
                candidate_watermark = _encode_images(runtime, _unsharp(blurred_watermark, radius=radius, percent=percent), batch_size)
            deblur_scores[name] = {
                "clean": _qim_presence(candidate_clean, pool=pool, selected_indices=selected_indices, alpha=alpha, beta=beta, steps=steps, dither=dither, pilot=pilot),
                "watermark": _qim_presence(candidate_watermark, pool=pool, selected_indices=selected_indices, alpha=alpha, beta=beta, steps=steps, dither=dither, pilot=pilot),
            }
        np.savez(
            run_dir / "cache" / f"blur2_spatial_{split}.npz",
            clean_rgb=_pil_uint8(blurred_clean), watermark_rgb=_pil_uint8(blurred_watermark),
            clean_latent=clean_latent, watermark_latent=watermark_latent, source_delta=written["source_delta"],
        )
        data[split] = {"clean": clean_latent, "watermark": watermark_latent, "delta": written["source_delta"], "deblur": deblur_scores}
        del clean_images, written, blurred_clean, blurred_watermark

    calibration_auc = {name: _auc(data["calibration"]["deblur"][name]["clean"], data["calibration"]["deblur"][name]["watermark"]) for name in data["calibration"]["deblur"]}
    selected_deblur = max(calibration_auc, key=calibration_auc.get)
    print(f"stage=fit_effective_templates selected_deblur={selected_deblur}", flush=True)
    calibration_difference = data["calibration"]["watermark"] - data["calibration"]["clean"]
    templates = _fit_effective_templates(calibration_difference, data["calibration"]["delta"], ridge=float(require(config, "effective_template", "ridge")))
    shuffled = _fit_effective_templates(calibration_difference, np.random.default_rng(seed + 71).permutation(data["calibration"]["delta"]), ridge=float(require(config, "effective_template", "ridge")))
    diagnostic = {
        split: {
            "explained_fraction": _explained_fraction(data[split]["watermark"] - data[split]["clean"], data[split]["delta"], templates),
            "shuffled_delta_explained_fraction": _explained_fraction(data[split]["watermark"] - data[split]["clean"], data[split]["delta"], shuffled),
        }
        for split in ("calibration", "validation", "test")
    }
    clean_mean = data["calibration"]["clean"].mean(axis=0, dtype=np.float64).astype(np.float32)
    response = {split: {kind: _template_response(data[split][kind], clean_mean, templates) for kind in ("clean", "watermark")} for split in data}
    logistic_cfg = require(config, "effective_template", "logistic")
    linear_reader = _fit_reader(response["calibration"]["clean"], response["calibration"]["watermark"], logistic_cfg, seed + 1)
    quadratic = {split: {kind: np.concatenate([response[split][kind], response[split][kind] ** 2], axis=1) for kind in ("clean", "watermark")} for split in data}
    quadratic_reader = _fit_reader(quadratic["calibration"]["clean"], quadratic["calibration"]["watermark"], logistic_cfg, seed + 2)

    print("stage=fit_spatial_cnn", flush=True)
    template_image = templates.reshape(pilot_count, *latent_shape)
    template_norm = np.maximum(np.sqrt(np.mean(template_image**2, axis=(1, 2, 3), dtype=np.float64)), 1e-8).astype(np.float32)
    normalized_templates = template_image / template_norm.reshape(-1, 1, 1, 1)
    wrong_templates = _wrong_templates(normalized_templates, seed + 3)
    latent_scale = np.maximum(data["calibration"]["clean"].std(axis=(0, 2, 3), dtype=np.float64), 1e-5).astype(np.float32)
    calibration_maps = _local_maps(data["calibration"]["clean"], clean_mean, normalized_templates)
    map_scale = np.maximum(calibration_maps.std(axis=(0, 2, 3), dtype=np.float64), 1e-5).astype(np.float32)
    cnn_input = {split: {kind: _cnn_inputs(data[split][kind], clean_mean=clean_mean, latent_scale=latent_scale, templates=normalized_templates, map_scale=map_scale) for kind in ("clean", "watermark")} for split in data}
    wrong_train = _cnn_inputs(data["calibration"]["watermark"], clean_mean=clean_mean, latent_scale=latent_scale, templates=wrong_templates, map_scale=map_scale)
    cnn_cfg = require(config, "spatial_cnn")
    cnn, cnn_training = _fit_spatial_reader(cnn_input["calibration"]["clean"], cnn_input["calibration"]["watermark"], wrong_train, pilot=pilot, epochs=int(require(cnn_cfg, "epochs")), batch_size=int(require(cnn_cfg, "batch_size")), learning_rate=float(require(cnn_cfg, "learning_rate")), weight_decay=float(require(cnn_cfg, "weight_decay")), pilot_weight=float(require(cnn_cfg, "pilot_weight")), temperature=float(require(cnn_cfg, "logsumexp_temperature")), seed=seed + 4, device=str(require(cnn_cfg, "device")))
    wrong_test_input = _cnn_inputs(data["test"]["watermark"], clean_mean=clean_mean, latent_scale=latent_scale, templates=wrong_templates, map_scale=map_scale)

    methods: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "analytic_blur2": {split: data[split]["deblur"]["blurred"] for split in data},
        f"oracle_unsharp_{selected_deblur}": {split: data[split]["deblur"][selected_deblur] for split in data},
        "effective_template_linear": {split: {kind: _logistic_score(response[split][kind], linear_reader) for kind in ("clean", "watermark")} for split in data},
        "effective_template_quadratic": {split: {kind: _logistic_score(quadratic[split][kind], quadratic_reader) for kind in ("clean", "watermark")} for split in data},
        "spatial_cnn": {split: {kind: _spatial_score(cnn, cnn_input[split][kind], int(require(cnn_cfg, "batch_size"))) for kind in ("clean", "watermark")} for split in data},
    }
    target_fprs = [float(value) for value in require(config, "detector", "target_fprs")]
    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, split_values in methods.items():
        thresholds = _calibrate_thresholds(split_values["validation"]["clean"], target_fprs)
        result = _evaluate_detection(split_values["test"]["clean"], split_values["test"]["watermark"], thresholds)
        results[name] = result
        row: dict[str, Any] = {"method": name, "auc": result["auc"]}
        for point in result["operating_points"]:
            tag = f"{point['target_fpr']:.2f}".replace(".", "p")
            row[f"tpr_{tag}"] = point["test_tpr"]
            row[f"fpr_{tag}"] = point["test_fpr"]
        rows.append(row)
    cnn_wrong_score = _spatial_score(cnn, wrong_test_input, int(require(cnn_cfg, "batch_size")))
    cnn_threshold_01 = next(point["threshold"] for point in results["spatial_cnn"]["operating_points"] if abs(point["target_fpr"] - 0.01) < 1e-9)
    wrong_key_diagnostic = {"correct_vs_wrong_auc": _auc(cnn_wrong_score, methods["spatial_cnn"]["test"]["watermark"]), "wrong_key_positive_rate_at_1pct_threshold": float(np.mean(cnn_wrong_score >= cnn_threshold_01))}

    with (run_dir / "metrics" / "reader_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(run_dir / "models" / "effective_templates.npz", templates=template_image, clean_mean=clean_mean, latent_scale=latent_scale, map_scale=map_scale, selected_indices=selected_indices, pilot=pilot)
    torch.save(cnn.state_dict(), run_dir / "models" / "spatial_cnn.pt")
    summary = {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "known blur sigma=2; frozen pure16 tau1.3 writer; paired training diagnostics; single-image test detectors",
        "experiment": require(config, "experiment"), "limits": limits, "embedding_psnr": embedding_psnr,
        "selected_indices": selected_indices.tolist(), "pilot": pilot.tolist(),
        "deblur_calibration_auc": calibration_auc, "selected_deblur": selected_deblur,
        "effective_template_diagnostic": diagnostic, "cnn_training": cnn_training,
        "cnn_wrong_key_diagnostic": wrong_key_diagnostic, "results": results,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()},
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
