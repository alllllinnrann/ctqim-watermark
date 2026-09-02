"""Metrics for a finite direct-observation watermark channel."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def signs(values: np.ndarray) -> np.ndarray:
    return np.where(values >= 0.0, 1, -1).astype(np.int8)


def bit_error_rate(symbols: np.ndarray, scores: np.ndarray) -> tuple[float, list[float]]:
    symbols = np.asarray(symbols)
    scores = np.asarray(scores)
    if symbols.shape != scores.shape:
        raise ValueError(f"shape mismatch: {symbols.shape} vs {scores.shape}")
    errors = signs(scores) != signs(symbols)
    return float(errors.mean()), [float(x) for x in errors.mean(axis=0)]


def _gmi_for_scale(symbols: np.ndarray, scores: np.ndarray, scale: float) -> float:
    # logaddexp is numerically stable for large confidence scores.
    cross_entropy_bits = np.logaddexp(0.0, -scale * symbols * scores).mean() / math.log(2.0)
    return float(max(0.0, 1.0 - cross_entropy_bits))


def generalized_mutual_information(
    symbols: np.ndarray,
    scores: np.ndarray,
    *,
    calibration_temperatures: list[float] | np.ndarray | None = None,
    candidate_scales: np.ndarray | None = None,
) -> tuple[float, list[float], list[float]]:
    """Estimate binary mismatched-decoder GMI from held-out soft scores.

    If no calibration temperatures are supplied, the scalar temperature is fit
    separately per mode on the supplied samples. This is suitable only for a
    *calibration split*. For a held-out test split, pass temperatures fit on a
    disjoint validation set; otherwise selecting them on test data gives a
    positive finite-sample bias. Total payload must later use a joint or ECC
    evaluation because modes need not be independent.
    """
    symbols = np.asarray(symbols, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if symbols.shape != scores.shape:
        raise ValueError(f"shape mismatch: {symbols.shape} vs {scores.shape}")
    if candidate_scales is None:
        candidate_scales = np.concatenate(([0.0], np.logspace(-4, 4, 321)))

    per_mode: list[float] = []
    chosen_scales: list[float] = []
    if calibration_temperatures is not None:
        if len(calibration_temperatures) != symbols.shape[1]:
            raise ValueError("number of calibration temperatures must equal number of modes")
        for index, scale in enumerate(calibration_temperatures):
            per_mode.append(_gmi_for_scale(symbols[:, index], scores[:, index], float(scale)))
            chosen_scales.append(float(scale))
    else:
        for index in range(symbols.shape[1]):
            candidates = [
                _gmi_for_scale(symbols[:, index], scores[:, index], float(scale))
                for scale in candidate_scales
            ]
            best = int(np.argmax(candidates))
            per_mode.append(float(candidates[best]))
            chosen_scales.append(float(candidate_scales[best]))
    return float(np.sum(per_mode)), per_mode, chosen_scales


def psnr(clean: np.ndarray, watermarked: np.ndarray, *, data_range: float = 1.0) -> float:
    """PSNR for RGB images in ``[0, data_range]``; returns ``inf`` if identical."""
    mse = float(np.mean((np.asarray(clean, dtype=np.float32) - np.asarray(watermarked, dtype=np.float32)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * math.log10(data_range) - 10.0 * math.log10(mse))


def summarize_values(values: Sequence[float] | np.ndarray) -> dict[str, float] | None:
    """Summarize a finite numeric collection without imposing a container type.

    Experiment code produces both Python lists and NumPy arrays.  Normalizing
    here keeps container compatibility in the metrics layer instead of making
    every caller adapt its data before requesting the same statistics.
    """
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    if data.size == 0:
        return None
    if not np.all(np.isfinite(data) | np.isinf(data)):
        raise ValueError("summary values must not contain NaN")
    return {
        "mean": float(data.mean()),
        "median": float(np.median(data)),
        "min": float(data.min()),
        "max": float(data.max()),
    }


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson interval for a Bernoulli success probability."""
    if total <= 0:
        raise ValueError("total must be positive")
    proportion = successes / total
    denominator = 1.0 + (z * z) / total
    center = (proportion + (z * z) / (2.0 * total)) / denominator
    radius = (z / denominator) * math.sqrt(
        proportion * (1.0 - proportion) / total + (z * z) / (4.0 * total * total)
    )
    return float(max(0.0, center - radius)), float(min(1.0, center + radius))


def summarize_channel(
    symbols: np.ndarray,
    scores: np.ndarray,
    *,
    gmi_calibration_temperatures: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    ber, per_bit_ber = bit_error_rate(symbols, scores)
    correct = int(np.sum(signs(scores) == signs(symbols)))
    total = int(np.size(symbols))
    total_gmi, per_bit_gmi, temperatures = generalized_mutual_information(
        symbols, scores, calibration_temperatures=gmi_calibration_temperatures
    )
    return {
        "bit_error_rate": ber,
        "bit_accuracy": float(correct / total),
        "bit_accuracy_wilson_95": list(wilson_interval(correct, total)),
        "bit_count": total,
        "per_bit_error_rate": per_bit_ber,
        "sum_per_bit_gmi_bits": total_gmi,
        "per_bit_gmi_bits": per_bit_gmi,
        "gmi_temperature_per_bit": temperatures,
        "gmi_temperatures_fit_on_this_split": gmi_calibration_temperatures is None,
    }
