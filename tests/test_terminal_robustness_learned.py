from __future__ import annotations

import numpy as np

from ctqim.experiments.terminal_robustness_learned import (
    _global_thresholds,
    _latent_descriptor,
    _radial_power_features,
)


def test_radial_power_features_shape_and_finiteness() -> None:
    values = np.random.default_rng(3).normal(size=(5, 2, 8, 8)).astype(np.float32)
    result = _radial_power_features(values, bands=3)
    assert result.shape == (5, 6)
    assert np.all(np.isfinite(result))


def test_latent_descriptor_contains_expected_groups() -> None:
    values = np.random.default_rng(4).normal(size=(3, 1, 8, 8)).astype(np.float32)
    carriers = np.eye(64, 2, dtype=np.float32)
    result = _latent_descriptor(
        values,
        selected_carriers=carriers,
        pilot=np.asarray([1, -1], dtype=np.int8),
        radial_bands=2,
        pool_scales=[1, 2],
    )
    # energy(1) + y/x gradients(2) + radial(2) + two keyed scales * 2 modes
    assert result.shape == (3, 9)
    assert np.all(np.isfinite(result))


def test_global_threshold_is_maximum_per_attack_quantile() -> None:
    thresholds = _global_thresholds(
        {"weak": np.asarray([0.0, 0.1, 0.2]), "strong": np.asarray([0.0, 0.4, 0.8])},
        [0.5],
    )
    assert len(thresholds) == 1
    assert 0.4 < thresholds[0]["threshold"] < 0.8
    assert thresholds[0]["validation_worst_fpr"] <= 0.5
