import numpy as np

from ctqim.experiments.terminal_blur2_frontend_sweep import _partial_auc
from ctqim.experiments.terminal_presence import _auc
from ctqim.experiments.terminal_sd35_locked_threshold_sweep import (
    _auc_fast,
    _partial_auc_fast,
    _threshold_operating_points,
)


def test_fast_auc_matches_reference_with_ties() -> None:
    clean = np.asarray([0.0, 0.2, 0.2, 0.7])
    watermark = np.asarray([0.2, 0.6, 0.9])
    np.testing.assert_allclose(_auc_fast(clean, watermark), _auc(clean, watermark))


def test_fast_partial_auc_matches_reference_without_ties() -> None:
    clean = np.asarray([0.01, 0.12, 0.23, 0.34, 0.45, 0.56])
    watermark = np.asarray([0.15, 0.31, 0.48, 0.62, 0.77, 0.91])
    for maximum in (0.2, 0.5, 1.0):
        expected = _partial_auc(clean, watermark, maximum)["normalized_area"]
        actual = _partial_auc_fast(clean, watermark, maximum)["normalized_area"]
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_unified_threshold_controls_every_calibration_condition() -> None:
    scores = {
        "a": np.linspace(0.0, 1.0, 1000, endpoint=False),
        "b": np.linspace(0.1, 1.1, 1000, endpoint=False),
    }
    points = _threshold_operating_points(scores, [0.005, 0.01, 0.02])
    for point in points:
        assert point["worst_threshold_calibration_fpr"] <= point["target_fpr"]


if __name__ == "__main__":
    test_fast_auc_matches_reference_with_ties()
    test_fast_partial_auc_matches_reference_without_ties()
    test_unified_threshold_controls_every_calibration_condition()
    print("NUMERIC_TESTS_OK")
