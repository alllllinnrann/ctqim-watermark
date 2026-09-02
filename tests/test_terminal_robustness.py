"""CPU tests for robustness threshold and preview helpers."""

from __future__ import annotations

import unittest

import numpy as np

from ctqim.experiments.terminal_robustness import (
    _calibrate_thresholds,
    _evaluate_detection,
    _preview_selection,
)


class TerminalRobustnessTests(unittest.TestCase):
    def test_frozen_threshold_is_reused_on_test(self) -> None:
        validation = np.linspace(-1.0, 0.0, 100)
        calibrated = _calibrate_thresholds(validation, [0.01])
        result = _evaluate_detection(
            np.linspace(-0.9, 0.1, 100),
            np.linspace(0.2, 1.2, 100),
            calibrated,
        )
        self.assertEqual(result["operating_points"][0]["threshold"], calibrated[0]["threshold"])
        self.assertGreater(result["auc"], 0.99)

    def test_preview_selection_is_unique_and_balanced(self) -> None:
        selected = _preview_selection(np.arange(20, dtype=np.float64), count_per_category=2)
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({index for _, index in selected}), 6)
        self.assertEqual({category for category, _ in selected}, {"poor", "median", "typical"})


if __name__ == "__main__":
    unittest.main()
