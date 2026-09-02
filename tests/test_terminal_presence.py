"""CPU tests for presence-threshold and aggregation helpers."""

from __future__ import annotations

import unittest

import numpy as np

from ctqim.experiments.terminal_presence import (
    _conservative_threshold,
    _detection_summary,
    _presence_scores,
)


class TerminalPresenceTests(unittest.TestCase):
    def test_conservative_threshold_does_not_exceed_requested_empirical_fpr(self) -> None:
        clean = np.arange(100, dtype=np.float64)
        for target in (0.0, 0.01, 0.05, 0.10):
            threshold = _conservative_threshold(clean, target)
            self.assertLessEqual(float(np.mean(clean >= threshold)), target + 1e-12)

    def test_pilot_alignment_and_lattice_confidence(self) -> None:
        scores = np.asarray(
            [
                [0.2, -0.3, 0.4, -0.5, 0.45, -0.40],
                [-0.2, 0.3, -0.4, 0.5, -0.10, 0.05],
            ],
            dtype=np.float64,
        )
        pilot = np.asarray([1, -1], dtype=np.int8)
        result = _presence_scores(scores, pilot=pilot, expected_symbols=None, payload_count=4)
        self.assertAlmostEqual(float(result["pilot_soft_mean"][0]), 0.425)
        self.assertEqual(int(result["pilot_match_count"][0]), 2)
        self.assertAlmostEqual(float(result["pilot_match_fraction"][1]), 0.0)
        self.assertTrue(np.allclose(result["lattice_any_coset"], np.mean(np.abs(scores), axis=1)))

    def test_detection_summary_uses_validation_threshold_on_test(self) -> None:
        validation_clean = np.linspace(-1.0, 0.0, 100)
        test_clean = np.linspace(-0.9, 0.1, 100)
        test_watermark = np.linspace(0.2, 1.2, 100)
        summary = _detection_summary(
            validation_clean,
            test_clean,
            test_watermark,
            target_fprs=[0.01],
        )
        self.assertGreater(summary["auc"], 0.99)
        self.assertEqual(len(summary["operating_points"]), 1)
        self.assertLessEqual(summary["operating_points"][0]["validation_fpr"], 0.01)


if __name__ == "__main__":
    unittest.main()
