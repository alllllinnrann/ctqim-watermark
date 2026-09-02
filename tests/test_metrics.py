"""Container-contract tests for shared metric helpers."""

from __future__ import annotations

import unittest

import numpy as np

from ctqim.metrics import summarize_values


class SummarizeValuesTests(unittest.TestCase):
    def test_list_and_numpy_array_have_identical_summaries(self) -> None:
        expected = {"mean": 2.5, "median": 2.5, "min": 1.0, "max": 4.0}
        self.assertEqual(summarize_values([1.0, 2.0, 3.0, 4.0]), expected)
        self.assertEqual(summarize_values(np.asarray([1.0, 2.0, 3.0, 4.0])), expected)

    def test_empty_collection_has_no_summary(self) -> None:
        self.assertIsNone(summarize_values([]))
        self.assertIsNone(summarize_values(np.asarray([], dtype=np.float64)))

    def test_nan_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not contain NaN"):
            summarize_values(np.asarray([1.0, np.nan]))


if __name__ == "__main__":
    unittest.main()
