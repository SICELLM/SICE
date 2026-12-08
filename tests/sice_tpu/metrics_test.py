# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the SICE recipe's Q-error metrics."""

from __future__ import annotations

import json
import math

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from sice_tpu import data
from sice_tpu import metrics


class QErrorTest(parameterized.TestCase):

  def test_hand_values(self):
    q = metrics.qerror([2.0, 1.0, 3.0, 0.5], [1.0, 2.0, 3.0, 2.0])
    self.assertEqual(q.dtype, np.float64)
    np.testing.assert_array_equal(q, [2.0, 2.0, 1.0, 4.0])

  def test_symmetric(self):
    p, t = np.array([3.0, 0.2]), np.array([1.5, 0.8])
    np.testing.assert_array_equal(metrics.qerror(p, t), metrics.qerror(t, p))

  def test_zero_pairs_are_dropped(self):
    # The reference keeps only pairs with a non-zero prediction and label.
    q = metrics.qerror([0.0, 2.0, 4.0, 3.0], [1.0, 0.0, 2.0, 3.0])
    np.testing.assert_array_equal(q, [2.0, 1.0])
    self.assertEmpty(metrics.qerror([0.0], [0.0]))

  def test_flattens_inputs(self):
    q = metrics.qerror([[2.0], [1.0]], [[1.0], [4.0]])
    np.testing.assert_array_equal(q, [2.0, 4.0])

  def test_nan_pairs_are_kept(self):
    q = metrics.qerror([np.nan, 2.0, 0.0], [1.0, 1.0, np.nan])
    np.testing.assert_array_equal(q, [np.nan, 2.0])


class QErrorPerRowTest(absltest.TestCase):

  def test_zero_pairs_are_inf_and_rows_align(self):
    q = metrics.qerror_per_row([0.0, 2.0, 4.0, 3.0], [1.0, 0.0, 2.0, 3.0])
    np.testing.assert_array_equal(q, [np.inf, np.inf, 2.0, 1.0])

  def test_equals_qerror_without_zeros(self):
    rng = np.random.default_rng(0)
    p, t = rng.uniform(0.1, 10, 50), rng.uniform(0.1, 10, 50)
    np.testing.assert_array_equal(
        metrics.qerror_per_row(p, t), metrics.qerror(p, t)
    )


class SummarizeTest(parameterized.TestCase):

  def test_hand_values_odd(self):
    # Linear percentiles over sorted [1, 2, 3, 4, 5]: rank 0.9 * 4 = 3.6
    # -> 4.6 and rank 0.95 * 4 = 3.8 -> 4.8.
    got = metrics.summarize(np.array([5.0, 1.0, 4.0, 2.0, 3.0]))
    self.assertEqual(set(got), {"q50", "q90", "q95", "max", "mean"})
    self.assertAlmostEqual(got["q50"], 3.0)
    self.assertAlmostEqual(got["q90"], 4.6)
    self.assertAlmostEqual(got["q95"], 4.8)
    self.assertEqual(got["max"], 5.0)
    self.assertAlmostEqual(got["mean"], 3.0)
    for value in got.values():
      self.assertIsInstance(value, float)

  def test_hand_values_even(self):
    # Median of two values is their mean; q90 = 1 + 0.9 * 9, q95 = 1 + 0.95 * 9.
    got = metrics.summarize([1.0, 10.0])
    self.assertAlmostEqual(got["q50"], 5.5)
    self.assertAlmostEqual(got["q90"], 9.1)
    self.assertAlmostEqual(got["q95"], 9.55)
    self.assertEqual(got["max"], 10.0)
    self.assertAlmostEqual(got["mean"], 5.5)

  def test_single_value(self):
    got = metrics.summarize([1.25])
    self.assertEqual(
        got, {"q50": 1.25, "q90": 1.25, "q95": 1.25, "max": 1.25, "mean": 1.25}
    )

  def test_matches_numpy_reference_calls(self):
    q = np.random.default_rng(1).lognormal(0.0, 0.5, 1001) + 1.0
    got = metrics.summarize(q)
    self.assertEqual(got["q50"], np.median(q))
    self.assertEqual(got["q90"], np.percentile(q, 90))
    self.assertEqual(got["q95"], np.percentile(q, 95))
    self.assertEqual(got["max"], np.max(q))
    self.assertEqual(got["mean"], np.mean(q))

  def test_nan_propagates(self):
    got = metrics.summarize([1.0, np.nan, 2.0])
    self.assertTrue(np.isnan(got["q50"]))
    self.assertTrue(np.isnan(got["mean"]))

  def test_end_to_end(self):
    # summarize(qerror(...)) as the reference evaluates predictions.
    got = metrics.summarize(metrics.qerror([2.0, 1.0, 0.0], [1.0, 1.0, 3.0]))
    self.assertAlmostEqual(got["q50"], 1.5)
    self.assertEqual(got["max"], 2.0)


class _Dataset:
  """What `qerror_summary` reads of a `data.SiceDataset`: labels all 0.5."""

  # mini = ln(1) = 0 and maxi = 2.
  normalizer = data.Normalizer(0.999, math.exp(2.0) - 0.001)

  def eval_labels_ms(self, rows: np.ndarray) -> np.ndarray:
    return self.normalizer.unnormalize(np.full(len(rows), 0.5))


class OutputsTest(absltest.TestCase):

  def test_qerror_summary_of_normalised_predictions(self):
    got = metrics.qerror_summary(_Dataset(), [3, 5], np.array([0.5, 0.25]))
    # De-normalised: e - 0.001 (the label) and e^0.5 - 0.001.
    want = metrics.summarize([1.0, (math.e - 0.001) / (math.exp(0.5) - 0.001)])
    self.assertEqual(set(got), set(metrics.SUMMARY_KEYS))
    for key, value in want.items():
      self.assertAlmostEqual(got[key], value, places=6)
    self.assertIsNone(metrics.qerror_summary(_Dataset(), [], np.zeros(0)))

  def test_summary_text(self):
    self.assertEqual(metrics.summary_text(None), "n/a")
    summary = {"mean": 5.0, "max": 4.0, "q95": 3.0, "q90": 2.0, "q50": 1.0}
    self.assertEqual(
        metrics.summary_text(summary),
        "q50 1.0000 q90 2.0000 q95 3.0000 max 4.0000 mean 5.0000",
    )

  def test_json_safe(self):
    value = {
        "a": np.int64(3),
        "b": [np.float32(1.5), float("nan"), np.inf],
        "c": (np.bool_(True), None, "x"),
        4: {"d": -np.inf},
    }
    got = metrics.json_safe(value)
    self.assertEqual(
        got,
        {
            "a": 3,
            "b": [1.5, None, None],
            "c": [True, None, "x"],
            "4": {"d": None},
        },
    )
    self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)


if __name__ == "__main__":
  absltest.main()
