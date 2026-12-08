# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Q-error metrics and outputs of the SICE reference evaluation.

The reference (`evaluation/trainer.py:97-151, 458-466`) de-normalises both the
model outputs and the clipped float32 labels with the run's `Normalizer` (use
`SiceDataset.eval_labels_ms`, not the raw labels), then reports
`q = max(p / t, t / p)` over the pairs where neither value is zero: the median
(`np.median`), the 90th and 95th percentiles (`np.percentile`, linear), the
maximum and the mean, all in float64.
"""

from __future__ import annotations

from collections.abc import Mapping
import csv
import io
import math
import re
from typing import Any

import fsspec
import numpy as np

from sice_tpu import data

SUMMARY_KEYS = ("q50", "q90", "q95", "max", "mean")


def qerror_per_row(pred_ms: np.ndarray, true_ms: np.ndarray) -> np.ndarray:
  """One float64 Q-error per (flattened) pair; inf where either is zero.

  This is the reference's per-query output (`get_qerror_distribution`) on
  finite inputs; non-finite inputs give non-finite entries instead of being
  dropped, so entry i always belongs to pair i.

  Args:
    pred_ms: Predictions on the raw scale.
    true_ms: True values on the raw scale.

  Returns:
    The Q-errors.
  """
  p = np.array(pred_ms, dtype=np.float64).ravel()
  t = np.array(true_ms, dtype=np.float64).ravel()
  q = np.full(p.shape, np.inf)
  keep = (t != 0) & (p != 0)
  q[keep] = np.maximum(p[keep] / t[keep], t[keep] / p[keep])
  return q


def qerror(pred_ms: np.ndarray, true_ms: np.ndarray) -> np.ndarray:
  """The Q-errors the reference summarises (`print_qerror`), in input order.

  Pairs with a zero prediction or label are dropped, so the result can be
  shorter than the inputs.

  Args:
    pred_ms: Predictions on the raw scale.
    true_ms: True values on the raw scale.

  Returns:
    float64 Q-errors.
  """
  p = np.array(pred_ms, dtype=np.float64).ravel()
  t = np.array(true_ms, dtype=np.float64).ravel()
  return qerror_per_row(p, t)[(t != 0) & (p != 0)]


def summarize(q: np.ndarray) -> dict[str, float]:
  """q50 (`np.median`), q90 and q95 (`np.percentile`), max and mean of `q`."""
  q = np.asarray(q, dtype=np.float64).ravel()
  return {
      "q50": float(np.median(q)),
      "q90": float(np.percentile(q, 90, method="linear")),
      "q95": float(np.percentile(q, 95, method="linear")),
      "max": float(np.max(q)),
      "mean": float(np.mean(q)),
  }


def qerror_summary(
    ds: data.SiceDataset, rows: np.ndarray, predictions: np.ndarray
) -> dict[str, float] | None:
  """The summary of normalised predictions of dataset rows.

  Args:
    ds: The dataset.
    rows: Dataset rows of the predictions.
    predictions: Normalised predictions, one per row.

  Returns:
    The `summarize` statistics, or None if no pair is left.
  """
  q = qerror(ds.normalizer.unnormalize(predictions), ds.eval_labels_ms(rows))
  return summarize(q) if q.size else None


def summary_text(summary: Mapping[str, float] | None) -> str:
  """A one-line rendering of a `qerror_summary` for logs."""
  if summary is None:
    return "n/a"
  return " ".join(f"{k} {summary[k]:.4f}" for k in SUMMARY_KEYS)


def json_safe(value: Any) -> Any:
  """Converts numpy values to JSON types; non-finite floats become None."""
  if isinstance(value, Mapping):
    return {str(k): json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [json_safe(v) for v in value]
  if isinstance(value, (np.integer, np.bool_)):
    return value.item()
  if isinstance(value, (float, np.floating)):
    value = float(value)
    return value if math.isfinite(value) else None
  return value


def write_text(path: str, text: str) -> None:
  """Writes `text` to a local or fsspec path."""
  with fsspec.open(path, "w") as f:
    f.write(text)


def write_test_predictions(
    path: str, ds: data.SiceDataset, rows: np.ndarray, predictions: np.ndarray
) -> None:
  """Writes the per-query test CSV: row, label, prediction and Q-error.

  Labels and predictions are de-normalised to the dataset's label unit; the
  labels are the clipped ones the reference scores against, and a pair with
  a zero gets an infinite Q-error, as in the reference's per-query output.

  Args:
    path: Output path.
    ds: The dataset.
    rows: Test rows, in order.
    predictions: Their normalised predictions.
  """
  unit = re.sub(r"\W", "", str(ds.meta.get("labels_unit") or "raw"))
  labels = ds.eval_labels_ms(rows)
  values = ds.normalizer.unnormalize(predictions)
  out = io.StringIO()
  writer = csv.writer(out, lineterminator="\n")
  writer.writerow(["row", f"label_{unit}", f"prediction_{unit}", "qerror"])
  for row, label, value, q in zip(
      rows, labels, values, qerror_per_row(values, labels)
  ):
    writer.writerow([int(row)] + [repr(float(v)) for v in (label, value, q)])
  write_text(path, out.getvalue())
