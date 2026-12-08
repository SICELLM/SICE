# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Dataset and batching for the SICE recipe.

A `SiceDataset` holds the rows of one (system, workload), prepared by the
PyTorch reference's own plan cleaning, tokenizer and Canon featuriser, so this
module only cuts token windows, pads and batches, as the reference does:

* Windows (`split_windows`): with the window length L and stride S of
  `SiceDataset.window` (a `WindowSpec`), a plan of n tokens (special tokens
  included) is one window if n <= L, else the windows `ids[S k : S k + L]`
  for k = 0 .. ceil((n - L) / S).
* Labels (`Normalizer`): the min-max-scaled log run time, clipped to
  [0.001, 1], as float32 in batches.
* Batches: B query rows; a short batch is padded with weight-0 copies of a
  real row. The windows of the real rows are packed, row by row, into one
  window axis whose length is the smallest multiple of `window_bucket` that
  holds them (at least one bucket); the free slots hold padding windows and
  padding rows own no window. Each window is right-padded with
  `SiceDataset.window`'s pad id to T tokens, the smallest of its sequence
  buckets that holds the batch's longest window.
* Updates (`update_batches`, `train_batches`): an optimizer update of
  `batch_size` rows is cut into micro-batches of `micro_batch` rows, the
  trainer's micro-steps. The loss weights are the reference's mean over the
  update's rows or, with `accumulation=(M, A)`, its accumulation cycle (the
  MSE means of micro-batches of M rows, each divided by A).
  Every row slot's `loss_denominator` is 1 / batch_size, so an update's
  denominators sum to 1 and the trainer's accumulated gradient (the sum of
  the micro-steps' gradients over the sum of their denominators) is that of
  `sum(weights * (prediction - labels) ** 2)` over the update's rows: the
  reference's update, for every micro-batch size.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import dataclasses
from typing import Any

import numpy as np

# Default multiple of a batch's packed window axis.
WINDOW_BUCKET = 64
# The smallest of the power-of-two sequence buckets (`sequence_buckets`).
_FIRST_SEQUENCE_BUCKET = 512
# Widths of a Canon clause row's join, fanout, table and filter tokens, the
# featuriser's layout: the defaults of `canon.CanonConfig`'s `hist_dim`,
# `fanout_dim`, `table_dim` and `filter_dim`, and the widths `handoff` checks
# the GPU path's padded features against.
CANON_TOKEN_WIDTHS: tuple[int, int, int, int] = (40, 42, 4, 75)

SPLITS: Mapping[str, int] = {"train": 0, "val": 1, "test": 2}
# Batch arrays the model reads: the packed windows (`input_ids` and
# `attention_mask`, int32 [N, T], padded with the pad id and mask 0, wholly in
# padding windows; `window_owner`, int32 [N], each window's batch row, 0 for
# padding windows; `window_valid`, bool [N]) and the rows' Canon inputs,
# [B, ...].
MODEL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "window_owner",
    "window_valid",
    "canon_x",
    "canon_mask",
    "canon_counts",
    "canon_num_clauses",
)
# Plus the rows' float32 [B] labels, loss weights and denominator shares.
BATCH_KEYS = MODEL_INPUT_KEYS + ("labels", "weights", "loss_denominator")


@dataclasses.dataclass(frozen=True)
class Normalizer:
  """The reference label normaliser (`evaluation/utils.py:Normalizer`).

  `mini = ln(min_cost + 0.001)` and `maxi = ln(max_cost + 0.001)`; the
  reference fits min_cost and max_cost over every label of every file the
  run reads (test file included).
  """

  min_cost: float
  max_cost: float

  @property
  def mini(self) -> float:
    return float(np.log(float(self.min_cost) + 0.001))

  @property
  def maxi(self) -> float:
    return float(np.log(float(self.max_cost) + 0.001))

  def normalize(self, raw: np.ndarray) -> np.ndarray:
    """`clip((ln(raw + 0.001) - mini) / (maxi - mini), 0.001, 1)`, float64."""
    logs = np.log(np.asarray(raw, dtype=np.float64) + 0.001)
    norm = np.minimum((logs - self.mini) / (self.maxi - self.mini), 1.0)
    return np.maximum(norm, 0.001)

  def unnormalize(self, norm: np.ndarray) -> np.ndarray:
    """`exp(x * (maxi - mini) + mini) - 0.001` of float32-rounded x.

    As the reference's `unnormalize_labels`, the input is rounded to float32
    and the arithmetic runs in float64 (its float64 mini/maxi under NumPy 2).

    Args:
      norm: Normalised values (model outputs or normalised labels).

    Returns:
      Raw-scale values in float64.
    """
    x = np.asarray(norm, dtype=np.float32).astype(np.float64)
    return np.exp(x * (self.maxi - self.mini) + self.mini) - 0.001


@dataclasses.dataclass(frozen=True)
class WindowSpec:
  """How a dataset's plans are cut into windows and padded in batches.

  Attributes:
    length: L, the longest window: the backbone's window length.
    stride: The distance between the starts of a plan's windows.
    pad_id: The token id that pads windows: the tokenizer's pad id.
    buckets: The sequence lengths T that batches are padded to, ascending,
      the last one L (`sequence_buckets`).
  """

  length: int
  stride: int
  pad_id: int
  buckets: tuple[int, ...]


@dataclasses.dataclass(eq=False)
class SiceDataset:
  """The prepared rows of one (system, workload); row i is one query plan.

  Attributes:
    token_ids: int32, every plan's tokens, special tokens included; row i's
      are `token_ids[token_offsets[i] : token_offsets[i + 1]]`.
    token_offsets: int64 [N + 1], row boundaries in `token_ids`.
    window: How the plans are cut into windows and padded.
    labels: float64 [N], raw run times (ms for PostgreSQL).
    canon_x: float32 [N, K, flat], Canon clause tokens.
    canon_mask: float32 [N, K, 1 + J + F + T + C], 1 = real token.
    canon_counts: float32 [N, 4], the first clause's (J, F, T, C) counts.
    canon_num_clauses: int32 [N], real clauses per query.
    split: int8 [N], 0 train, 1 validation, 2 test.
    canon_dims: (K, J, F, T, C): clauses, join columns, fanouts, tables and
      filter columns.
    normalizer: The run's label normaliser.
    meta: Metadata of the rows (system, workload, labels_unit, ...).
    norm_labels: float32 [N], normalised clipped labels (derived).
  """

  token_ids: np.ndarray = dataclasses.field(repr=False)
  token_offsets: np.ndarray = dataclasses.field(repr=False)
  window: WindowSpec
  labels: np.ndarray = dataclasses.field(repr=False)
  canon_x: np.ndarray = dataclasses.field(repr=False)
  canon_mask: np.ndarray = dataclasses.field(repr=False)
  canon_counts: np.ndarray = dataclasses.field(repr=False)
  canon_num_clauses: np.ndarray = dataclasses.field(repr=False)
  split: np.ndarray = dataclasses.field(repr=False)
  canon_dims: tuple[int, int, int, int, int]
  normalizer: Normalizer
  meta: dict[str, Any]
  norm_labels: np.ndarray = dataclasses.field(init=False, repr=False)

  def __post_init__(self):
    self.norm_labels = self.normalizer.normalize(self.labels).astype(np.float32)

  @property
  def system(self) -> str:
    """Database system of the plans, e.g. "postgres"."""
    return self.meta["system"]

  @property
  def workload(self) -> str:
    """Workload name, e.g. "tpch"."""
    return self.meta["workload"]

  def tokens(self, row: int) -> np.ndarray:
    """The token sequence of a row (a view into `token_ids`)."""
    return self.token_ids[self.token_offsets[row] : self.token_offsets[row + 1]]

  def indices(self, split: str) -> np.ndarray:
    """Rows of "train", "val" or "test", in dataset order."""
    return np.flatnonzero(self.split == SPLITS[split]).astype(np.int64)

  def eval_labels_ms(self, rows: np.ndarray) -> np.ndarray:
    """The labels the reference scores against, for Q-errors.

    The reference de-normalises the clipped float32 labels instead of using
    the raw run times, so the fastest query's label sits slightly above its
    raw value.

    Args:
      rows: Dataset rows.

    Returns:
      float64 `normalizer.unnormalize(norm_labels[rows])`.
    """
    return self.normalizer.unnormalize(self.norm_labels[np.asarray(rows)])


def sequence_buckets(length: int) -> tuple[int, ...]:
  """The sequence lengths T of the batches of windows of `length` tokens.

  The powers of two from 512 that are smaller than `length`, then `length`.
  A batch is padded to the smallest that holds its longest window, so XLA
  compiles one shape per bucket, and a batch whose longest window has more
  than 512 tokens is padded to less than twice that length.

  Args:
    length: The window length L.

  Returns:
    The buckets, ascending.
  """
  buckets = []
  bucket = _FIRST_SEQUENCE_BUCKET
  while bucket < length:
    buckets.append(bucket)
    bucket *= 2
  return (*buckets, length)


def num_windows(lengths: np.ndarray, max_len: int, stride: int) -> np.ndarray:
  """Window counts of sequences: 1 + ceil(max(L - max_len, 0) / stride)."""
  extra = np.maximum(np.asarray(lengths, dtype=np.int64) - max_len, 0)
  return 1 + (extra + stride - 1) // stride


def max_windows(ds: SiceDataset) -> int:
  """The most windows of any row of `ds` (0 without rows)."""
  counts = num_windows(
      np.diff(ds.token_offsets), ds.window.length, ds.window.stride
  )
  return int(counts.max(initial=0))


def split_windows(
    ids: np.ndarray, max_len: int, stride: int
) -> list[np.ndarray]:
  """The reference's windows of a token sequence, as views of `ids`.

  `QueryPlanPredictor.forward_per_window` (`utilsLLM.py:1733-1781`) also
  drops a later window that holds no more than the overlap. That never
  happens: a window starts only if the previous one ended before the last
  token, so it holds more than the overlap.

  Args:
    ids: The token sequence.
    max_len: Window length.
    stride: Distance between window starts.

  Returns:
    The windows.
  """
  count = int(num_windows(len(ids), max_len, stride))
  return [ids[k * stride : k * stride + max_len] for k in range(count)]


def steps_per_epoch(num_examples: int, batch_size: int) -> int:
  """Updates per epoch (the last one may be short)."""
  return -(-num_examples // batch_size)


def accumulation_weights(
    num_rows: int, micro_batch: int, accum_steps: int
) -> np.ndarray:
  """Row weights of one reference gradient-accumulation cycle.

  The reference takes each micro-batch's MSE mean, divides it by
  `accum_steps` and steps the optimizer after `accum_steps` micro-batches or
  at the end of the epoch (`evaluation/trainer.py:884-912`). A row of a
  micro-batch of s rows therefore weighs 1 / (accum_steps * s); the weights
  sum to 1 in a full cycle and to less in the epoch's short last one (TPC-H:
  1/24 x 8 + 1/12 x 2 = 0.5).

  Args:
    num_rows: Rows of the cycle, at most `micro_batch * accum_steps`.
    micro_batch: The reference's micro-batch size.
    accum_steps: The reference's accumulation steps.

  Returns:
    float64 [num_rows] weights.
  """
  first = np.arange(num_rows) // micro_batch * micro_batch
  return 1.0 / (accum_steps * np.minimum(micro_batch, num_rows - first))


def _make_batch(
    ds: SiceDataset,
    rows: np.ndarray,
    weights: np.ndarray,
    *,
    batch_size: int,
    pad_row: int,
    window_bucket: int,
    denominator: float,
) -> dict[str, np.ndarray]:
  """One batch of `batch_size` row slots; the real `rows` come first.

  Their windows (`ds.window`'s) fill the first slots of the window axis, row
  by row in window order. The other row slots copy `pad_row`'s Canon inputs
  and label, weigh 0 and own no window; a batch without real rows gets one
  bucket of padding windows. Every window is padded with `ds.window.pad_id`
  to T, the first of `ds.window.buckets` that holds the batch's longest
  window (the first bucket without windows). Every row slot gets the
  `loss_denominator` share `denominator`.
  """
  n_real = len(rows)
  padded = np.concatenate([rows, np.full(batch_size - n_real, pad_row)])
  all_weights = np.zeros(batch_size, np.float32)
  all_weights[:n_real] = weights
  spec = ds.window
  windows = [
      (b, window)
      for b, row in enumerate(rows)
      for window in split_windows(ds.tokens(row), spec.length, spec.stride)
  ]
  longest = max((len(window) for _, window in windows), default=0)
  seq_len = next(t for t in spec.buckets if t >= longest)
  slots = -(-max(1, len(windows)) // window_bucket) * window_bucket
  input_ids = np.full((slots, seq_len), spec.pad_id, np.int32)
  attention_mask = np.zeros((slots, seq_len), np.int32)
  window_owner = np.zeros(slots, np.int32)
  window_valid = np.zeros(slots, np.bool_)
  for slot, (b, window) in enumerate(windows):
    input_ids[slot, : len(window)] = window
    attention_mask[slot, : len(window)] = 1
    window_owner[slot] = b
    window_valid[slot] = True
  return {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "window_owner": window_owner,
      "window_valid": window_valid,
      "canon_x": ds.canon_x[padded],
      "canon_mask": ds.canon_mask[padded],
      "canon_counts": ds.canon_counts[padded],
      "canon_num_clauses": ds.canon_num_clauses[padded],
      "labels": ds.norm_labels[padded],
      "weights": all_weights,
      "loss_denominator": np.full(batch_size, denominator, np.float32),
  }


def update_batches(
    ds: SiceDataset,
    rows: np.ndarray,
    *,
    batch_size: int,
    accumulation: tuple[int, int] | None = None,
    micro_batch: int | None = None,
    window_bucket: int = WINDOW_BUCKET,
) -> list[dict[str, np.ndarray]]:
  """The micro-batches of one optimizer update over `rows`.

  `rows` (1 to `batch_size` of them, in order) weigh 1 / len(rows) each, or
  with `accumulation` the reference's `accumulation_weights`. They are cut
  into `batch_size // micro_batch` consecutive micro-batches of
  `micro_batch` row slots: a short update gets as many micro-batches as a
  full one, the last ones possibly without a real row, so that every update
  spans the same number of trainer micro-steps.

  Args:
    ds: The dataset.
    rows: The update's rows, in order.
    batch_size: Rows of a full update.
    accumulation: The reference's (micro-batch size, accumulation steps)
      that the loss weights reproduce (M * A = `batch_size`), or None.
    micro_batch: Rows per micro-batch, a divisor of `batch_size` (None: one
      batch per update).
    window_bucket: The packed window axis is a multiple of it.

  Returns:
    `batch_size // micro_batch` batches (`BATCH_KEYS`).
  """
  rows = np.asarray(rows, np.int64)
  micro_batch = micro_batch or batch_size
  if accumulation:
    weights = accumulation_weights(len(rows), *accumulation)
  else:
    weights = np.full(len(rows), 1.0 / len(rows))
  return [
      _make_batch(
          ds,
          rows[i : i + micro_batch],
          weights[i : i + micro_batch],
          batch_size=micro_batch,
          pad_row=rows[i] if i < len(rows) else rows[0],
          window_bucket=window_bucket,
          denominator=1.0 / batch_size,
      )
      for i in range(0, batch_size, micro_batch)
  ]


def train_batches(
    ds: SiceDataset,
    rows: np.ndarray,
    *,
    batch_size: int,
    num_epochs: int,
    seed: int,
    accumulation: tuple[int, int] | None = None,
    micro_batch: int | None = None,
    window_bucket: int = WINDOW_BUCKET,
) -> Iterator[dict[str, np.ndarray]]:
  """The `update_batches` of every update of `num_epochs` epochs.

  Epoch e visits `rows[np.random.default_rng([seed, e]).permutation(n)]`
  (no two (seed, epoch) pairs share a permutation stream; `seed` >= 0) in
  updates of `batch_size` rows; the epoch's last update may be short. The
  other arguments are those of `update_batches`.

  Yields:
    `num_epochs * steps_per_epoch(len(rows), batch_size) * (batch_size //
    micro_batch)` batches.
  """
  rows = np.asarray(rows, np.int64)
  for epoch in range(num_epochs):
    order = rows[np.random.default_rng([seed, epoch]).permutation(len(rows))]
    for start in range(0, len(rows), batch_size):
      yield from update_batches(
          ds,
          order[start : start + batch_size],
          batch_size=batch_size,
          accumulation=accumulation,
          micro_batch=micro_batch,
          window_bucket=window_bucket,
      )


def eval_batches(
    ds: SiceDataset,
    rows: np.ndarray,
    *,
    batch_size: int,
    window_bucket: int = WINDOW_BUCKET,
) -> list[dict[str, np.ndarray]]:
  """Batches over `rows` in order, as a list (so it can be re-iterated).

  Each chunk of `batch_size` rows is a one-batch update (`update_batches`):
  its real rows come first and weigh 1 / (real rows), so the predictions of
  the rows with weight > 0, concatenated over the batches, follow `rows`.

  Args:
    ds: The dataset.
    rows: Rows to evaluate.
    batch_size: Row slots per batch.
    window_bucket: The packed window axis is a multiple of it.

  Returns:
    The batches (empty if `rows` is).
  """
  rows = np.asarray(rows, np.int64)
  return [
      batch
      for start in range(0, len(rows), batch_size)
      for batch in update_batches(
          ds,
          rows[start : start + batch_size],
          batch_size=batch_size,
          window_bucket=window_bucket,
      )
  ]
