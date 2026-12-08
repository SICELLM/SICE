# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the SICE recipe's data pipeline."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import sice_testing
from sice_tpu import data

# Tiny Canon dimensions: K clauses, J join columns, F fanouts, T tables and
# C filter columns.
_K, _J, _F, _T, _C = 2, 2, 1, 2, 1
_FLAT = 40 * _J + 42 * _F + 4 * _T + 75 * _C
_MASK = 1 + _J + _F + _T + _C


def _synthetic_fields(
    lengths: Sequence[int],
    split: Sequence[int],
    seed: int = 0,
    window: data.WindowSpec = sice_testing.BERT_WINDOW,
) -> dict[str, Any]:
  """The `SiceDataset` fields of a small synthetic dataset.

  Its plans are [CLS] (101), ids in [1000, 30000), [SEP] (102).
  """
  rng = np.random.default_rng(seed)
  n = len(lengths)
  rows = [
      np.concatenate([[101], rng.integers(1000, 30000, l - 2), [102]])
      for l in lengths
  ]
  canon_x = np.zeros((n, _K, _FLAT), np.float32)
  canon_mask = np.zeros((n, _K, _MASK), np.float32)
  counts = np.zeros((n, 4), np.float32)
  num_clauses = np.zeros(n, np.int32)
  for i in range(n):
    num_clauses[i] = 1 + i % _K
    for k in range(num_clauses[i]):
      clause_counts = (1 + (i + k) % 2, 1, 1 + i % 2, (i + k) % 2)
      canon_x[i, k], canon_mask[i, k] = sice_testing.canon_clause(
          rng, clause_counts, (_J, _F, _T, _C)
      )
      if k == 0:
        counts[i] = clause_counts
  # Distinct labels spread over five orders of magnitude.
  labels = np.exp(rng.permutation(np.linspace(0.0, 12.0, n)))
  return {
      "token_ids": np.concatenate(rows).astype(np.int32),
      "token_offsets": (
          np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
      ),
      "window": window,
      "labels": labels,
      "canon_x": canon_x,
      "canon_mask": canon_mask,
      "canon_counts": counts,
      "canon_num_clauses": num_clauses,
      "split": np.asarray(split, np.int8),
      "canon_dims": (_K, _J, _F, _T, _C),
      "normalizer": data.Normalizer(
          float(labels.min() / 2), float(labels.max())
      ),
      "meta": {"system": "postgres", "workload": "tpch"},
  }


# Lengths around the window boundaries (1, 2, 3 and 4 windows).
_LENGTHS = (2, 300, 512, 513, 921, 922, 1330, 1331, 40, 800, 1740, 9)
_SPLIT = (0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2)


def _dataset(
    lengths: Sequence[int] = _LENGTHS,
    split: Sequence[int] = _SPLIT,
    seed: int = 0,
    window: data.WindowSpec = sice_testing.BERT_WINDOW,
) -> data.SiceDataset:
  return data.SiceDataset(**_synthetic_fields(lengths, split, seed, window))


def _rows_of(ds: data.SiceDataset, batch: dict[str, np.ndarray]) -> list[int]:
  """Dataset rows of a batch's rows (random Canon features are a unique key)."""
  key_to_row = {tuple(v): i for i, v in enumerate(ds.canon_x[:, 0, :4])}
  assert len(key_to_row) == len(ds.labels)
  return [key_to_row[tuple(v)] for v in batch["canon_x"][:, 0, :4]]


def _reference_step_weights(
    order: Sequence[int], micro_batch: int, accum_steps: int
) -> list[dict[int, float]]:
  """Per-row gradient weight of each optimizer step of the reference loop.

  Transcribes evaluation/trainer.py:884-912: zero_grad when
  (b - 1) % A == 0; each micro-batch adds MSE-mean / A; the optimizer steps
  when b % A == 0 or b is the epoch's last micro-batch.

  Args:
    order: Rows in the order the loader yields them.
    micro_batch: Micro-batch size.
    accum_steps: Accumulation steps, A.

  Returns:
    One {row: weight} dict per optimizer step.
  """
  micro = [
      list(order[i : i + micro_batch])
      for i in range(0, len(order), micro_batch)
  ]
  steps, grad = [], {}
  for b, rows in enumerate(micro, start=1):
    if (b - 1) % accum_steps == 0:
      grad = {}
    for row in rows:
      grad[row] = grad.get(row, 0.0) + 1.0 / len(rows) / accum_steps
    if b % accum_steps == 0 or b == len(micro):
      steps.append(grad)
  return steps


def _reference_windows(
    tokens: list[int], max_length: int, stride: int
) -> list[list[int]]:
  """Kept windows of utilsLLM.py:1739-1781, transcribed line by line."""
  overlap = max_length - stride
  all_windows, info = [], []
  if len(tokens) <= max_length:
    info.append((len(all_windows), 0, len(tokens)))
    all_windows.append(tokens)
  else:
    start = 0
    is_first = True
    while start < len(tokens):
      end = min(start + max_length, len(tokens))
      win_tokens = tokens[start:end]
      win_len = len(win_tokens)
      win_idx = len(all_windows)
      all_windows.append(win_tokens)
      if is_first:
        info.append((win_idx, 0, win_len))
        is_first = False
      else:
        ks = min(overlap, win_len)
        if ks < win_len:
          info.append((win_idx, ks, win_len))
      if end >= len(tokens):
        break
      start += stride
  return [all_windows[wi] for wi, _, _ in info]


class NormalizerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # mini = ln(1) = 0 and maxi = 2.
    self.norm = data.Normalizer(0.999, math.exp(2.0) - 0.001)

  def test_log_bounds(self):
    self.assertAlmostEqual(self.norm.mini, 0.0, places=12)
    self.assertAlmostEqual(self.norm.maxi, 2.0, places=12)

  def test_normalize_hand_values(self):
    raw = [math.e - 0.001, math.exp(0.5) - 0.001, 0.0, 0.999, 1e6]
    got = self.norm.normalize(raw)
    self.assertEqual(got.dtype, np.float64)
    # 0.0 and 0.999 map to ln(0.001)/2 < 0 and 0: both clip to 0.001; 1e6
    # clips to 1.
    np.testing.assert_allclose(got, [0.5, 0.25, 0.001, 0.001, 1.0], rtol=1e-12)

  def test_unnormalize_hand_values(self):
    got = self.norm.unnormalize(np.array([0.5, 0.0, 1.0]))
    self.assertEqual(got.dtype, np.float64)
    np.testing.assert_allclose(
        got,
        [math.e - 0.001, 0.999, math.exp(2.0) - 0.001],
        rtol=1e-6,
    )

  def test_unnormalize_rounds_input_to_float32(self):
    # Reference: np.array(x, dtype=np.float32), then float64 arithmetic.
    x = 0.1
    got = self.norm.unnormalize(np.array([x]))[0]
    x32 = float(np.float32(x))
    self.assertEqual(got, math.exp(x32 * 2.0 + 0.0) - 0.001)
    self.assertNotEqual(got, math.exp(x * 2.0) - 0.001)

  def test_round_trip(self):
    raw = np.array([1.5, 2.5, 7.0])
    back = self.norm.unnormalize(self.norm.normalize(raw))
    np.testing.assert_allclose(back, raw, rtol=1e-6)


class SplitWindowsTest(parameterized.TestCase):

  @parameterized.parameters(
      (1, [(0, 1)]),
      (2, [(0, 2)]),
      (512, [(0, 512)]),
      (513, [(0, 512), (409, 513)]),
      (921, [(0, 512), (409, 921)]),
      (922, [(0, 512), (409, 921), (818, 922)]),
      (1330, [(0, 512), (409, 921), (818, 1330)]),
      (1331, [(0, 512), (409, 921), (818, 1330), (1227, 1331)]),
  )
  def test_window_bounds(self, length, bounds):
    ids = np.arange(length)
    windows = data.split_windows(ids, 512, 409)
    self.assertEqual([(int(w[0]), int(w[-1]) + 1) for w in windows], bounds)
    for w in windows:
      np.testing.assert_array_equal(w, np.arange(w[0], w[-1] + 1))

  def test_matches_reference_loop(self):
    for max_len, stride, lengths in (
        (512, 409, range(1, 2501)),
        (2048, 1638, range(1, 6001, 7)),
    ):
      for length in lengths:
        tokens = list(range(length))
        want = _reference_windows(tokens, max_len, stride)
        got = data.split_windows(np.array(tokens), max_len, stride)
        self.assertEqual(
            [w.tolist() for w in got], want, msg=f"{max_len}: L={length}"
        )

  def test_matches_reference_loop_small_windows(self):
    for max_len, stride in ((8, 6), (5, 5), (7, 1), (6, 3)):
      for length in range(1, 80):
        tokens = list(range(length))
        want = _reference_windows(tokens, max_len, stride)
        got = data.split_windows(np.array(tokens), max_len, stride)
        self.assertEqual([w.tolist() for w in got], want)

  def test_window_count_formula(self):
    lengths = np.arange(1, 30001)
    want = [1 if l <= 512 else 1 + math.ceil((l - 512) / 409) for l in lengths]
    np.testing.assert_array_equal(data.num_windows(lengths, 512, 409), want)
    for length in (1, 512, 513, 921, 922, 5000, 29999):
      self.assertLen(
          data.split_windows(np.zeros(length), 512, 409),
          data.num_windows(length, 512, 409),
      )

  def test_windows_share_dtype_and_memory(self):
    ids = np.arange(1000, dtype=np.int32)
    for w in data.split_windows(ids, 512, 409):
      self.assertEqual(w.dtype, np.int32)
      self.assertTrue(np.shares_memory(w, ids))


class SizesTest(parameterized.TestCase):

  @parameterized.parameters(
      (1474, 24, 62),
      (1474, 4, 369),
      (729, 24, 31),
      (729, 4, 183),
      (90000, 24, 3750),
      (61165, 24, 2549),
      (24, 24, 1),
      (25, 24, 2),
      (0, 24, 0),
  )
  def test_steps_per_epoch(self, num_examples, batch_size, want):
    self.assertEqual(data.steps_per_epoch(num_examples, batch_size), want)

  def test_sequence_buckets(self):
    self.assertEqual(
        [data.sequence_buckets(n) for n in (512, 2048, 128, 1000)],
        [(512,), (512, 1024, 2048), (128,), (512, 1000)],
    )
    self.assertLen(data.sequence_buckets(131072), 9)
    self.assertEqual(data.sequence_buckets(131072)[-2:], (65536, 131072))


class AccumulationWeightsTest(parameterized.TestCase):

  def test_full_cycle(self):
    w = data.accumulation_weights(24, 4, 6)
    np.testing.assert_allclose(w, np.full(24, 1 / 24))
    self.assertAlmostEqual(w.sum(), 1.0)

  @parameterized.named_parameters(
      # TPC-H: 1474 = 61 * 24 + 10, last cycle micro-batches (4, 4, 2).
      ("tpch", 10, [1 / 24] * 8 + [1 / 12] * 2),
      # TPC-DS: 729 = 30 * 24 + 9, last cycle micro-batches (4, 4, 1).
      ("tpcds", 9, [1 / 24] * 8 + [1 / 6]),
      ("one_row", 1, [1 / 6]),
  )
  def test_short_cycle(self, num_rows, want):
    w = data.accumulation_weights(num_rows, 4, 6)
    np.testing.assert_allclose(w, want)
    # The reference still divides by 6: the weights sum to (#micro) / 6.
    self.assertAlmostEqual(w.sum(), math.ceil(num_rows / 4) / 6)

  def test_matches_the_micro_batch_rule(self):
    # A row of a micro-batch of s rows weighs 1 / (A * s), for every cycle.
    for micro_batch in range(1, 9):
      for accum_steps in range(1, 5):
        for num_rows in range(1, micro_batch * accum_steps + 1):
          sizes = [micro_batch] * (num_rows // micro_batch)
          if num_rows % micro_batch:
            sizes.append(num_rows % micro_batch)
          want = [1.0 / (accum_steps * s) for s in sizes for _ in range(s)]
          got = data.accumulation_weights(num_rows, micro_batch, accum_steps)
          self.assertEqual(got.dtype, np.float64)
          self.assertEqual(got.tolist(), want)


class SiceDatasetTest(parameterized.TestCase):

  def test_dataset_accessors(self):
    ds = _dataset()
    self.assertLen(ds.labels, len(_LENGTHS))
    self.assertEqual(ds.canon_dims, (_K, _J, _F, _T, _C))
    self.assertEqual(ds.system, "postgres")
    self.assertEqual(ds.workload, "tpch")
    np.testing.assert_array_equal(ds.indices("train"), np.arange(7))
    np.testing.assert_array_equal(ds.indices("val"), [7, 8])
    np.testing.assert_array_equal(ds.indices("test"), [9, 10, 11])
    with self.assertRaises(KeyError):
      ds.indices("validation")
    for i, length in enumerate(_LENGTHS):
      self.assertLen(ds.tokens(i), length)
    self.assertEqual(ds.window, sice_testing.BERT_WINDOW)

  def test_max_windows(self):
    # Window counts: _LENGTHS -> 1 1 1 2 2 3 3 4 1 2 5 1.
    self.assertEqual(data.max_windows(_dataset()), 5)
    long = data.WindowSpec(2048, 1638, 0, data.sequence_buckets(2048))
    self.assertEqual(data.max_windows(_dataset(window=long)), 1)

  def test_derived_labels(self):
    ds = _dataset()
    self.assertEqual(ds.norm_labels.dtype, np.float32)
    np.testing.assert_array_equal(
        ds.norm_labels, ds.normalizer.normalize(ds.labels).astype(np.float32)
    )
    rows = np.array([3, 0, 5])
    np.testing.assert_array_equal(
        ds.eval_labels_ms(rows),
        ds.normalizer.unnormalize(ds.norm_labels[rows]),
    )

  def test_eval_labels_use_the_clipped_label(self):
    fields = _synthetic_fields(_LENGTHS, _SPLIT)
    fields["normalizer"] = data.Normalizer(
        float(fields["labels"].min()), fields["normalizer"].max_cost
    )
    ds = data.SiceDataset(**fields)
    row = int(np.argmin(ds.labels))
    self.assertEqual(ds.norm_labels[row], np.float32(0.001))
    norm = ds.normalizer
    want = math.exp(
        float(np.float32(0.001)) * (norm.maxi - norm.mini) + norm.mini
    )
    self.assertAlmostEqual(ds.eval_labels_ms([row])[0], want - 0.001, places=9)
    self.assertGreater(ds.eval_labels_ms([row])[0], ds.labels[row])


class BatchTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ds = _dataset()

  def _check_batch(
      self,
      batch,
      rows,
      batch_size,
      bucket=data.WINDOW_BUCKET,
      *,
      pad_row=None,
      update_size=None,
      ds=None,
  ):
    """Checks layout, dtypes and contents of a batch built from `rows`.

    The real rows' windows come first, row by row in window order, then
    padding windows up to the smallest multiple of `bucket` (at least one
    bucket); padding rows copy `pad_row` and own no window. Every window is
    padded with the dataset's pad id to T, the first of its sequence buckets
    that holds the batch's longest window (the first without windows).

    Args:
      batch: The batch.
      rows: Its real rows, in order (possibly none).
      batch_size: B.
      bucket: The window bucket the batch was built with.
      pad_row: The row padding rows copy (default: the first real row).
      update_size: Rows of the batch's update, which sets every row slot's
        loss denominator share 1 / update_size (default: `batch_size`).
      ds: The batch's dataset (default: `self.ds`).
    """
    self.assertEqual(set(batch), set(data.BATCH_KEYS))
    ds = self.ds if ds is None else ds
    n_real = len(rows)
    windows, owners = [], []
    for b, row in enumerate(rows):
      for window in data.split_windows(
          ds.tokens(row), ds.window.length, ds.window.stride
      ):
        windows.append(window)
        owners.append(b)
    slots = bucket * max(1, math.ceil(len(windows) / bucket))
    longest = max((len(window) for window in windows), default=0)
    seq_len = next(t for t in ds.window.buckets if t >= longest)
    pad_row = rows[0] if pad_row is None else pad_row
    padded = list(rows) + [pad_row] * (batch_size - n_real)
    shapes = {
        "input_ids": ((slots, seq_len), np.int32),
        "attention_mask": ((slots, seq_len), np.int32),
        "window_owner": ((slots,), np.int32),
        "window_valid": ((slots,), np.bool_),
        "canon_x": ((batch_size, _K, _FLAT), np.float32),
        "canon_mask": ((batch_size, _K, _MASK), np.float32),
        "canon_counts": ((batch_size, 4), np.float32),
        "canon_num_clauses": ((batch_size,), np.int32),
        "labels": ((batch_size,), np.float32),
        "weights": ((batch_size,), np.float32),
        "loss_denominator": ((batch_size,), np.float32),
    }
    for key, (shape, dtype) in shapes.items():
      self.assertEqual(batch[key].shape, shape, msg=key)
      self.assertEqual(batch[key].dtype, dtype, msg=key)
    for i in range(slots):
      ids = batch["input_ids"][i]
      mask = batch["attention_mask"][i]
      if i < len(windows):
        n = len(windows[i])
        self.assertTrue(batch["window_valid"][i])
        self.assertEqual(batch["window_owner"][i], owners[i])
        np.testing.assert_array_equal(ids[:n], windows[i])
        np.testing.assert_array_equal(mask[:n], 1)
      else:
        # A padding window: all pad ids, mask 0, owner 0, invalid.
        n = 0
        self.assertFalse(batch["window_valid"][i])
        self.assertEqual(batch["window_owner"][i], 0)
      np.testing.assert_array_equal(ids[n:], ds.window.pad_id)
      np.testing.assert_array_equal(mask[n:], 0)
    # Every real row owns its windows; padding rows own none.
    np.testing.assert_array_equal(
        np.bincount(
            batch["window_owner"][batch["window_valid"]], minlength=batch_size
        ),
        [owners.count(b) for b in range(batch_size)],
    )
    for key in ("canon_x", "canon_mask", "canon_counts", "canon_num_clauses"):
      np.testing.assert_array_equal(batch[key], getattr(ds, key)[padded])
    np.testing.assert_array_equal(batch["labels"], ds.norm_labels[padded])
    np.testing.assert_array_equal(batch["weights"][n_real:], 0.0)
    self.assertTrue(np.all(batch["weights"][:n_real] > 0))
    np.testing.assert_array_equal(
        batch["loss_denominator"],
        np.float32(1.0 / (update_size or batch_size)),
    )

  def test_eval_batches_layout_and_padding(self):
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    batches = data.eval_batches(self.ds, rows, batch_size=4)
    self.assertIsInstance(batches, list)
    self.assertLen(batches, 3)
    for i, batch in enumerate(batches):
      chunk = rows[4 * i : 4 * i + 4]
      self._check_batch(batch, chunk, 4)
      np.testing.assert_allclose(
          batch["weights"][: len(chunk)], 1 / len(chunk), rtol=1e-7
      )
      self.assertAlmostEqual(float(batch["weights"].sum()), 1.0, places=6)
    # The last batch holds 2 real rows and 2 copies of its first row, which
    # own no window: 1 + 2 windows (rows 8, 9) in 64 slots.
    np.testing.assert_array_equal(batches[2]["weights"], [0.5, 0.5, 0, 0])
    np.testing.assert_array_equal(
        batches[2]["window_owner"][batches[2]["window_valid"]], [0, 1, 1]
    )

  def test_window_slots_follow_the_bucket(self):
    # Window counts: _LENGTHS -> 1 1 1 2 2 3 3 4 1 2 5 1.
    for rows, bucket, slots in (
        ([0, 1, 2, 11], 1, 4),
        ([0, 1, 2, 11], 3, 6),
        ([0, 1, 2, 11], 64, 64),
        ([0, 3, 4], 5, 5),
        ([0, 5], 2, 4),
        ([7, 1], 4, 8),
        ([10, 0], 4, 8),
        ([10, 7, 5, 6], 8, 16),
    ):
      batch = data.eval_batches(
          self.ds, np.array(rows), batch_size=4, window_bucket=bucket
      )[0]
      self.assertEqual(batch["input_ids"].shape[0], slots, msg=(rows, bucket))
      self._check_batch(batch, rows, 4, bucket)

  def test_batch_length_is_smallest_bucket(self):
    long = data.WindowSpec(2048, 1638, 0, data.sequence_buckets(2048))
    batch = data.eval_batches(
        _dataset((600, 100, 30), (0, 0, 0), window=long),
        np.arange(3),
        batch_size=3,
        window_bucket=4,
    )[0]
    self.assertEqual(batch["input_ids"].shape, (4, 1024))
    batch = data.eval_batches(
        _dataset((60, 10), (0, 0)), np.arange(2), batch_size=2, window_bucket=4
    )[0]
    self.assertEqual(batch["input_ids"].shape, (4, 512))

  def test_windows_padded_with_tokenizer_pad_id(self):
    spec = data.WindowSpec(2048, 1638, 151643, data.sequence_buckets(2048))
    b = data.eval_batches(
        _dataset((600, 100), (0, 0), window=spec),
        np.arange(2),
        batch_size=2,
        window_bucket=4,
    )[0]
    ids, mask = b["input_ids"], b["attention_mask"]
    self.assertTrue((ids[0, 600:] == 151643).all())
    self.assertTrue((ids[1, 100:] == 151643).all())
    self.assertTrue((ids[2:] == 151643).all())
    self.assertTrue(mask[0, :600].all())
    self.assertFalse(mask[0, 600:].any())
    self.assertFalse(mask[2:].any())
    self.assertTrue((ids[mask == 1] < 30000).all())

  def test_batches_follow_the_datasets_window(self):
    # Windows of 1024 tokens, stride 819, padded with id 7 to T 512 or 1024;
    # 2100 tokens are 3 windows: [0, 1024), [819, 1843) and [1638, 2100).
    window = data.WindowSpec(1024, 819, 7, data.sequence_buckets(1024))
    ds = _dataset((2100, 1024, 1025, 300, 40, 512), (0,) * 6, window=window)
    for rows, seq_len in (([0, 4], 1024), ([1, 2], 1024), ([3, 4, 5], 512)):
      batch = data.eval_batches(
          ds, np.array(rows), batch_size=3, window_bucket=2
      )[0]
      self.assertEqual(batch["input_ids"].shape[1], seq_len, msg=rows)
      self._check_batch(batch, rows, 3, 2, ds=ds)
    # A micro-batch without real rows: one bucket of padding windows, T 512.
    empty = data.update_batches(
        ds, np.array([3]), batch_size=6, micro_batch=3, window_bucket=2
    )[1]
    self.assertEqual(empty["input_ids"].shape, (2, 512))
    self._check_batch(empty, [], 3, 2, pad_row=3, update_size=6, ds=ds)

  def test_packing_does_not_depend_on_the_other_rows(self):
    # A row's windows in a packed batch equal its windows alone.
    rows = [10, 3, 7, 0]
    packed = data.eval_batches(
        self.ds, np.array(rows), batch_size=4, window_bucket=1
    )[0]
    for b, row in enumerate(rows):
      alone = data.eval_batches(
          self.ds, np.array([row]), batch_size=1, window_bucket=1
      )[0]
      mine = packed["window_owner"] == b
      for key in ("input_ids", "attention_mask"):
        np.testing.assert_array_equal(packed[key][mine], alone[key])
      np.testing.assert_array_equal(alone["window_owner"], 0)
      self.assertTrue(np.all(alone["window_valid"]))

  def test_eval_batches_cover_indices_once_in_order(self):
    rows = np.array([11, 3, 7, 0, 5, 9, 2])
    batches = data.eval_batches(self.ds, rows, batch_size=3)
    seen = []
    for batch in batches:
      n_real = int(np.count_nonzero(batch["weights"]))
      seen += _rows_of(self.ds, batch)[:n_real]
    self.assertEqual(seen, rows.tolist())
    # Re-iterable: a second pass sees the same batches.
    for first, second in zip(batches, list(iter(batches))):
      self.assertIs(first, second)

  def test_eval_batches_empty(self):
    self.assertEqual(
        data.eval_batches(self.ds, np.array([], np.int64), batch_size=4), []
    )

  def test_train_batches_epochs_and_weights(self):
    train = self.ds.indices("train")
    batches = list(
        data.train_batches(self.ds, train, batch_size=3, num_epochs=4, seed=5)
    )
    steps = data.steps_per_epoch(len(train), 3)
    self.assertLen(batches, 4 * steps)
    orders = []
    for epoch in range(4):
      want = train[np.random.default_rng([5, epoch]).permutation(len(train))]
      seen = []
      for batch in batches[epoch * steps : (epoch + 1) * steps]:
        n_real = int(np.count_nonzero(batch["weights"]))
        rows = _rows_of(self.ds, batch)[:n_real]
        self._check_batch(batch, rows, 3)
        np.testing.assert_allclose(
            batch["weights"][:n_real], 1 / n_real, rtol=1e-7
        )
        self.assertAlmostEqual(float(batch["weights"].sum()), 1.0, places=6)
        seen += rows
      self.assertEqual(seen, want.tolist())
      self.assertCountEqual(seen, train.tolist())
      orders.append(seen)
    # Every epoch reshuffles.
    self.assertGreater(len({tuple(o) for o in orders}), 1)

  def test_train_batches_deterministic(self):
    train = self.ds.indices("train")

    def run(seed):
      return list(
          data.train_batches(
              self.ds, train, batch_size=4, num_epochs=2, seed=seed
          )
      )

    first, second = run(7), run(7)
    self.assertEqual(len(first), len(second))
    for a, b in zip(first, second):
      for key in data.BATCH_KEYS:
        np.testing.assert_array_equal(a[key], b[key])
    other = run(8)
    self.assertNotEqual(
        _rows_of(self.ds, first[0]) + _rows_of(self.ds, first[1]),
        _rows_of(self.ds, other[0]) + _rows_of(self.ds, other[1]),
    )

  def test_seeds_do_not_share_epoch_orders(self):
    # With default_rng(seed + epoch), seed s + 1 would replay the orders of
    # seed s shifted by one epoch; default_rng([seed, epoch]) does not.
    ds = _dataset([20 + i for i in range(44)], [0] * 40 + [1] * 4)
    train = ds.indices("train")

    def orders(seed):
      batches = data.train_batches(
          ds, train, batch_size=40, num_epochs=3, seed=seed
      )
      return [_rows_of(ds, b) for b in batches]

    first, second = orders(7), orders(8)
    for epoch in range(3):
      want = train[np.random.default_rng([7, epoch]).permutation(40)]
      self.assertEqual(first[epoch], want.tolist())
    for e1 in range(3):
      for e2 in range(3):
        self.assertNotEqual(first[e1], second[e2], msg=(e1, e2))

  def test_train_batches_window_bucket(self):
    train = self.ds.indices("train")
    for bucket in (1, 3, 64):
      batches = data.train_batches(
          self.ds,
          train,
          batch_size=3,
          num_epochs=2,
          seed=1,
          window_bucket=bucket,
      )
      for batch in batches:
        n_real = int(np.count_nonzero(batch["weights"]))
        self._check_batch(batch, _rows_of(self.ds, batch)[:n_real], 3, bucket)

  @parameterized.parameters(None, 1, 4, 8)
  def test_accumulation_matches_reference_tpch(self, micro_batch):
    # TPC-H's layout (1474 = 61 * 24 + 10 rows) on 3 * 24 + 10 rows:
    # micro-batch 4 x 6 accumulation steps, the last cycle (4, 4, 2); each
    # update is yielded as 24 / micro_batch micro-batches.
    rng = np.random.default_rng(0)
    n_train = 82
    lengths = rng.integers(2, 700, n_train + 4)
    ds = _dataset(lengths, [0] * n_train + [1] * 4)
    train = ds.indices("train")
    seed = 42
    k = 24 // (micro_batch or 24)
    batches = list(
        data.train_batches(
            ds,
            train,
            batch_size=24,
            num_epochs=1,
            seed=seed,
            accumulation=(4, 6),
            micro_batch=micro_batch,
        )
    )
    order = train[np.random.default_rng([seed, 0]).permutation(n_train)]
    want = _reference_step_weights(order.tolist(), 4, 6)
    self.assertLen(want, 4)
    self.assertLen(batches, 4 * k)
    for update, step in enumerate(want):
      rows, weights = [], []
      for batch in batches[update * k : (update + 1) * k]:
        n_real = int(np.count_nonzero(batch["weights"]))
        rows += _rows_of(ds, batch)[:n_real]
        weights += batch["weights"][:n_real].tolist()
        np.testing.assert_array_equal(
            batch["loss_denominator"], np.float32(1 / 24)
        )
      self.assertEqual(rows, list(step))
      np.testing.assert_allclose(weights, list(step.values()), rtol=1e-7)
    # The short final cycle (4, 4, 2) and its 14 padding rows.
    final = np.concatenate([b["weights"] for b in batches[-k:]])
    np.testing.assert_allclose(
        final, [1 / 24] * 8 + [1 / 12] * 2 + [0] * 14, rtol=1e-7
    )
    self.assertAlmostEqual(float(final.sum()), 0.5, places=6)
    for batch in batches[:-k]:
      np.testing.assert_allclose(batch["weights"], 1 / 24, rtol=1e-7)
    if micro_batch == 4:
      # The physical micro-batches are the reference's micro-batches.
      self.assertEqual(
          [int(np.count_nonzero(b["weights"])) for b in batches[-k:]],
          [4, 4, 2, 0, 0, 0],
      )

  @parameterized.parameters(1, 2, 3, 6)
  def test_update_batches_split_an_update(self, micro_batch):
    # Window counts: _LENGTHS -> 1 1 1 2 2 3 3 4 1 2 5 1.
    for rows, accumulation in (
        ([4, 0, 6, 2, 5, 1], None),
        ([3, 6, 0, 5, 1, 4], (2, 3)),
        ([5, 3], None),
        ([2, 6, 3], (2, 3)),
        ([7], (3, 2)),
    ):
      batches = data.update_batches(
          self.ds,
          np.array(rows),
          batch_size=6,
          accumulation=accumulation,
          micro_batch=micro_batch,
          window_bucket=4,
      )
      self.assertLen(batches, 6 // micro_batch)
      if accumulation is None:
        want = [1 / len(rows)] * len(rows)
      else:
        want = data.accumulation_weights(len(rows), *accumulation)
      seen, weights = [], []
      for j, batch in enumerate(batches):
        mine = rows[j * micro_batch : (j + 1) * micro_batch]
        self._check_batch(
            batch,
            mine,
            micro_batch,
            4,
            pad_row=mine[0] if mine else rows[0],
            update_size=6,
        )
        if not mine:
          # A micro-batch without real rows: weight 0 and one bucket of
          # padding windows.
          np.testing.assert_array_equal(batch["weights"], 0.0)
          self.assertFalse(np.any(batch["window_valid"]))
          self.assertEqual(batch["input_ids"].shape[0], 4)
        seen += mine
        weights += batch["weights"][: len(mine)].tolist()
      self.assertEqual(seen, rows)
      np.testing.assert_allclose(weights, want, rtol=1e-7)
      # The denominator shares of the update sum to 1.
      self.assertAlmostEqual(
          sum(
              float(np.sum(b["loss_denominator"], dtype=np.float64))
              for b in batches
          ),
          1.0,
          places=6,
      )

  def test_update_batches_default_is_one_batch(self):
    rows = np.array([4, 0, 6])
    batches = data.update_batches(self.ds, rows, batch_size=5)
    self.assertLen(batches, 1)
    batch = batches[0]
    self._check_batch(batch, rows.tolist(), 5)
    np.testing.assert_allclose(batch["weights"], [1 / 3] * 3 + [0, 0])

  @parameterized.parameters(
      (None, 1),
      (None, 2),
      ((2, 3), 3),
      ((3, 2), 6),
      ((6, 1), None),
  )
  def test_train_batches_yield_each_updates_micro_batches(
      self, accumulation, micro_batch
  ):
    # 7 training rows: per epoch, an update of 6 rows and one of 1 row.
    train = self.ds.indices("train")
    k = 6 // (micro_batch or 6)
    batches = list(
        data.train_batches(
            self.ds,
            train,
            batch_size=6,
            num_epochs=2,
            seed=3,
            accumulation=accumulation,
            micro_batch=micro_batch,
            window_bucket=4,
        )
    )
    self.assertLen(batches, 2 * data.steps_per_epoch(len(train), 6) * k)
    for epoch in range(2):
      order = train[np.random.default_rng([3, epoch]).permutation(len(train))]
      for update, rows in enumerate((order[:6], order[6:])):
        start = (2 * epoch + update) * k
        want = data.update_batches(
            self.ds,
            rows,
            batch_size=6,
            accumulation=accumulation,
            micro_batch=micro_batch,
            window_bucket=4,
        )
        self.assertLen(want, k)
        for got, expected in zip(batches[start : start + k], want):
          for key in data.BATCH_KEYS:
            np.testing.assert_array_equal(got[key], expected[key], key)


if __name__ == "__main__":
  absltest.main()
