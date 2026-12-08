# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Hand-off from the GPU path's prepared datasets to a `data.SiceDataset`.

Under `--backend tpu`, `train.py` runs the GPU path's own data preparation
(`utilsTrain.load_data`, which calls `utilsLLM.get_llm_price_ds_from_csv`)
with a `PredictorStub` in place of the 4-bit backbone. `dataset_from_reference`
then converts the three `LLMPriceDataset`s it returns, in the same process:

* Rows: the training, then validation, then test items, each dataset in its
  own order (the GPU path's split ids).
* Tokens: `tokenizer.encode(text, add_special_tokens=True)` of each plan text,
  the call of `QueryPlanPredictor.forward_per_window`, as int32 (vocabularies
  outgrow uint16).
* Windows: `window_spec` of the tokenizer, whose length `load_tokenizer` sets
  by the window rule of `model_family`; `data.py` cuts and pads them.
* Canon inputs: the items' padded clause features, masks and first-clause
  counts in float32, as the GPU path's collate function casts them; the
  Canon dimensions are the ones data preparation sets on `argsP`.
* Labels: the GPU path's, raw: each plan's run time (`LABEL_UNITS`), or
  under `--card` its output cardinality in rows (`CARD_UNIT`). The datasets
  hold only the clipped normalised labels, so the plan files are read again
  with the GPU path's reader and the run's arguments (`--max_queries` keeps
  the same first plans). The GPU path pairs a file's plans by position with
  the queries of the file's SQL file and keeps the shorter list
  (`_aligned_rows`); those rows are split with its split function, and a
  separate training file's training rows are then subsampled as
  `--train_ratio` subsamples them (`_train_ratio_rows`). The splits must have
  the datasets' sizes, the rows found must be the datasets', and the labels
  must give the datasets' labels.
* Normaliser: the minimum and maximum label of `ds_info`, whose scale is the
  GPU path's (`cost_norm`, or `card_norm` under `--card`; `_label_scale`).

Only the `--backend tpu` branch of `train.py` imports this module: it
imports the GPU path's `utilsLLM` (torch, transformers, peft, bitsandbytes)
and `sice_lib`, and JAX through `loader`.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

import model_family
import numpy as np
import sice_lib
from sklearn import model_selection
import transformers
import utilsLLM
import utilsTrain

from sice_tpu import data
from sice_tpu import families
from sice_tpu import loader

# The family loaders that read a checkpoint through Tunix's safetensors
# loader (`decoder.load_pretrained`: qwen2 and llama), which reads no other
# weight format (`families.Family.loader`).
_SAFETENSORS_ONLY_LOADERS = ("sice_tpu.decoder:load_pretrained",)
# Unit of the raw run times per system (`utilsLLM._find_actual_total_time`).
LABEL_UNITS = {"postgres": "ms", "duckdb": "ns", "spark": "ms"}
# Unit of the raw cardinalities of `--card` (`utilsLLM._find_actual_rows`):
# the rows a plan's root returns, on every system.
CARD_UNIT = "rows"
# The configuration fields that give a backbone's output width, in the order
# of the GPU path's `QueryPlanPredictor._infer_hidden_dim`
# (utilsLLM.py:273-292): OPT's projection first.
_WIDTH_FIELDS = (
    "word_embed_proj_dim", "hidden_size", "d_model", "n_embd", "model_dim",
    "hidden_dim", "embed_dim", "transformer_dim",
)  # fmt: skip
# Positions in the tuple `utilsTrain.load_data` returns (utilsTrain.py:834).
_DS_INFO = 0
_VAL_COSTS = 6
_TEST_COSTS = 9
_DATASETS = {"train": 10, "val": 11, "test": 12}
# The fields of a dataset item under `--canon_or`
# (`utilsLLM.LLMPriceDataset.__getitem__`).
_ITEM_FIELDS = (
    "text", "features", "mask", "n_join_col", "n_fanout", "n_table",
    "n_filter_col", "num_clauses", "label",
)  # fmt: skip
# Largest difference between a training item's label and its re-read run
# time, normalised. Both are float64; the GPU path takes the logarithm of
# one run time at a time, `data.Normalizer` of the whole array.
_LABEL_ATOL = 1e-12


class PredictorStub:
  """The `QueryPlanPredictor` attributes that data preparation reads.

  `utilsLLM.read_json_and_clean` reads `tokenizer` (to measure plan lengths)
  and `model_name`; `get_llm_price_ds_from_csv` reads `hidden_dim`. The TPU
  backend needs no PyTorch backbone, so `train.py` passes this stub to
  `utilsTrain.load_data` instead of the 4-bit predictor it builds for the GPU
  path (`train.py:274-289`). `is_causal_decoder` says whether the backbone is
  a causal decoder, as the GPU path's predictor does.
  """

  def __init__(
      self,
      model_name: str,
      tokenizer: Any,
      hidden_dim: int,
      is_causal_decoder: bool = False,
  ):
    self.model_name = model_name
    self.tokenizer = tokenizer
    self.hidden_dim = hidden_dim
    self.is_causal_decoder = is_causal_decoder


def load_tokenizer(model_name: str) -> transformers.PreTrainedTokenizerBase:
  """Loads the backbone's tokenizer, its length set by the window rule.

  `QueryPlanPredictor._load_tokenizer` (utilsLLM.py:203-228) loads it as the
  GPU path does: a tokenizer without a pad token pads with its EOS token.
  Its `model_max_length` becomes the window length of
  `model_family.window_length`: the smaller of its own limit (BERT-2's
  reports 1e30, no limit) and the positions the model can use, 512 when
  neither limits. For every encoder checked, that is the length the GPU
  path's model loaders give it (`model_family.gpu_window_length`). It pads
  on the right (`padding_side`), as `data.py` pads windows.

  Args:
    model_name: Hugging Face id or local directory of the backbone.

  Returns:
    The tokenizer.
  """
  # The method reads only `model_name`, so no predictor is needed.
  tokenizer = utilsLLM.QueryPlanPredictor._load_tokenizer(None, model_name)
  config = transformers.AutoConfig.from_pretrained(
      model_name, trust_remote_code=True
  )
  tokenizer.model_max_length = model_family.window_length(
      tokenizer.model_max_length, config
  )
  tokenizer.padding_side = "right"
  return tokenizer


def window_spec(tokenizer: Any) -> data.WindowSpec:
  """The windows of the plans that a `load_tokenizer` tokenizer encodes.

  Windows of `tokenizer.model_max_length` tokens, `model_family.window_stride`
  apart (the GPU path's stride ratio), padded with the tokenizer's pad id to
  the sequence buckets of `data.sequence_buckets`.

  Args:
    tokenizer: The backbone's tokenizer (`load_tokenizer`).

  Returns:
    The windows.

  Raises:
    ValueError: If the tokenizer has no pad token (nor an EOS token, which
      `load_tokenizer` would pad with).
  """
  if tokenizer.pad_token_id is None:
    raise ValueError(
        "The backbone's tokenizer has no pad token and no EOS token to pad"
        " with, and the TPU backend pads windows with the tokenizer's pad id."
    )
  length = int(tokenizer.model_max_length)
  return data.WindowSpec(
      length=length,
      stride=model_family.window_stride(length),
      pad_id=int(tokenizer.pad_token_id),
      buckets=data.sequence_buckets(length),
  )


def output_width(config: Any) -> int:
  """The width of a backbone's output, as the GPU path infers it.

  Args:
    config: The backbone's Hugging Face configuration.

  Returns:
    The first positive integer among the configuration's `_WIDTH_FIELDS`
    (fields it does not have are skipped): OPT's `word_embed_proj_dim`, then
    `hidden_size` and the other names of the model width.

  Raises:
    ValueError: If none of them is a positive integer.
  """
  for field in _WIDTH_FIELDS:
    try:
      width = int(getattr(config, field))
    except (AttributeError, TypeError, ValueError):
      continue
    if width > 0:
      return width
  raise ValueError(
      f"The {getattr(config, 'model_type', None)!r} configuration names its"
      f" output width in none of {', '.join(_WIDTH_FIELDS)}."
  )


def predictor_stub(model_name: str) -> PredictorStub:
  """The `PredictorStub` of a backbone, as `train.py --backend tpu` builds it.

  `train.py` builds it before data preparation, so a backbone that the TPU
  backend does not implement, or a checkpoint it cannot load, stops the run
  before any data is read. `loader.resolve` looks the weight files up here,
  downloading a Hub checkpoint's, and the later lookups
  (`run._with_shard_weights`, `trainer.build_model`) read them from the
  cache.

  Args:
    model_name: Hugging Face id or local directory of the backbone.

  Returns:
    The stub, with the backbone's tokenizer (`load_tokenizer`), its output
    width (`output_width`) and whether its family is a causal decoder.

  Raises:
    ValueError: If the TPU backend implements no family of the backbone's
      `model_type` (`families.family_for`), or if the checkpoint of a family
      loaded through Tunix's safetensors loader (qwen2, llama) has no
      safetensors weights.
    FileNotFoundError: From `loader.resolve`: the checkpoint has none of the
      weight files it reads, or an index lists a missing shard.
  """
  config = transformers.AutoConfig.from_pretrained(model_name)
  family = families.family_for(config.model_type, model_name)
  files = loader.resolve(model_name)
  if (
      family.loader in _SAFETENSORS_ONLY_LOADERS
      and files.format != "safetensors"
  ):
    raise ValueError(
        f"--backend tpu loads {family.name} checkpoints from safetensors"
        f" only, and {model_name} has {os.path.basename(files.paths[0])}."
    )
  tokenizer = load_tokenizer(model_name)
  return PredictorStub(
      model_name,
      tokenizer,
      output_width(config),
      is_causal_decoder=family.causal,
  )


def dataset_from_reference(
    load_data_result: Sequence[Any],
    argsP: Any,
    tokenizer: Any,
    *,
    system: str,
    workload: str,
) -> data.SiceDataset:
  """Converts the GPU path's prepared datasets into a `data.SiceDataset`.

  Call it after `utilsTrain.load_data`, from the same working directory:
  the plan files are read again from `argsP`'s data paths.

  Args:
    load_data_result: The tuple `utilsTrain.load_data` returns: `ds_info`
      (item 0), the raw validation and test labels (items 6 and 9) and
      the training, validation and test `LLMPriceDataset`s (items 10-12),
      whose items are `--canon_or`'s 9-tuples (`_ITEM_FIELDS`).
    argsP: The `train.py` arguments after data preparation, which set the
      Canon dimensions `price_max_n_{join_col,fanout,table,filter_col}`.
    tokenizer: The backbone's tokenizer (`load_tokenizer`).
    system: Database system, e.g. "postgres".
    workload: Test workload, e.g. "tpch".

  Returns:
    The rows of the three datasets, in order, in the tokenizer's windows
    (`window_spec`), with the run's labels: run times, or cardinalities under
    `--card` (`_label_scale`).

  Raises:
    ValueError: If
      * the tokenizer has no pad id (`window_spec`);
      * the label scale is not the minimum-maximum scale of `ds_info`;
      * an item is not a 9-tuple (the GPU path ran without `--canon_or`);
      * the Canon dimensions on `argsP` do not describe the padded features;
      * a plan file read again and split as the GPU path splits it does not
        give the sizes of the datasets split from it (`_raw_labels`);
      * a split's file rows are not the dataset's rows;
      * the validation or test labels differ from the GPU path's;
      * or the training labels, normalised, differ from the training items'
        labels by more than 1e-12.
  """
  window = window_spec(tokenizer)
  ds_info = load_data_result[_DS_INFO]
  normalizer, scale, unit = _label_scale(ds_info, argsP, system)
  if (normalizer.mini, normalizer.maxi) != (scale.mini, scale.maxi):
    if argsP.card:
      name, cause = "card_norm", ""
    else:
      # The pin replaces cost_norm only (utilsLLM.prepare_ds_info_norm).
      name = "cost_norm"
      cause = (
          "; a scale pinned with SICE_LABEL_SCALE_MINI/MAXI is not supported"
      )
    raise ValueError(
        f"The GPU path's label scale {name} (mini={scale.mini},"
        f" maxi={scale.maxi}) is not the one of its {_label_name(argsP)}"
        f" ({normalizer.mini}, {normalizer.maxi}){cause}."
    )
  items = {}
  for split, position in _DATASETS.items():
    dataset = load_data_result[position]
    items[split] = [dataset[i] for i in range(len(dataset))]
    for item in items[split]:
      if len(item) != len(_ITEM_FIELDS):
        raise ValueError(
            f"The GPU path's {split} dataset has items of {len(item)}"
            " fields, and the hand-off reads the --canon_or items"
            f" ({', '.join(_ITEM_FIELDS)})."
        )
  canon_arrays = _canon_arrays(
      [item for rows in items.values() for item in rows]
  )
  canon_dims = _canon_dims(argsP, canon_arrays)
  texts = {split: [item[0] for item in rows] for split, rows in items.items()}
  labels = _raw_labels(load_data_result, argsP, tokenizer, texts)
  _check_training_labels(
      normalizer,
      labels[: len(items["train"])],
      items["train"],
      name=_label_name(argsP),
  )
  token_ids, token_offsets = _token_arrays(
      tokenizer, [text for rows in texts.values() for text in rows]
  )
  return data.SiceDataset(
      token_ids=token_ids,
      token_offsets=token_offsets,
      window=window,
      labels=labels,
      **canon_arrays,
      split=np.concatenate([
          np.full(len(rows), data.SPLITS[split], np.int8)
          for split, rows in items.items()
      ]),
      canon_dims=canon_dims,
      normalizer=normalizer,
      meta={
          "system": system,
          "workload": workload,
          "labels_unit": unit,
      },
  )


def _label_scale(
    ds_info: Any, argsP: Any, system: str
) -> tuple[data.Normalizer, Any, str]:
  """The run's label normaliser, the GPU path's label scale and their unit.

  The GPU path normalises run times with `ds_info.cost_norm` and, under
  `--card`, cardinalities with `ds_info.card_norm` (utilsLLM.py:5045-5052),
  both fitted on the range of the labels it read (`prepare_ds_info_norm`).

  Args:
    ds_info: The GPU path's `DatasetInfo` after data preparation.
    argsP: The `train.py` arguments.
    system: Database system, e.g. "postgres".

  Returns:
    `(normaliser, scale, unit)`: under `--card`, the normaliser of the
    smallest and largest cardinality of `ds_info`, its `card_norm` and
    `CARD_UNIT`; otherwise the normaliser of its smallest and largest run
    time, its `cost_norm` and the system's unit (`LABEL_UNITS`).
  """
  if argsP.card:
    return (
        data.Normalizer(float(ds_info.min_card), float(ds_info.max_card)),
        ds_info.card_norm,
        CARD_UNIT,
    )
  return (
      data.Normalizer(float(ds_info.min_cost), float(ds_info.max_cost)),
      ds_info.cost_norm,
      LABEL_UNITS[system],
  )


def _label_name(argsP: Any) -> str:
  """What the labels are, in messages: cardinalities under `--card`."""
  return "cardinalities" if argsP.card else "run times"


def _raw_labels(
    load_data_result: Sequence[Any],
    argsP: Any,
    tokenizer: Any,
    texts: dict[str, list[str]],
) -> np.ndarray:
  """The raw labels of the datasets' rows, in order.

  The labels are the ones `read_json_and_clean` returns: run times, or under
  `--card` cardinalities. As `get_llm_price_ds_from_csv` does, one plan file
  is split into training, validation and test rows
  (`utilsLLM.train_val_test`) and never subsampled. Otherwise the training
  file is split into training and validation rows (`utilsLLM.train_val`, at
  the file's own length), of which `--train_ratio` then keeps its subsample
  of the training rows (`_train_ratio_rows`; utilsLLM.py:4954 and
  4999-5017), and the test file is used whole. The rows split are the ones
  the GPU path keeps of a file after pairing its plans with the queries of
  its SQL file (`_aligned_rows`): the test role's SQL file for the one file
  and the test file, the training role's for the training file. The files
  are read again with `read_json_and_clean` and the run's arguments, so
  `--max_queries` keeps the same first plans. The one file and the test file
  must give as many rows as their datasets hold, the training file's split
  must give the training and validation datasets' sizes, the rows of each
  split must be the dataset's texts in order, and the validation and test
  labels must be the ones `load_data` returns.

  Args:
    load_data_result: The tuple `utilsTrain.load_data` returns.
    argsP: The `train.py` arguments.
    tokenizer: The backbone's tokenizer (the reader measures plan lengths).
    texts: Each dataset's plan texts ("train", "val" and "test").

  Returns:
    float64 labels, training, then validation, then test rows.

  Raises:
    ValueError: If a file, split as the GPU path splits it, does not give
      the sizes of the datasets split from it, a split's file rows are not
      the dataset's rows, or the validation or test labels differ from the
      GPU path's.
  """
  train_paths, test_path, dat_dict = utilsTrain.prepare_paths(argsP)
  one_file = train_paths == [test_path]
  # Each plan file, whether its plans pair with the training role's SQL file,
  # and the datasets split from it, as the row-count message names them.
  if one_file:
    files = [(
        test_path,
        False,
        ("train", "val", "test"),
        "training, validation and test datasets hold",
    )]
  else:
    files = [
        (
            train_paths[0],
            True,
            ("train", "val"),
            "training and validation datasets hold",
        ),
        (test_path, False, ("test",), "test dataset holds"),
    ]
  predictor = PredictorStub(argsP.model_name, tokenizer, argsP.embed_size)
  labels = {}
  for path, training, splits, datasets in files:
    # The reader widens the label ranges of the `DatasetInfo` it is given:
    # `prepare_paths` returns a new one, so the GPU path's `ds_info` stays.
    file_texts, file_labels = utilsLLM.read_json_and_clean(
        predictor, dat_dict["ds_info"], path, argsP
    )[:2]
    n_rows = _aligned_rows(
        len(file_texts),
        argsP,
        workload=argsP.workloads_train[0] if training else argsP.workload_test,
        training=training,
    )
    held = [len(texts[split]) for split in splits]
    if training:
      # Split at the file's aligned length, then subsample the training ids:
      # the GPU path's order (utilsLLM.py:4954, 4999-5017). For TPC-DS,
      # train_val's template split keeps 810 of 900 rows.
      train_ids, val_ids = utilsLLM.train_val(n_rows, argsP)
      kept = _train_ratio_rows(len(train_ids), argsP.train_ratio)
      ids = [[train_ids[i] for i in kept], val_ids]
      sizes = [len(split_ids) for split_ids in ids]
      if sizes != held:
        raise ValueError(
            f"{path} gives {n_rows} rows paired with its SQL file's queries,"
            " which the GPU path's split and --train_ratio"
            f" {argsP.train_ratio} make {sizes[0]} training and {sizes[1]}"
            f" validation rows, but its {datasets} {held[0]} and {held[1]}."
        )
    else:
      # Every aligned row is in one of the file's datasets.
      if n_rows != sum(held):
        raise ValueError(
            f"{path} gives {n_rows} rows paired with its SQL file's queries,"
            f" but the GPU path's {datasets} {sum(held)}."
        )
      if one_file:
        ids = utilsLLM.train_val_test(n_rows, argsP)
      else:
        ids = [range(n_rows)]
    for split, split_ids in zip(splits, ids, strict=True):
      if [file_texts[i] for i in split_ids] != texts[split]:
        raise ValueError(
            f"The {split} rows of {path} are not the rows of the GPU path's"
            f" {split} dataset."
        )
      labels[split] = np.asarray(
          [file_labels[i] for i in split_ids], np.float64
      )
  for split, position in (("val", _VAL_COSTS), ("test", _TEST_COSTS)):
    if labels[split].tolist() != [float(c) for c in load_data_result[position]]:
      raise ValueError(
          f"The {split} {_label_name(argsP)} differ from the GPU path's."
      )
  return np.concatenate([labels[split] for split in _DATASETS])


def _aligned_rows(
    n_read: int, argsP: Any, *, workload: str, training: bool
) -> int:
  """The rows of a plan file that the GPU path keeps after pairing them.

  `get_llm_price_ds_from_csv` pairs a file's plans by position with the
  queries of the SQL file that `sice_lib.get_sql_file_for_workload` names
  for the file's role (utilsLLM.py:4630-4642 and 4850-4886), and cuts both
  lists to the shorter one. Under `--card` the test role's SQL file holds its
  workload's card queries; the training role's is the same under both
  labels.

  Args:
    n_read: The plans `read_json_and_clean` read from the file.
    argsP: The `train.py` arguments.
    workload: The workload of the file's role: the training workload for the
      training file, the test workload for the test file or the one file.
    training: Whether the file holds the training plans of a run with a
      separate test file.

  Returns:
    `min(n_read, the number of queries in the role's SQL file)`.
  """
  sql_file = sice_lib.get_sql_file_for_workload(
      workload, card=argsP.card, for_training=training
  )
  return min(n_read, len(sice_lib.extract_raw_sql(sql_file)))


def _train_ratio_rows(n_train: int, train_ratio: float) -> list[int]:
  """The positions of the training rows that `--train_ratio` keeps.

  `get_llm_price_ds_from_csv` subsamples the training rows of a separate
  training file, after the split, for a ratio in (0, 1)
  (utilsLLM.py:4999-5017); every other ratio keeps every row.

  Args:
    n_train: The number of training rows.
    train_ratio: `--train_ratio`.

  Returns:
    For 0 < `train_ratio` < 1, `train_test_split(list(range(n_train)),
    train_size=train_ratio, random_state=42)[0]`, in that order, as the GPU
    path draws it; otherwise `list(range(n_train))`.
  """
  if 0 < train_ratio < 1:
    return model_selection.train_test_split(
        list(range(n_train)), train_size=train_ratio, random_state=42
    )[0]
  return list(range(n_train))


def _check_training_labels(
    normalizer: data.Normalizer,
    raw_labels: np.ndarray,
    items: Sequence[tuple[Any, ...]],
    *,
    name: str,
) -> None:
  """Checks the training rows' raw labels against the training dataset's.

  `load_data` returns no raw training labels, so the ones read again must,
  normalised, give the training items' labels.

  Args:
    normalizer: The run's label normaliser.
    raw_labels: The training rows' raw labels (`_raw_labels`).
    items: The training dataset's items; the label is the last field.
    name: What the raw labels are, for the message ("run times").

  Raises:
    ValueError: If a normalised raw label differs from its item's label by
      more than `_LABEL_ATOL`.
  """
  labels = np.asarray([item[-1] for item in items], np.float64)
  error = np.abs(normalizer.normalize(raw_labels) - labels)
  if not np.all(error <= _LABEL_ATOL):
    raise ValueError(
        f"The training {name} differ from the GPU path's: normalised, they"
        f" are up to {np.max(error):.3g} from the training dataset's labels"
        f" (tolerance {_LABEL_ATOL:g})."
    )


def _canon_arrays(items: Sequence[tuple[Any, ...]]) -> dict[str, np.ndarray]:
  """The Canon inputs of dataset items, as `data.SiceDataset` fields.

  An item is `(text, price_feat [K, flat], pad_mask [K, 1 + J + F + T + C],
  n_join_col, n_fanout, n_table, n_filter_col, num_clauses, y_norm)`. The
  features, masks and counts become float32 as in the GPU path's collate
  function (`train.py:llm_price_or_collate`).

  Args:
    items: The items, in row order.

  Returns:
    `canon_x`, `canon_mask`, `canon_counts` (the first clause's n_join_col,
    n_fanout, n_table and n_filter_col) and `canon_num_clauses` (int32).
  """
  _, features, masks, njc, nfo, ntb, nfc, num_clauses, _ = zip(*items)
  return {
      "canon_x": np.stack(features, dtype=np.float32),
      "canon_mask": np.stack(masks, dtype=np.float32),
      "canon_counts": np.stack([njc, nfo, ntb, nfc], axis=1, dtype=np.float32),
      "canon_num_clauses": np.asarray(num_clauses, np.int32),
  }


def _canon_dims(
    argsP: Any,
    canon_arrays: dict[str, np.ndarray],
) -> tuple[int, int, int, int, int]:
  """(K, J, F, T, C): K of the padded features, J, F, T, C from `argsP`.

  Data preparation sets J, F, T and C on `argsP` for the model
  (utilsLLM.py:4941-4945), which slices the clause rows with them.

  Args:
    argsP: The `train.py` arguments after data preparation.
    canon_arrays: The `_canon_arrays` output.

  Returns:
    The Canon dimensions.

  Raises:
    ValueError: If J, F, T and C do not give the clause row and mask widths.
  """
  counts = tuple(
      int(getattr(argsP, f"price_max_n_{name}"))
      for name in ("join_col", "fanout", "table", "filter_col")
  )
  _, k, flat = canon_arrays["canon_x"].shape
  mask_len = canon_arrays["canon_mask"].shape[2]
  expected_flat = sum(w * n for w, n in zip(data.CANON_TOKEN_WIDTHS, counts))
  if (flat, mask_len) != (expected_flat, 1 + sum(counts)):
    raise ValueError(
        f"The Canon dimensions (J, F, T, C) = {counts} on argsP give clause"
        f" rows of {expected_flat} and masks of {1 + sum(counts)}, the padded"
        f" features have {flat} and {mask_len}."
    )
  return (k, *counts)


def _token_arrays(
    tokenizer: Any, texts: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
  """The plans' token ids, concatenated, and the row offsets.

  `tokenizer.encode(text, add_special_tokens=True)` is the call of
  `QueryPlanPredictor.forward_per_window` (utilsLLM.py:1733).

  Args:
    tokenizer: The backbone's tokenizer.
    texts: Plan texts, in row order.

  Returns:
    int32 `token_ids` and int64 `token_offsets` [N + 1].
  """
  rows = [
      np.asarray(tokenizer.encode(text, add_special_tokens=True), np.int32)
      for text in texts
  ]
  offsets = np.zeros(len(rows) + 1, np.int64)
  offsets[1:] = np.cumsum([len(row) for row in rows])
  return np.concatenate(rows), offsets
