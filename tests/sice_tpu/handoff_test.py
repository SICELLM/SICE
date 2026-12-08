# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the hand-off from the GPU path's datasets (`handoff.py`).

Most run the GPU path's data preparation for postgres/tpch (the
`tpch_reference` fixture), so they need `queryPlans/tpch`. The tests of
`--card`, `--train_ratio` and `--max_queries` also run it for job, on copies of
the first rows of `queryPlans/imdb/postgres` (`gpu_prepared`), and the
two-file TPC-DS test trains on 900 TPC-H plans under the TPC-DS training
file's name (`tpcds_plans`), so it needs no TPC-DS plans. The backbone checks of
`predictor_stub` use small local checkpoints (a configuration, a vocabulary
and an empty weight file, or none) and a `tiny_hf` Qwen2 checkpoint with
PyTorch weights; the window rule of `load_tokenizer` and the token id checks
of `trainer.build_model` use `tiny_hf` checkpoints.
"""

import copy
import dataclasses
import json
import os
import re
import types

import numpy as np
import pandas as pd
import pytest
import sice_lib
import sklearn.model_selection
import torch
import utilsLLM
import utilsTrain

import sice_testing
import tiny_hf
from sice_tpu import canon
from sice_tpu import data
from sice_tpu import handoff
from sice_tpu import trainer

pytestmark = pytest.mark.usefixtures("experiments_cwd")

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def _handoff(result, args, tokenizer):
  return handoff.dataset_from_reference(
      result, args, tokenizer, system="postgres", workload="tpch"
  )


def _run_times(path, nrows=None):
  """The postgres run times of a plan file's first `nrows` plans (None: all)."""
  return np.array([
      utilsLLM._find_actual_total_time(
          utilsLLM._extract_root(json.loads(plan)), "postgres"
      )
      for plan in pd.read_csv(path, nrows=nrows)["json"]
  ])


class _MappedItems:
  """A dataset whose items are `transform` of another dataset's items."""

  def __init__(self, dataset, transform):
    self._dataset = dataset
    self._transform = transform

  def __len__(self):
    return len(self._dataset)

  def __getitem__(self, i):
    return self._transform(self._dataset[i])


class _Relabelled(_MappedItems):
  """A dataset whose items' normalised labels (the last field) are shifted."""

  def __init__(self, dataset, shift):
    super().__init__(dataset, lambda item: (*item[:-1], item[-1] + shift))


def _with_8_tuples(result):
  """`result` with datasets whose items drop item[7], `num_clauses`.

  These are the GPU path's items without `--canon_or`.
  """
  datasets = [
      _MappedItems(dataset, lambda item: item[:7] + item[8:])
      for dataset in result[10:13]
  ]
  return (*result[:10], *datasets, *result[13:])


def test_tpch_handoff_matches_reference_layout(tpch_reference):
  ds = _handoff(
      tpch_reference.result, tpch_reference.argsP, tpch_reference.tokenizer
  )
  sizes = [len(ds.indices(s)) for s in ("train", "val", "test")]
  assert sizes == [1474, 363, 363]
  assert ds.canon_x.shape[1:] == (1, 1422) and ds.canon_mask.shape[2] == 37
  assert ds.canon_dims == (1, 11, 12, 7, 6)
  assert abs(ds.normalizer.mini - 6.144793) < 1e-6
  assert abs(ds.normalizer.maxi - 10.153445) < 1e-6
  lengths = np.diff(ds.token_offsets)
  assert lengths.min() == 901 and lengths.max() == 3994
  assert ds.tokens(0)[0] == 101 and ds.tokens(0)[-1] == 102
  np.testing.assert_allclose(
      ds.norm_labels, tpch_reference.y_norm_in_order, rtol=0, atol=1e-7
  )
  assert ds.meta == {
      "system": "postgres",
      "workload": "tpch",
      "labels_unit": "ms",
  }
  # BERT-2's tokenizer reports 1e30 (no limit): its 512 positions limit it.
  assert tpch_reference.tokenizer.model_max_length == 512
  assert ds.window == sice_testing.BERT_WINDOW


def test_tpch_handoff_with_a_decoder_tokenizer(
    tpch_reference, tmp_path_factory
):
  # The hand-off for decoders: the tiny Qwen2 tokenizer adds no special
  # tokens and pads with its EOS (id 3); its 128 positions limit the windows.
  tok = handoff.load_tokenizer(
      str(tiny_hf.make_checkpoint("qwen2", tmp_path_factory.mktemp("ckpt")))
  )
  ds = _handoff(tpch_reference.result, tpch_reference.argsP, tok)
  assert ds.token_ids.dtype == np.int32
  assert ds.window == data.WindowSpec(128, 102, 3, (128,))
  assert data.max_windows(ds) >= 2
  assert [ds.indices(s).size for s in ("train", "val", "test")] == [
      1474,
      363,
      363,
  ]


def test_token_ids_int32_above_uint16(tiny_ds, tmp_path_factory):
  # Ids above 65535, as in Qwen's, Llama-3's and DeBERTa-v3's vocabularies.
  tokenizer = types.SimpleNamespace(
      encode=lambda text, add_special_tokens: [2, 70000, 70000 - len(text), 3]
  )
  ids, offsets = handoff._token_arrays(tokenizer, ["a", "bb", "ccc"])
  assert (ids.dtype, offsets.dtype) == (np.int32, np.int64)
  assert offsets.tolist() == [0, 4, 8, 12]
  ds = dataclasses.replace(tiny_ds, token_ids=ids, token_offsets=offsets)
  batch = data.eval_batches(ds, np.arange(3), batch_size=3, window_bucket=4)[0]
  assert batch["input_ids"].dtype == np.int32
  assert batch["input_ids"][0, :4].tolist() == [2, 70000, 69999, 3]
  ckpt = tiny_hf.make_checkpoint(
      "bert", tmp_path_factory.mktemp("ckpt"), overrides={"vocab_size": 70001}
  )
  model = trainer.build_model(
      trainer.TrainConfig(
          output_dir="unused", backbone=str(ckpt), precision="fp32"
      ),
      ds,
  )
  assert model.encoder.config.vocab_size == 70001


@pytest.mark.parametrize("bad", [128, -1])
def test_build_model_rejects_ids_outside_vocabulary(
    bad, tiny_ds, tmp_path_factory
):
  ckpt = tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt"))
  ids = np.arange(15, dtype=np.int32)  # tiny_ds's 15 tokens
  ids[1] = bad  # The vocabulary holds the ids 0 to 127.
  with pytest.raises(ValueError, match="vocabulary"):
    trainer.build_model(
        trainer.TrainConfig(
            output_dir="unused", backbone=str(ckpt), precision="fp32"
        ),
        dataclasses.replace(tiny_ds, token_ids=ids),
    )


def test_rows_must_be_the_datasets_rows(tpch_reference):
  # The validation and test datasets (363 rows each) swapped.
  result = list(tpch_reference.result)
  result[11], result[12] = result[12], result[11]
  with pytest.raises(ValueError, match="val rows"):
    _handoff(result, tpch_reference.argsP, tpch_reference.tokenizer)


def test_run_times_must_be_the_gpu_paths(tpch_reference):
  result = list(tpch_reference.result)
  result[6] = [cost + 1.0 for cost in result[6]]
  with pytest.raises(ValueError, match="val run times"):
    _handoff(result, tpch_reference.argsP, tpch_reference.tokenizer)


def test_split_sizes_checked_against_datasets(tpch_reference):
  # 1000 of the file's 1474 training rows.
  result = list(tpch_reference.result)
  result[10] = torch.utils.data.Subset(result[10], range(1000))
  with pytest.raises(
      ValueError, match=r"long_raw_postgres_tpch\.csv.*2200.*1726"
  ) as excinfo:
    _handoff(result, tpch_reference.argsP, tpch_reference.tokenizer)
  # The hand-off reproduces the subsample now: no cause to name.
  assert "--train_ratio" not in str(excinfo.value)


def test_training_run_times_checked(tpch_reference):
  result = list(tpch_reference.result)
  result[10] = _Relabelled(result[10], 1e-6)
  with pytest.raises(ValueError, match="training run times"):
    _handoff(result, tpch_reference.argsP, tpch_reference.tokenizer)


def test_items_must_be_canon_or_tuples(tpch_reference):
  with pytest.raises(ValueError, match="--canon_or"):
    _handoff(
        _with_8_tuples(tpch_reference.result),
        tpch_reference.argsP,
        tpch_reference.tokenizer,
    )


def test_separate_test_file_branch(monkeypatch):
  # A training file split by train_val and a test file used whole.
  files = {
      "train.json": ([f"t{i}" for i in range(10)], list(range(10))),
      "test.json": ([f"u{i}" for i in range(4)], [100, 101, 102, 103]),
  }
  monkeypatch.setattr(
      utilsTrain,
      "prepare_paths",
      lambda args: (["train.json"], "test.json", {"ds_info": None}),
  )
  monkeypatch.setattr(
      utilsLLM,
      "read_json_and_clean",
      lambda predictor, ds_info, path, args: (*files[path], None),
  )
  monkeypatch.setattr(
      utilsLLM,
      "train_val",
      lambda num_rows, args: ([3, 1, 4, 0, 9, 2, 6], [5, 8, 7]),
  )
  texts = {
      "train": [f"t{i}" for i in (3, 1, 4, 0, 9, 2, 6)],
      "val": ["t5", "t8", "t7"],
      "test": ["u0", "u1", "u2", "u3"],
  }
  result = [None] * 13
  result[6], result[9] = [5.0, 8.0, 7.0], [100.0, 101.0, 102.0, 103.0]
  # Both files pair with the real tpch.sql (2200 queries): every row stays.
  args = types.SimpleNamespace(
      model_name="m",
      embed_size=8,
      card=False,
      workloads_train=["tpch"],
      workload_test="tpch",
      train_ratio=-1,
  )
  labels = handoff._raw_labels(result, args, None, texts)
  np.testing.assert_array_equal(
      labels, [3, 1, 4, 0, 9, 2, 6, 5, 8, 7, 100, 101, 102, 103]
  )


def _two_files(monkeypatch, **overrides):
  """Separate training and test files, as the GPU path pairs them with SQL.

  `utilsTrain.prepare_paths` gives `train.csv` and `test.csv`, whose plans
  (`utilsLLM.read_json_and_clean`) are `t0`..`t9` with the labels 0..9 and
  `u0`..`u4` with 100..104. `sice_lib.get_sql_file_for_workload` names the
  training role's SQL file or the test role's, of 8 and 3 queries
  (`sice_lib.extract_raw_sql`). `utilsLLM.train_val` is the real one:
  `train_val(8)` gives `[5, 0, 7, 2, 4, 3, 6]` and `[1]`.

  Args:
    monkeypatch: The test's monkeypatch.
    **overrides: Fields that replace the arguments' defaults.

  Returns:
    The arguments, and the `(workload, card, for_training)` of each SQL file
    lookup, recorded as they are made.
  """
  files = {
      "train.csv": ([f"t{i}" for i in range(10)], list(range(10))),
      "test.csv": ([f"u{i}" for i in range(5)], list(range(100, 105))),
  }
  queries = {
      "train.sql": [f"select {i}" for i in range(8)],
      "test.sql": [f"select {i}" for i in range(3)],
  }
  calls = []

  def get_sql_file_for_workload(workload, card=False, for_training=False):
    calls.append((workload, card, for_training))
    return "train.sql" if for_training else "test.sql"

  monkeypatch.setattr(
      utilsTrain,
      "prepare_paths",
      lambda args: (["train.csv"], "test.csv", {"ds_info": None}),
  )
  monkeypatch.setattr(
      utilsLLM,
      "read_json_and_clean",
      lambda predictor, ds_info, path, args: (*files[path], None),
  )
  monkeypatch.setattr(
      sice_lib, "get_sql_file_for_workload", get_sql_file_for_workload
  )
  monkeypatch.setattr(sice_lib, "extract_raw_sql", lambda path: queries[path])
  defaults = {
      "model_name": "m",
      "embed_size": 8,
      "card": False,
      "workloads_train": ["job"],
      "workload_test": "job",
      "train_ratio": -1,
  }
  return types.SimpleNamespace(**(defaults | overrides)), calls


def test_rows_aligned_to_the_sql_files(monkeypatch):
  # 8 of the 10 training plans, 3 of the 5 test plans.
  args, calls = _two_files(monkeypatch, card=True)
  texts = {
      "train": [f"t{i}" for i in (5, 0, 7, 2, 4, 3, 6)],
      "val": ["t1"],
      "test": ["u0", "u1", "u2"],
  }
  result = [None] * 13
  result[6], result[9] = [1.0], [100.0, 101.0, 102.0]
  np.testing.assert_array_equal(
      handoff._raw_labels(result, args, None, texts),
      [5, 0, 7, 2, 4, 3, 6, 1, 100, 101, 102],
  )
  # Each role's own SQL file, as the GPU path picks it.
  assert sorted(calls) == [("job", True, False), ("job", True, True)]
  texts["test"], result[9] = ["u0", "u1"], [100.0, 101.0]
  with pytest.raises(ValueError, match=r"test\.csv.*\b3\b.*\b2\b"):
    handoff._raw_labels(result, args, None, texts)


def test_train_ratio_rows():
  half = sklearn.model_selection.train_test_split(
      list(range(270)), train_size=0.5, random_state=42
  )[0]
  assert handoff._train_ratio_rows(270, 0.5) == half
  # Every other ratio keeps every row (utilsLLM.py:5000).
  assert [handoff._train_ratio_rows(5, r) for r in (-1, 0.0, 1.0, 2.0)] == [
      list(range(5))
  ] * 4


def test_two_file_subsample_follows_the_gpu_path(monkeypatch):
  # train_val(8) = ([5, 0, 7, 2, 4, 3, 6], [1]); half of the 7 training
  # ids are the ones at positions [4, 3, 6]: 4, 2 and 6.
  args, _ = _two_files(monkeypatch, train_ratio=0.5)
  texts = {
      "train": ["t4", "t2", "t6"],
      "val": ["t1"],
      "test": ["u0", "u1", "u2"],
  }
  result = [None] * 13
  result[6], result[9] = [1.0], [100.0, 101.0, 102.0]
  np.testing.assert_array_equal(
      handoff._raw_labels(result, args, None, texts),
      [4, 2, 6, 1, 100, 101, 102],
  )
  texts["train"] = ["t4", "t2"]
  with pytest.raises(ValueError, match=r"--train_ratio 0\.5"):
    handoff._raw_labels(result, args, None, texts)


@pytest.mark.slow
def test_card_handoff_equals_gpu_datasets(gpu_prepared):
  # 800 training plans, paired with imdb.sql's queries; 100 test plans.
  prepared = gpu_prepared("imdb", "--card")
  args, ds_info = prepared.argsP, prepared.result[0]
  ds = handoff.dataset_from_reference(
      prepared.result,
      args,
      prepared.tokenizer,
      system="postgres",
      workload="job",
  )
  assert [ds.indices(s).size for s in ("train", "val", "test")] == [
      720,
      80,
      100,
  ]
  assert (ds.normalizer.min_cost, ds.normalizer.max_cost) == (
      float(ds_info.min_card),
      float(ds_info.max_card),
  )
  assert (ds.normalizer.mini, ds.normalizer.maxi) == (
      ds_info.card_norm.mini,
      ds_info.card_norm.maxi,
  ) and ds.meta["labels_unit"] == "rows"
  np.testing.assert_allclose(
      ds.norm_labels, prepared.y_norm_in_order, rtol=0, atol=1e-7
  )
  texts = [item[0] for d in prepared.result[10:13] for item in d]
  assert [ds.tokens(r).tolist() for r in range(len(texts))] == [
      prepared.tokenizer.encode(t, add_special_tokens=True) for t in texts
  ]

  def rows(name):
    plans = pd.read_csv(os.path.join(args.dat_path_test, name))["json"]
    return np.array([
        utilsLLM._find_actual_rows(
            utilsLLM._extract_root(json.loads(j)), "postgres"
        )
        for j in plans
    ])

  train_ids, val_ids = utilsLLM.train_val(800, args)
  np.testing.assert_array_equal(
      ds.labels,
      np.concatenate([
          rows("long_raw_postgres_imdb.csv")[train_ids + val_ids],
          rows("long_raw_postgres_imdb_job_sub.csv"),
      ]),
  )


@pytest.mark.slow
@pytest.mark.parametrize(
    "cell,sizes",
    [
        # One file: train_val_test(300); --train_ratio subsamples nothing.
        ("tpch", [201, 49, 50]),
        # Two files: train_val(300) = 270 + 30, then half of the 270; the
        # 69 job test plans.
        ("imdb", [135, 30, 69]),
    ],
)
def test_subsampled_handoff_equals_gpu_datasets(cell, sizes, gpu_prepared):
  prepared = gpu_prepared(cell, "--max_queries", "300", "--train_ratio", "0.5")
  args = prepared.argsP
  # The GPU path's datasets.
  assert [len(d) for d in prepared.result[10:13]] == sizes
  ds = handoff.dataset_from_reference(
      prepared.result,
      args,
      prepared.tokenizer,
      system="postgres",
      workload=args.workload_test,
  )
  assert [ds.indices(s).size for s in ("train", "val", "test")] == sizes
  texts = [item[0] for d in prepared.result[10:13] for item in d]
  assert [ds.tokens(r).tolist() for r in range(len(texts))] == [
      prepared.tokenizer.encode(t, add_special_tokens=True) for t in texts
  ]
  np.testing.assert_allclose(
      ds.norm_labels, prepared.y_norm_in_order, rtol=0, atol=1e-7
  )
  if cell == "imdb":
    times = _run_times(
        os.path.join(args.dat_path_test, "long_raw_postgres_imdb.csv"),
        nrows=300,
    )
    train_ids, _ = utilsLLM.train_val(300, args)
    half = sklearn.model_selection.train_test_split(
        list(range(270)), train_size=0.5, random_state=42
    )[0]
    np.testing.assert_array_equal(
        ds.labels[ds.indices("train")], times[[train_ids[i] for i in half]]
    )


@pytest.fixture(scope="module")
def tpcds_plans(tmp_path_factory):
  """A training plan directory whose TPC-DS file holds 900 TPC-H plans.

  TPC-H plans stand in for TPC-DS's, so the test needs only the plans the
  other tests read. Named as `prepare_paths` names the TPC-DS training file
  (`long_raw_postgres_tpcds.csv`), the first 900 plans of the TPC-H file
  pair with the 900 queries of `tpcds.sql`, and `utilsLLM.train_val` splits
  them by TPC-DS's templates: it drops the 90 rows of the 9 test templates
  and splits the other 810 into 729 training and 81 validation rows.

  Args:
    tmp_path_factory: pytest's temporary directories.

  Returns:
    The directory, with the trailing `/` that `prepare_paths` needs.
  """
  source = os.path.join(_ROOT, "queryPlans", "tpch", "postgres")
  if not os.path.isfile(os.path.join(source, "long_raw_postgres_tpch.csv")):
    pytest.skip(
        "queryPlans/tpch/postgres lacks long_raw_postgres_tpch.csv (see"
        " queryPlans/README.md)"
    )
  target = tmp_path_factory.mktemp("tpcds") / "postgres"
  target.mkdir()
  # As `gpu_path.plan_copy` copies the first rows of a plan file.
  pd.read_csv(
      os.path.join(source, "long_raw_postgres_tpch.csv"), nrows=900
  ).to_csv(target / "long_raw_postgres_tpcds.csv", index=False)
  return f"{target}/"


@pytest.mark.slow
# Computing the Canon features of tpcds.sql's first 900 queries (the GPU
# path's canon/features_tool.py) warns, for four of them, that PRICE_S
# dropped some of a query's tables. The test checks rows and labels only.
@pytest.mark.filterwarnings("ignore:PRICE_S dropped:RuntimeWarning")
@pytest.mark.parametrize(
    "extra,n_train", [((), 729), (("--train_ratio", "0.5"), 364)]
)
def test_two_file_tpcds_handoff_equals_gpu_datasets(
    extra, n_train, gpu_prepared, tpcds_plans
):
  # The GPU path splits a separate training file at its own length,
  # train_val(900), whose template split keeps 729 + 81 of the 900 rows, and
  # subsamples the 729 afterwards. The "imdb" cell's arguments,
  # whose training workload and directory the last values replace: the test
  # file is job's 69 plans.
  prepared = gpu_prepared(
      "imdb",
      "--workloads_train", "tpcds", "--dat_paths_train", tpcds_plans,
      *extra,
  )  # fmt: skip
  args = prepared.argsP
  sizes = [n_train, 81, 69]
  # The GPU path's datasets.
  assert [len(d) for d in prepared.result[10:13]] == sizes
  ds = handoff.dataset_from_reference(
      prepared.result,
      args,
      prepared.tokenizer,
      system="postgres",
      workload="job",
  )
  assert [ds.indices(s).size for s in ("train", "val", "test")] == sizes
  np.testing.assert_allclose(
      ds.norm_labels, prepared.y_norm_in_order, rtol=0, atol=1e-7
  )
  times = _run_times(os.path.join(tpcds_plans, "long_raw_postgres_tpcds.csv"))
  train_ids, val_ids = utilsLLM.train_val(900, args)
  kept = (
      sklearn.model_selection.train_test_split(
          list(range(729)), train_size=0.5, random_state=42
      )[0]
      if extra
      else range(729)
  )
  np.testing.assert_array_equal(
      ds.labels[ds.indices("train")], times[[train_ids[i] for i in kept]]
  )
  np.testing.assert_array_equal(ds.labels[ds.indices("val")], times[val_ids])


def test_canon_dims_must_describe_the_features(tpch_reference):
  args = copy.copy(tpch_reference.argsP)
  args.price_max_n_table += 1
  with pytest.raises(ValueError, match="Canon dimensions"):
    _handoff(tpch_reference.result, args, tpch_reference.tokenizer)


def test_canon_widths_have_one_source():
  # A config needs a dataset's (K, J, F, T, C); the widths are its defaults.
  cfg = canon.CanonConfig.from_dims((1, 1, 1, 1, 1))
  assert (
      (cfg.hist_dim, cfg.fanout_dim, cfg.table_dim, cfg.filter_dim)
      == data.CANON_TOKEN_WIDTHS
      == (40, 42, 4, 75)
  )
  assert "_TOKEN_WIDTHS" not in vars(handoff)


def test_pinned_label_scale_is_rejected(tpch_reference):
  ds_info = copy.copy(tpch_reference.result[0])
  ds_info.cost_norm = copy.copy(ds_info.cost_norm)
  ds_info.cost_norm.maxi += 0.5
  result = (ds_info, *tpch_reference.result[1:])
  with pytest.raises(ValueError, match="SICE_LABEL_SCALE"):
    _handoff(result, tpch_reference.argsP, tpch_reference.tokenizer)


# The backbone checks of `predictor_stub`, which `train.py` builds before it
# reads any data.


def _local_backbone(path, *, model_type="bert", weights=True) -> str:
  """A local checkpoint directory with a tiny configuration and vocabulary.

  It has no tokenizer configuration, so its tokenizer reports 1e30 (no
  limit), and the configuration has 512 positions.

  Args:
    path: The directory to create.
    model_type: The configuration's model type.
    weights: Whether it has a weight file: an empty `model.safetensors`, as
      `predictor_stub` only looks the weights up (`loader.resolve`).

  Returns:
    The directory, as `--model_name` takes it.
  """
  path.mkdir()
  config = {
      "model_type": model_type,
      "vocab_size": 8,
      "hidden_size": 4,
      "num_hidden_layers": 1,
      "num_attention_heads": 1,
      "intermediate_size": 8,
      "max_position_embeddings": 512,
  }
  (path / "config.json").write_text(json.dumps(config))
  vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "seq", "scan", "on"]
  (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
  if weights:
    (path / "model.safetensors").touch()
  return str(path)


def test_predictor_stub_of_a_bert_backbone(tmp_path):
  stub = handoff.predictor_stub(_local_backbone(tmp_path / "bert"))
  assert stub.hidden_dim == 4 and stub.is_causal_decoder is False
  assert stub.tokenizer.model_max_length == 512


def test_predictor_stub_rejects_an_unsupported_backbone(tmp_path, monkeypatch):
  path = _local_backbone(tmp_path / "gpt2", model_type="gpt2")

  def load_tokenizer(model_name):
    raise AssertionError("the tokenizer is loaded after the model type check")

  monkeypatch.setattr(handoff, "load_tokenizer", load_tokenizer)
  with pytest.raises(ValueError) as error:
    handoff.predictor_stub(path)
  message = str(error.value)
  assert message.startswith(
      f"--backend tpu does not support --model_name {path}:"
  ), message
  assert "its model_type is 'gpt2'; the TPU backend implements" in message
  assert "bert" in message


def test_predictor_stub_refuses_weights_it_cannot_load(
    tmp_path, tmp_path_factory, monkeypatch
):
  def load_tokenizer(model_name):
    raise AssertionError("the tokenizer is loaded after the weight check")

  monkeypatch.setattr(handoff, "load_tokenizer", load_tokenizer)
  # No weight file `loader.resolve` reads: its message lists all six.
  with pytest.raises(
      FileNotFoundError, match=r"pytorch_model\.bin\.index\.json"
  ):
    handoff.predictor_stub(_local_backbone(tmp_path / "bert", weights=False))
  # Qwen2 and Llama load through Tunix's safetensors loader.
  qwen2 = str(
      tiny_hf.make_checkpoint(
          "qwen2", tmp_path_factory.mktemp("ckpt"), weights="bin"
      )
  )
  with pytest.raises(
      ValueError,
      match=re.escape(
          "--backend tpu loads qwen2 checkpoints from safetensors only, and"
          f" {qwen2} has pytorch_model.bin."
      ),
  ):
    handoff.predictor_stub(qwen2)


# The window rule: `load_tokenizer` sets the window length and `window_spec`
# reads the windows from the tokenizer.


def test_load_tokenizer_applies_window_rule(tmp_path_factory):
  parent = tmp_path_factory.mktemp("ckpt")
  for model_type, length in (("qwen2", 128), ("roberta", 512), ("bert", 512)):
    tok = handoff.load_tokenizer(
        str(tiny_hf.make_checkpoint(model_type, parent))
    )
    assert (tok.model_max_length, tok.padding_side) == (length, "right")
    assert handoff.window_spec(tok) == data.WindowSpec(
        length,
        int(0.8 * length),
        tok.pad_token_id,
        data.sequence_buckets(length),
    )


def test_window_spec_needs_a_pad_id():
  tokenizer = types.SimpleNamespace(model_max_length=512, pad_token_id=None)
  with pytest.raises(ValueError, match="has no pad token"):
    handoff.window_spec(tokenizer)
