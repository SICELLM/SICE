# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The GPU path's Canon feature cache is keyed by its queries.

`sice_lib.generate_price_features` caches the features of a query list in
`sice_lib.canon_cache_dir()`, under a key of the database, the bin size, the
featurizer flags, the workload name, the query count and the queries' digest
(`sice_lib.query_digest`). Without the digest, two lists of one workload and
length shared an entry: under `--max_queries`, a run's training queries could
load its test queries' features. A file under the old key is no longer read.
`plan_selection.canon_feats` finds the file it wrote by the same key, in the
same directory.

Most tests featurize TPC-H's queries with TPC-H's Canon statistics, in a cache
directory of their own (`$SICE_CANON_CACHE_DIR`). The one that runs
`train.py`'s data preparation on IMDB's plans reads `queryPlans/imdb/postgres/`
and skips without it.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import pickle
from typing import Any

import pytest
import torch

import gpu_path
from plan_selection import canon_feats
import sice_lib

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_IMDB = os.path.join(_ROOT, "queryPlans", "imdb", "postgres")
_needs_imdb = pytest.mark.skipif(
    not os.path.isdir(_IMDB),
    reason="queryPlans/imdb/postgres is absent (see queryPlans/README.md)",
)
# The featurizer flags without Canon, and those of run_main.sh's --canon
# --canon_or; the tag each gives the key.
_FLAGS = {
    "plain": {},
    "canon": {
        "price_n_parsing": True,
        "price_n_filter": True,
        "price_n_fanout": True,
        "price_n_pairwise": True,
        "price_n_or": True,
    },
}
_TAGS = {"plain": "", "canon": "_nflt_nfan_npw_nprs_nor_v2"}


@pytest.fixture
def cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
  """An empty Canon feature cache directory, set as `$SICE_CANON_CACHE_DIR`."""
  path = tmp_path / "canon"
  path.mkdir()
  monkeypatch.setenv("SICE_CANON_CACHE_DIR", str(path))
  return path


def _tpch() -> list[str]:
  """The 2200 queries of `queries/tpch.sql`."""
  return sice_lib.extract_raw_sql(os.path.join(_ROOT, "queries", "tpch.sql"))


def _same(a: Any, b: Any) -> bool:
  """Whether `a` equals `b`: tensors by `torch.equal`, sequences item by item.

  Other values compare by `==`.
  """
  sequence = (list, tuple)
  if isinstance(a, torch.Tensor):
    return isinstance(b, torch.Tensor) and torch.equal(a, b)
  if isinstance(a, sequence):
    return (
        isinstance(b, sequence) and len(a) == len(b) and all(map(_same, a, b))
    )
  return not isinstance(b, (torch.Tensor, *sequence)) and a == b


# One workload, one count.
@pytest.mark.parametrize("flags", ["plain", "canon"])
def test_query_lists_never_share_an_entry(flags, cache):
  sql, kw = _tpch(), _FLAGS[flags]
  first, other = (
      sice_lib.generate_price_features("tpch", q, "tpch", 40, **kw)
      for q in (sql[:3], sql[3:6])
  )
  # Another workload name: computed anew.
  fresh = sice_lib.generate_price_features(
      "tpch_fresh", sql[3:6], "tpch", 40, **kw
  )
  # Before the fix: other is first, read from first's entry.
  assert _same(other, fresh) and not _same(other, first)
  # Bound after the collision check, so the code before the fix fails there,
  # not at the missing function.
  d = sice_lib.query_digest
  names = [
      f"tpch_bin40{_TAGS[flags]}_{w}_n3_q{d(q)}.pkl"
      for w, q in (
          ("tpch", sql[:3]),
          ("tpch", sql[3:6]),
          ("tpch_fresh", sql[3:6]),
      )
  ]
  assert sorted(os.listdir(cache)) == sorted(names)
  # Read from its own entry.
  again = sice_lib.generate_price_features("tpch", sql[:3], "tpch", 40, **kw)
  assert _same(again, first) and len(os.listdir(cache)) == 3


# The first run after the fix computes anew.
def test_a_file_under_the_old_key_is_not_read(cache):
  sql = _tpch()[:3]
  # The old key, holding another list's features.
  with open(os.path.join(cache, "tpch_bin40_tpch_n3.pkl"), "wb") as f:
    pickle.dump(
        {
            "data_features": ["stale"] * 3,
            "n_join_cols": [1] * 3,
            "n_fanouts": [2] * 3,
            "n_tables": [1] * 3,
            "n_filter_cols": [1] * 3,
        },
        f,
    )
  out = sice_lib.generate_price_features("tpch", sql, "tpch", 40)
  assert "stale" not in out[0] and len(out[0]) == 3
  assert sorted(os.listdir(cache)) == [
      "tpch_bin40_tpch_n3.pkl",
      f"tpch_bin40_tpch_n3_q{sice_lib.query_digest(sql)}.pkl",
  ]


def test_query_digest():
  assert (
      sice_lib.query_digest(["a", "b"])
      == hashlib.sha256(b"a\0b\0").hexdigest()[:12]
  )
  assert (
      len({
          sice_lib.query_digest(q)
          for q in (["ab"], ["a", "b"], ["b", "a"], [])
      })
      == 4
  )


# --max_queries 69: two lists of 69 queries.
@pytest.mark.slow
@_needs_imdb
def test_a_runs_training_queries_get_their_own_features(
    tiny_dir, tmp_path, monkeypatch
):
  plans = gpu_path.plan_copy(
      _IMDB,
      str(tmp_path / "plans"),
      {
          "long_raw_postgres_imdb.csv": 100,
          "long_raw_postgres_imdb_job.csv": None,
      },
  )
  llm = gpu_path.predictor(tiny_dir("bert"))
  args = gpu_path.tiny_args(
      llm,
      "--dat_paths_train", plans, "--dat_path_test", plans,
      "--workloads_train", "job", "--workload_test", "job",
      "--max_queries", "69",
  )  # fmt: skip
  calls, generate = [], sice_lib.generate_price_features

  def record(*a, **k):
    calls.append((a, k, generate(*a, **k)))
    return calls[-1][2]

  monkeypatch.setattr(sice_lib, "generate_price_features", record)
  result = gpu_path.prepared_data(
      args, llm, canon_cache_dir=str(tmp_path / "canon")
  )
  # The 69 JOB test queries, then imdb.sql[:69], as
  # utilsLLM.get_llm_price_ds_from_csv featurizes them.
  (test_args, _, test_out), (train_args, train_kw, train_out) = calls
  # One workload name, other queries.
  assert [len(d) for d in result[10:13]] == [62, 7, 69] and (
      test_args[:2] != train_args[:2]
  )
  monkeypatch.setenv("SICE_CANON_CACHE_DIR", str(tmp_path / "fresh"))
  # Before the fix: train_out is test_out.
  assert _same(train_out, generate(*train_args, **train_kw)) and not _same(
      train_out, test_out
  )


# canon_feats.featurize_sql removes what this pattern finds.
def test_plan_selection_finds_the_file_it_wrote(cache):
  sql = _tpch()[:2]
  sice_lib.generate_price_features("steer_t36", sql, "tpch", 40)
  paths = canon_feats._repo_cache_paths("steer_t36", 2)
  # Before the fix: [], from experiments/price_feature_cache.
  assert len(paths) == 1 and os.path.dirname(paths[0]) == str(cache)
  assert (
      os.path.basename(paths[0])
      == f"tpch_bin40_steer_t36_n2_q{sice_lib.query_digest(sql)}.pkl"
  )
