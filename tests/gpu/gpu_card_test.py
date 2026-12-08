# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""`--card` pairs every plan file with its own SQL file, on the GPU path.

Every Canon path reads the SQL file of `queries/` that
`sice_lib.get_sql_file_for_workload` names for a role, and pairs its queries
with the role's plans by position. A `--card` run trains on the time runs'
plans (`utilsTrain.prepare_paths`: `long_raw_<db>_imdb.csv`,
`long_raw_<db>_stats.csv`), so its training role takes their SQL file under
either label. Its test plans are the `_sub` files of syn, job and stats, which
pair with the `_sub` SQL files. job_full's card plans have no SQL file in
`queries/`, so their lookup raises.

Mode 7 (`utilsLLM.get_price_only_ds_from_csv`) runs `--algo price_finetune`,
which requires `--card`, and `--algo llm_price_finetune --no_llm_residual`,
which `train.py` reroutes to it with or without `--card`. It looks up both
roles through `utilsLLM.price_finetune_sql_file`, which gives what the main
path's lookup gives for the same run, `SICE_SQL_*` overrides included, so its
plans pair with their own queries with or without `--card`.

A plan pairs with a query when the relations of the plan are the tables of the
query. The tests that read `queryPlans/imdb/postgres/` skip without it.
"""

from __future__ import annotations

import json
import os
import re
import types
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

import gpu_path
import sice_lib
import utilsLLM
import utilsTrain

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_IMDB = os.path.join(_ROOT, "queryPlans", "imdb", "postgres")
_needs_imdb = pytest.mark.skipif(
    not os.path.isdir(_IMDB),
    reason="queryPlans/imdb/postgres is absent (see queryPlans/README.md)",
)
# A query's FROM items: between FROM and WHERE, or the end.
_FROM_ITEMS = re.compile(r"\bfrom\b(.*?)(?:\bwhere\b|$)", re.I | re.S)


class _TrainingRole(Exception):
  """Stops mode 7 at its training role's SQL file."""


def _sql(name: str) -> list[str]:
  """The queries of `queries/<name>`."""
  return sice_lib.extract_raw_sql(os.path.join(_ROOT, "queries", name))


def _relations(plan: Any) -> set[str]:
  """The "Relation Name"s in a plan tree, its dicts and lists walked."""
  if isinstance(plan, dict):
    names = {plan["Relation Name"]} if "Relation Name" in plan else set()
    return names.union(*map(_relations, plan.values()))
  if isinstance(plan, list):
    return set().union(*map(_relations, plan))
  return set()


def _tables(sql: str) -> set[str]:
  """The lowercase first word of each comma-separated FROM item of `sql`."""
  items = _FROM_ITEMS.search(sql).group(1).split(",")
  return {item.split()[0].lower() for item in items}


def _lookup(function: Callable[..., str], *args: Any, **kwargs: Any) -> str:
  """`function(*args, **kwargs)`, or the message of the ValueError it raises."""
  try:
    return function(*args, **kwargs)
  except ValueError as error:
    return f"ValueError: {error}"


@_needs_imdb
@pytest.mark.parametrize("card", [False, True])
@pytest.mark.parametrize("test", ["syn", "job"])
@pytest.mark.parametrize("role", ["train", "test"])
def test_plans_pair_with_their_own_queries(card, test, role):
  # By position, as utilsLLM.get_llm_price_ds_from_csv pairs them.
  args = utilsTrain.parse_args([
      "--algo", "llm_price_finetune", "--db", "postgres",
      "--dat_paths_train", _IMDB + "/", "--dat_path_test", _IMDB + "/",
      "--workloads_train", "job", "--workload_test", test,
      *(["--card"] if card else []),
  ])  # fmt: skip
  # No data is read for an llm algorithm.
  train_paths, test_path, _ = utilsTrain.prepare_paths(args)
  plans = train_paths[0] if role == "train" else test_path
  sql = sice_lib.get_sql_file_for_workload(
      "job" if role == "train" else test,
      card=card,
      for_training=role == "train",
  )
  relations = [
      _relations(json.loads(j)) for j in pd.read_csv(plans, nrows=50)["json"]
  ]
  # Card training before the fix: 7 of 50.
  assert relations == [_tables(q) for q in sice_lib.extract_raw_sql(sql)[:50]]


def test_training_sql_file_does_not_depend_on_card(monkeypatch):
  get = sice_lib.get_sql_file_for_workload
  workloads = ("syn", "job", "job_full", "jobm", "stats", "tpch", "tpcds")
  assert [
      os.path.basename(get(w, card=True, for_training=True)) for w in workloads
  ] == ["imdb.sql"] * 4 + ["stats.sql", "tpch.sql", "tpcds.sql"]
  assert [
      os.path.basename(get(w, card=True)) for w in ("syn", "job", "stats")
  ] == ["imdb_syn_sub.sql", "imdb_job_sub.sql", "stats_statsCEB_sub.sql"]
  monkeypatch.setenv("SICE_SQL_TRAIN", "/upd/train.sql")
  monkeypatch.setenv("SICE_SQL_TEST", "/upd/test.sql")
  assert {
      get(w, card=c, for_training=True)
      for w in workloads
      for c in (False, True)
  } == {"/upd/train.sql"}
  # Card test plans: their _sub file.
  assert (get("job"), os.path.basename(get("job", card=True))) == (
      "/upd/test.sql",
      "imdb_job_sub.sql",
  )


def test_job_full_card_plans_have_no_sql_file():
  with pytest.raises(
      ValueError,
      match=r"^--card --workload_test job_full: .*_job_full_sub_selected\.csv",
  ):
    sice_lib.get_sql_file_for_workload("job_full", card=True)


def test_mode7_looks_up_what_the_main_path_looks_up(monkeypatch):
  cases = [
      (workload, card, for_training)
      for workload in ("syn", "job", "job_full", "stats", "tpch", "tpcds")
      for card in (False, True)
      for for_training in (False, True)
  ]
  for overrides in (False, True):
    if overrides:
      monkeypatch.setenv("SICE_SQL_TRAIN", "/upd/train.sql")
      monkeypatch.setenv("SICE_SQL_TEST", "/upd/test.sql")
    # Before the fix, without --card: imdb_syn_sub.sql, imdb_job_sub.sql (job
    # and job_full) and stats_statsCEB_sub.sql in both roles, whatever the
    # overrides said.
    assert {
        (w, card, r): _lookup(
            utilsLLM.price_finetune_sql_file, w, card, for_training=r
        )
        for w, card, r in cases
    } == {
        (w, card, r): _lookup(
            sice_lib.get_sql_file_for_workload, w, card=card, for_training=r
        )
        for w, card, r in cases
    }, overrides
  # job_full's card plans: mode 7 stops at their lookup, as the main path does.
  with pytest.raises(ValueError, match=r"^--card --workload_test job_full: "):
    utilsLLM.price_finetune_sql_file("job_full", True)


@_needs_imdb
@pytest.mark.parametrize("role", ["train", "test"])
def test_mode7_pairs_time_plans_with_their_queries(role):
  # By position, as mode 7 pairs them. Without --card, mode 7 runs as
  # --no_llm_residual, which train.py reroutes before it prepares the paths.
  args = utilsTrain.parse_args([
      "--algo", "llm_price_finetune", "--no_llm_residual", "--db", "postgres",
      "--dat_paths_train", _IMDB + "/", "--dat_path_test", _IMDB + "/",
      "--workloads_train", "job", "--workload_test", "job",
  ])  # fmt: skip
  args.algo = "price_finetune"
  # No data is read for price_finetune.
  train_paths, test_path, _ = utilsTrain.prepare_paths(args)
  plans = train_paths[0] if role == "train" else test_path
  sql = utilsLLM.price_finetune_sql_file(
      args.workloads_train[0] if role == "train" else args.workload_test,
      args.card,
      for_training=role == "train",
  )
  relations = [
      _relations(json.loads(j)) for j in pd.read_csv(plans, nrows=50)["json"]
  ]
  tables = [_tables(q) for q in sice_lib.extract_raw_sql(sql)[:50]]
  # Before the fix, with imdb_job_sub.sql in both roles: 7 of 50 training
  # plans, 2 of 50 test plans.
  assert relations == tables, (
      f"{sum(r == t for r, t in zip(relations, tables))} of 50 plans match"
  )


def test_mode7_looks_up_both_roles_through_the_helper(tmp_path, monkeypatch):
  plans = pd.DataFrame({"json": [json.dumps({"Plan": {"Actual Rows": 5}})] * 3})
  test_csv, train_csv = str(tmp_path / "test.csv"), str(tmp_path / "train.csv")
  plans.to_csv(test_csv, index=False)
  plans.to_csv(train_csv, index=False)
  read = []

  def extract_raw_sql(path):
    read.append(os.path.basename(path))
    if len(read) > 1:
      raise _TrainingRole
    return ["SELECT 1"] * 3

  monkeypatch.setattr(sice_lib, "extract_raw_sql", extract_raw_sql)
  monkeypatch.setattr(
      sice_lib,
      "generate_price_features",
      lambda *args, **kwargs: ([[0.0]] * 3, [1] * 3, [1] * 3, [1] * 3, [1] * 3),
  )
  for card, test, want in (
      (False, "job_full", ["imdb_job_full.sql", "imdb.sql"]),
      (True, "job", ["imdb_job_sub.sql", "imdb.sql"]),
  ):
    read.clear()
    argsP = types.SimpleNamespace(
        workload_test=test, workloads_train=["job"], card=card,
        db="postgres", price_bin_size=40, seed=42,
    )  # fmt: skip
    # Before the fix, without --card, both roles read imdb_job_sub.sql.
    with pytest.raises(_TrainingRole):
      utilsLLM.get_price_only_ds_from_csv([train_csv], test_csv, None, argsP)
    assert read == want, card


@pytest.mark.slow
@_needs_imdb
def test_card_datasets_keep_every_training_plan(
    tiny_dir, tmp_path, monkeypatch
):
  # 800 training plans, 100 job card plans.
  plans = gpu_path.plan_copy(
      _IMDB,
      str(tmp_path / "plans"),
      {
          "long_raw_postgres_imdb.csv": 800,
          "long_raw_postgres_imdb_job_sub.csv": 100,
      },
  )
  llm = gpu_path.predictor(tiny_dir("bert"))
  args = gpu_path.tiny_args(
      llm,
      "--dat_paths_train", plans, "--dat_path_test", plans,
      "--workloads_train", "job", "--workload_test", "job", "--card",
  )  # fmt: skip
  calls, generate = [], sice_lib.generate_price_features

  def record(workload, sql, *rest, **options):
    calls.append((workload, list(sql)))
    return generate(workload, sql, *rest, **options)

  monkeypatch.setattr(sice_lib, "generate_price_features", record)
  result = gpu_path.prepared_data(
      args, llm, canon_cache_dir=str(tmp_path / "canon")
  )
  # The test queries, then the training queries, as
  # utilsLLM.get_llm_price_ds_from_csv featurises them.
  assert calls == [
      ("job", _sql("imdb_job_sub.sql")[:100]),
      ("job", _sql("imdb.sql")[:800]),
  ]
  # Before the fix: imdb_job_sub.sql[:762], and 685, 77 and 100 rows.
  assert [len(d) for d in result[10:13]] == [720, 80, 100]
