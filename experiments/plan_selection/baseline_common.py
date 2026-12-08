"""Shared pieces for the tree-featurizer baselines (qf / aimai / e2e) of the steering harness.

* prepare_metadata_dir(): data/steering/metadata/{col_min_max.csv, histogram_string.csv,
  long_df_samples.npy} symlinked from config.IMDB_METADATA_DIR (the files utilsTrain.py:640-664
  and dataset_utils.py:251-253 look up next to the plan CSVs).
* build_ds_info(vocab_rows, mini, maxi): feature_extractor.DatasetInfo({}) + get_columns(
  dataset_utils.get_col_min_max(col_min_max.csv)) + construct_from_plans(trees of the label-free
  EXPLAIN-only vocab rows) and then an EXPLICIT override of ds_info.cost_norm with
  evaluation.utils.Normalizer(mini, maxi): construct_from_plans on EXPLAIN-only roots sees
  'Actual Total Time' == 0 everywhere (feature_extractor.py:354) so its own cost_norm has
  mini == maxi (NaN labels). Everything else construct_from_plans sets is kept: nodeTypes,
  nodeParallels, tables, aliass, indexes, joins, alias2table/table2alias, max_filters,
  min/max card/cost/cost_est, card_norm (Plan Rows range), cost_est_norm (Total Cost range)
  and the four Bucketizers.
* make_args(method, ...): the SimpleNamespace trainer.train() reads (config.HP + device,
  main_logger, seed, card=False, algo) -- run_baselines.sh:49-54 hyper-parameters.
* pickle helpers for ds_info / Encoding, vocab coverage and q-error stats.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
import pickle
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import config, plan_text
from .models.base import Row

log = logging.getLogger("steering.baseline_common")

METADATA_FILES = ("col_min_max.csv", "histogram_string.csv", "long_df_samples.npy")
METADATA_DIR = os.path.join(config.STEER_ROOT, "metadata")

# trainer.train() reads args.algo; the harness method names map onto the repo algo names.
ALGO_OF_METHOD = {"qf": "qf", "aimai": "aimai", "e2e": "e2e_cost", "e2e_cost": "e2e_cost"}


# --------------------------------------------------------------------------- metadata
def prepare_metadata_dir(src_dir: str = None, dst_dir: str = None) -> str:
    """Create data/steering/metadata/ with symlinks to the IMDb baseline metadata files.

    Idempotent: an existing symlink pointing at the same source is kept, a stale one is
    replaced, a regular file with the same name is left untouched (a user copy)."""
    src_dir = src_dir or config.IMDB_METADATA_DIR
    dst_dir = dst_dir or METADATA_DIR
    os.makedirs(dst_dir, exist_ok=True)
    for name in METADATA_FILES:
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"baseline metadata file missing: {src}")
        if os.path.islink(dst):
            if os.path.realpath(dst) == os.path.realpath(src):
                continue
            os.unlink(dst)
        elif os.path.exists(dst):
            continue  # a real file placed by the user wins
        try:
            os.symlink(src, dst)
        except FileExistsError:
            # another process (a concurrently launched run) won the race: accept its link
            # if it points at the same file, otherwise fail loudly
            if not (os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src)) \
                    and not (os.path.exists(dst) and not os.path.islink(dst)):
                raise
    return dst_dir


def metadata_path(name: str, metadata_dir: str = None) -> str:
    d = metadata_dir or METADATA_DIR
    p = os.path.join(d, name)
    if not os.path.exists(p):
        prepare_metadata_dir(dst_dir=d)
    return p


def col_min_max_path(metadata_dir: str = None) -> str:
    return metadata_path("col_min_max.csv", metadata_dir)


def load_col_min_max(path: str = None) -> Dict[str, List[float]]:
    """dataset_utils.get_col_min_max over the CSV (keys 'table.column')."""
    config.setup_sys_path()
    import pandas as pd
    from dataset_utils import get_col_min_max
    path = path or col_min_max_path()
    return get_col_min_max(pd.read_csv(path))


# --------------------------------------------------------------------------- trees / ds_info
def trees_from_rows(rows: Iterable[Any]) -> list:
    """feature_extractor TreeNode per row (each call builds fresh trees from the pristine
    EXPLAIN-only plan; TreeNode inputs are passed through unchanged)."""
    out = []
    for r in rows:
        if isinstance(r, Row):
            out.append(plan_text.tree(r.plan))
        elif isinstance(r, dict) or isinstance(r, list):
            out.append(plan_text.tree(r))
        else:
            out.append(r)  # already a TreeNode
    return out


def build_ds_info(vocab_rows: Sequence[Any], mini: float, maxi: float,
                  col_min_max_csv: str = None, trees: Sequence[Any] = None):
    """DatasetInfo with vocabularies fixed from `vocab_rows` and cost_norm pinned to (mini, maxi).

    `vocab_rows`: Rows / plan dicts / TreeNodes (label-free EXPLAIN-only plans of the whole
    workload).  `trees` may be passed instead when the caller already built them (they are
    mutated by construct_from_plans: numeric fields cast to float).  Returns the DatasetInfo;
    the stdout chatter of construct_from_plans goes to the module logger at DEBUG."""
    config.setup_sys_path()
    from feature_extractor import DatasetInfo
    from utils import Normalizer

    if isinstance(mini, str):
        # positional order build_ds_info(vocab_rows, col_min_max_path, mini, maxi)
        if col_min_max_csv is None or isinstance(col_min_max_csv, (int, float)):
            mini, maxi, col_min_max_csv = float(maxi), float(col_min_max_csv), mini
        else:
            raise TypeError("build_ds_info: ambiguous arguments (mini given as a path)")
    if trees is None:
        trees = trees_from_rows(vocab_rows)
    if len(trees) == 0:
        raise ValueError("build_ds_info needs at least one vocab plan")
    col_min_max = load_col_min_max(col_min_max_csv)

    ds_info = DatasetInfo({})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ds_info.construct_from_plans(list(trees))   # feature_extractor.py:110-245
        ds_info.get_columns(col_min_max)            # dataset_utils.py:258 order (after plans)
    log.debug("construct_from_plans output:\n%s", buf.getvalue())

    # Sanity: what the repo's own normaliser would have been (EXPLAIN-only -> degenerate).
    own = ds_info.cost_norm
    if own is not None and own.mini == own.maxi:
        log.info("construct_from_plans cost_norm degenerate (mini==maxi==%.4f) as expected on "
                 "EXPLAIN-only plans; overriding", own.mini)
    ds_info.cost_norm = Normalizer(float(mini), float(maxi))
    ds_info.label_mini, ds_info.label_maxi = float(mini), float(maxi)
    ds_info.n_vocab_plans = len(trees)
    assert ds_info.card_norm is not None and ds_info.cost_est_norm is not None
    assert np.isfinite(ds_info.card_norm.maxi) and np.isfinite(ds_info.cost_est_norm.maxi)
    return ds_info


def ds_info_summary(ds_info) -> Dict[str, Any]:
    """Vocabulary sizes / ranges for manifests and coverage checks."""
    return {
        "n_nodeTypes": len(ds_info.nodeTypes), "n_nodeParallels": len(ds_info.nodeParallels),
        "n_tables": len(ds_info.tables), "n_indexes": len(ds_info.indexes),
        "n_joins": len(ds_info.joins), "n_columns": len(ds_info.columns),
        "max_filters": int(ds_info.max_filters),
        "cost_norm": [float(ds_info.cost_norm.mini), float(ds_info.cost_norm.maxi)],
        "card_norm": [float(ds_info.card_norm.mini), float(ds_info.card_norm.maxi)],
        "cost_est_norm": [float(ds_info.cost_est_norm.mini), float(ds_info.cost_est_norm.maxi)],
        "n_vocab_plans": int(getattr(ds_info, "n_vocab_plans", -1)),
    }


def assert_ds_info_scale(ds_info, mini: float, maxi: float, tol: float = 1e-9):
    """The frozen label scale must be the one the harness carries (PLAN decision 5)."""
    assert abs(float(ds_info.cost_norm.mini) - float(mini)) < tol, (ds_info.cost_norm.mini, mini)
    assert abs(float(ds_info.cost_norm.maxi) - float(maxi)) < tol, (ds_info.cost_norm.maxi, maxi)


def iter_nodes(root):
    stack = [root]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def vocab_coverage(ds_info, trees: Iterable[Any]) -> Dict[str, Any]:
    """Items of `trees` outside the frozen ds_info vocabularies (what aimai/e2e would choke on;
    qf's lazy Encoding tolerates them up to the nn.Embedding capacities)."""
    unseen = {"nodeTypes": set(), "nodeParallels": set(), "tables": set(), "indexes": set(),
              "joins": set()}
    over_filters = 0
    known = {k: set(getattr(ds_info, k)) for k in unseen}
    for t in trees:
        for n in iter_nodes(t):
            if n.nodeType not in known["nodeTypes"]:
                unseen["nodeTypes"].add(n.nodeType)
            if n.nodeParallel not in known["nodeParallels"]:
                unseen["nodeParallels"].add(n.nodeParallel)
            if n.table is not None and n.table not in known["tables"]:
                unseen["tables"].add(n.table)
            if n.index is not None and n.index not in known["indexes"]:
                unseen["indexes"].add(n.index)
            if n.join is not None and n.join not in known["joins"]:
                unseen["joins"].add(n.join)
            if n.filters is not None and len(n.filters) > ds_info.max_filters:
                over_filters += 1
    out = {k: sorted(map(str, v)) for k, v in unseen.items()}
    out["n_nodes_over_max_filters"] = over_filters
    out["covered"] = all(len(v) == 0 for v in unseen.values()) and over_filters == 0
    return out


# --------------------------------------------------------------------------- args / logger
def make_logger(name: str, path: str = None) -> logging.Logger:
    """A logger for trainer.train()'s per-batch args.main_logger.info calls: file handler when
    `path` is given, otherwise a NullHandler (never propagates to the root logger)."""
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        h = logging.FileHandler(path, mode="a")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        lg.addHandler(h)
    else:
        lg.addHandler(logging.NullHandler())
    return lg


def make_args(method: str, device: str = "cpu", seed: int = 42,
              main_logger: logging.Logger = None, **overrides) -> SimpleNamespace:
    """Everything trainer.train()/evaluate() read from argsP for the tree baselines
    (trainer.py:651-658, 700-763, 803-816, 834, 924, 959-976) with run_baselines.sh values."""
    if method not in ALGO_OF_METHOD:
        raise ValueError(f"make_args: unknown method {method!r}")
    hp_key = "e2e" if method == "e2e_cost" else method
    hp = dict(config.HP[hp_key])
    ns = SimpleNamespace(
        algo=ALGO_OF_METHOD[method], method=method,
        learning_rate=hp["learning_rate"], batch_size=hp["batch_size"],
        hid_units=hp["hid_units"], num_epoch=hp["num_epoch"],
        device=device, seed=int(seed), card=False,
        main_logger=main_logger or make_logger(f"steering.{method}"),
        db="postgres", workload_test="jobd", workloads_train=["jobd"],
        lr_schedule="step", grad_accum_steps=1, checkpoint_interval=0,
        freeze_llm_until_epoch=0, early_stop_patience=0, early_stop_after_epoch=0,
        verbose_info=False,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


# --------------------------------------------------------------------------- persistence
def save_pickle(obj: Any, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def load_pickle(path: str) -> Any:
    config.setup_sys_path()   # 'utils' / 'feature_extractor' / 'algorithms.*' must resolve
    with open(path, "rb") as f:
        return pickle.load(f)


def save_ds_info(ds_info, path: str) -> str:
    return save_pickle(ds_info, path)


def load_ds_info(path: str):
    ds = load_pickle(path)
    assert ds.cost_norm is not None and ds.cost_norm.mini != ds.cost_norm.maxi, "ds_info not overridden"
    return ds


# --------------------------------------------------------------------------- metrics
def qerror_stats(pred_ms: Sequence[float], label_ms: Sequence[float]) -> Dict[str, float]:
    """trainer.print_qerror semantics (max(p/l, l/p) over non-zero pairs) without printing."""
    p = np.asarray(pred_ms, dtype=float)
    l = np.asarray(label_ms, dtype=float)
    mask = (l != 0) & (p != 0) & np.isfinite(p) & np.isfinite(l)
    p, l = p[mask], l[mask]
    if len(p) == 0:
        return {"n": 0, "q_50": float("nan"), "q_90": float("nan"), "q_95": float("nan"),
                "q_max": float("nan"), "q_mean": float("nan")}
    q = np.maximum(p / l, l / p)
    return {"n": int(len(q)), "q_50": float(np.median(q)), "q_90": float(np.percentile(q, 90)),
            "q_95": float(np.percentile(q, 95)), "q_max": float(np.max(q)),
            "q_mean": float(np.mean(q))}


def split_rows_by_query(rows: Sequence[Row], val_fraction: float = None, seed: int = 0):
    """Query-level split (sibling arms never straddle the split), deterministic in `seed`."""
    val_fraction = config.VAL_FRACTION if val_fraction is None else val_fraction
    qids = []
    seen = set()
    for r in rows:
        if r.qid not in seen:
            seen.add(r.qid)
            qids.append(r.qid)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(qids))
    n_val = int(round(len(qids) * val_fraction))
    val_q = {qids[i] for i in perm[:n_val]}
    train = [r for r in rows if r.qid not in val_q]
    val = [r for r in rows if r.qid in val_q]
    return train, val
