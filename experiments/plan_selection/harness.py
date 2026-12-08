"""Plan-selection driver: one process per (method, seed). The paper's runs (Section 4.5) use
--single-batch --no-update (train once, then score every test query once); see run_plan_selection.sh.

    cd experiments
    python -m plan_selection.harness --method sice --arm-set bao49 --arms-glob ../data/plan_selection/jobd_arms49.jsonl \
        --pretrain-qids @../data/plan_selection/splits/s20261112_jobd_train_ranges.txt \
        --stream-qids @../data/plan_selection/splits/s20261112_jobd_test_ranges.txt --single-batch --no-update ...

The general driver also replays an online stream (batches of queries with model updates in between).

Flow
  ReplayTable over data/hint_arms/jobd_arms*.jsonl
  -> stream order = complete qids in numeric order, gated at the first qid the
     collector has not finished (a qid with all arms recorded but unusable is skipped)
  -> vocab rows: EXPLAIN-only plans of EVERY complete qid, label-free
  -> label scale: mini = log(min pretrain label + 0.001), maxi = log(TIMEOUT_MS + 0.001)
  -> model = models.<method> (lazy import), pretrain (query-level val split) or load
  -> per batch of --batch-queries qids x 6 arms: score (Timer) -> policy.choose ->
     reward lookup -> experience -> policy.update_rows(newest) -> model.update (Timer)
  -> batches.csv / timing.csv appended per batch; model.save('latest') + progress.json
     every --save-every batches; --resume continues from progress.json.

Evaluation mode (both flags default OFF; every other configuration is unchanged)
  --single-batch  the stream is exactly ONE batch holding EVERY gated stream qid:
                  --batch-queries is ignored and no trailing partial batch is dropped,
                  so a mis-set batch size can no longer silently evaluate 0 queries
                  (an empty stream raises instead of producing an empty batch list).
  --no-update     model.update() is never called: nothing is re-featurized after the
                  batch, update_ms is recorded as 0.0 and the model time reported per
                  batch (timing.csv 'model_ms' -> report.py 'model_s' ->
                  'total_with_overhead_s') is exactly the featurize+score timer. The
                  weights are provably unchanged, so no 'latest' checkpoint is written
                  (progress.json keeps pointing at the tag that was loaded).
  Together they give one no-update pass over a whole (possibly foreign) arm bank:
  total = replayed execution + planning + (featurize + score).

Results: <out>/<method>_<policy>_s<seed>/{run.json, pretrain.json, batches.json,
templates.json, batches.csv, timing.csv, progress.json, harness.log, model/}.
'native' is a training-free pseudo-method (argmin of PostgreSQL root 'Total Cost').
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import bandit, config
from .models.base import CostModel, Row, Timer
from .replay import ReplayTable, load_arms, shard_paths

log = logging.getLogger("steering.harness")

METHODS = tuple(config.METHODS) + ("native",)

BATCH_COLUMNS = ["batch", "qid", "arm", "pred_norm", "pred_ms", "chosen", "replayed_ms",
                 "default_ms", "best_ms", "best_arm", "planning_ms",
                 # extras
                 "arm_ms", "template", "unscorable", "fallback", "explore", "timed_out"]
TIMING_COLUMNS = ["batch", "n_queries", "n_candidates", "featurize_ms", "score_ms", "score_total_ms",
                  "update_ms", "model_ms", "planning_ms", "policy_ms", "wall_ms",
                  "n_update_rows", "n_fallback", "n_explore", "replayed_ms", "default_ms", "best_ms",
                  # per-batch learning rate(s) of the persistent optimizer (json) and the
                  # effective scoring chunk (sice halves it on CUDA OOM)
                  "lr", "score_chunk"]

PRETRAIN_TAG = "pretrained"
LATEST_TAG = "latest"
LATEST_TMP_TAG = LATEST_TAG + ".tmp"
LATEST_BAK_TAG = LATEST_TAG + ".bak"


# =========================================================================== device
def _cuda_present() -> bool:
    """Best-effort CUDA presence WITHOUT importing torch (so CUDA_VISIBLE_DEVICES can still
    be set for this process)."""
    return os.path.exists("/dev/nvidiactl") or shutil.which("nvidia-smi") is not None


def pin_visible_gpu(device: Optional[str], env: Optional[Dict[str, str]] = None) -> Tuple[str, Dict[str, object]]:
    """Resolve --device and restrict the process to that ONE card.

    utilsLLM's 4-bit loader uses device_map='auto' (utilsLLM.py:870): with several cards
    visible it shards the backbone over all of them (touching other users' GPUs) before
    SiceModel re-pins it. Setting CUDA_VISIBLE_DEVICES=<index> BEFORE CUDA is initialised
    makes the requested card the only one; the effective device then becomes 'cuda:0'.
    Rules: an existing CUDA_VISIBLE_DEVICES is respected (the caller already restricted
    the process; --device indexes its visible list); if torch has already initialised
    CUDA in this process (in-process tests) the environment is left alone and the device
    kept. Returns (effective_device, info) -- info goes to run.json."""
    env = os.environ if env is None else env
    info: Dict[str, object] = {"requested": device, "cuda_visible_devices_before": env.get("CUDA_VISIBLE_DEVICES")}
    torch_mod = sys.modules.get("torch")
    if device is None:
        if torch_mod is not None:
            device = "cuda:0" if torch_mod.cuda.is_available() else "cpu"
        else:
            device = "cuda:0" if _cuda_present() else "cpu"
        info["defaulted"] = True
    if not str(device).startswith("cuda"):
        info["action"] = "cpu"
        return device, info
    idx = str(device).split(":")[1] if ":" in str(device) else "0"
    if "CUDA_VISIBLE_DEVICES" in env:
        info["action"] = "kept_env"
    elif torch_mod is not None and torch_mod.cuda.is_initialized():
        info["action"] = "cuda_already_initialised"
        log.warning("pin_visible_gpu: CUDA already initialised in this process; cannot restrict "
                    "CUDA_VISIBLE_DEVICES to %s (the 4-bit loader may touch other cards)", idx)
    else:
        env["CUDA_VISIBLE_DEVICES"] = idx
        device = "cuda:0"
        info["action"] = "pinned"
    info["effective"] = device
    info["cuda_visible_devices_after"] = env.get("CUDA_VISIBLE_DEVICES")
    return device, info


def set_current_device(device: str) -> None:
    """Make --device the CURRENT cuda device for the whole process (torch defaults to
    cuda:0: an unqualified synchronize()/'cuda' would otherwise hit an idle card)."""
    import torch
    d = torch.device(device)
    if d.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(d.index if d.index is not None else 0)


# =========================================================================== --db-name support
# Which methods --db-name actually reaches. Verified in the model sources, not assumed:
#   sice    DB-AWARE   -- model_kw['db_name'] selects canon/statistics/<db>, the per-qid Canon
#                         feature cache and the frozen maxima file (models/sice.py).
#   bao     AGNOSTIC   -- features come from the run's OWN plan JSON: BaoModel wraps
#                         evaluation/algorithms/bao/model.py, whose TreeFeaturizer
#                         (featurize.py) is fitted on those plans and reads no data file;
#                         models/bao.py imports only config/plan_text/base and never touches
#                         config.IMDB_METADATA_DIR. A stats run with --method bao is CORRECT.
#   native  AGNOSTIC   -- the plan's own root 'Total Cost' (models/native.py).
#   qf/aimai/e2e  IMDb-ONLY -- their ds_info / histograms / samples come from
#                         config.IMDB_METADATA_DIR (queryPlans/imdb by default,
#                         baseline_common.prepare_metadata_dir, models/e2e.py
#                         default_col_min_max_path, models/aimai.py DEFAULT_COL_MIN_MAX,
#                         models/qf.py load_metadata), which --db-name does NOT redirect.
DB_AWARE_METHODS = ("sice",)
DB_AGNOSTIC_METHODS = ("bao", "native")
IMDB_METADATA_METHODS = ("qf", "aimai", "e2e")


def check_db_support(method: str, db_name: str) -> None:
    """Refuse a --db-name the chosen method does not honour, instead of running it on the
    IMDb metadata and reporting the numbers as that database's .

    Silence is the danger here: qf/aimai/e2e complete normally on a stats bank and quietly
    featurize its plans with IMDb column statistics, so this is an error, not the warning
    the neighbouring --loss branch uses."""
    if not db_name or db_name == config.DB_NAME:
        return                     # default database: today's behaviour for every method
    if method in DB_AWARE_METHODS or method in DB_AGNOSTIC_METHODS:
        return
    if method in IMDB_METADATA_METHODS:
        raise ValueError(
            f"--db-name {db_name!r} is not implemented for --method {method}: it reads the IMDb "
            f"baseline metadata (col_min_max.csv / histogram_string.csv / long_df_samples.npy) "
            f"from config.IMDB_METADATA_DIR ({config.IMDB_METADATA_DIR}), which --db-name does "
            f"not redirect -- the run would complete and silently score {db_name} plans with imdb "
            f"features. Use --method {'/'.join(DB_AWARE_METHODS + DB_AGNOSTIC_METHODS)} for "
            f"db={db_name!r}, or supply {db_name} metadata and plumb it through "
            f"steering/baseline_common.py before re-enabling {method}.")
    raise ValueError(f"--db-name {db_name!r}: method {method!r} has no declared --db-name support "
                     f"(add it to harness.DB_AWARE_METHODS / DB_AGNOSTIC_METHODS / "
                     f"IMDB_METADATA_METHODS once checked)")


# =========================================================================== model factory
def make_model(method: str, **kw) -> CostModel:
    """Lazy import so a missing/broken model module only fails for its own method."""
    try:
        if method == "sice":
            from .models.sice import SiceModel as cls
        elif method == "bao":
            from .models.bao import BaoModel as cls
        elif method == "qf":
            from .models.qf import QfModel as cls
        elif method == "aimai":
            from .models.aimai import AimaiModel as cls
        elif method == "e2e":
            from .models.e2e import E2eModel as cls
        elif method == "native":
            from .models.native import NativeModel as cls
        else:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    except ImportError as e:
        raise RuntimeError(f"cost model for method {method!r} is not available "
                           f"(steering/models/{method}.py missing or failed to import): {e}") from e
    return cls(**kw)


# =========================================================================== helpers
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass


def label_scale(table: ReplayTable, pretrain_qids: Sequence[str], ceiling: str = None, ceiling_factor: float = 1.0) -> Tuple[float, float]:
    """(mini, maxi) in log-ms shared by all methods."""
    ceiling = ceiling or config.LABEL_CEILING
    labels = [table.label(q, a) for q in pretrain_qids for a in table.arms_of(q)]
    if not labels:
        raise ValueError("label_scale: no pretrain labels")
    mini = math.log(min(labels) + 0.001)
    if ceiling == "timeout":
        maxi = math.log(ceiling_factor * table.timeout_ms + 0.001)   # ceiling_factor > 1 keeps the cap away from the head's sigmoid asymptote
    elif ceiling == "pretrain":
        maxi = math.log(max(labels) + 0.001)
    else:
        raise ValueError(f"unknown label ceiling {ceiling!r}")
    if not maxi > mini:
        raise ValueError(f"degenerate label scale mini={mini} maxi={maxi}")
    return float(mini), float(maxi)


_FROM_RE = re.compile(r"\bFROM\b(.*?)(?:\bWHERE\b|;|$)", re.S | re.I)


def template_key(sql: str) -> Tuple[str, ...]:
    """Join template of a JOB-style query: sorted 'table:alias' items of its FROM list."""
    m = _FROM_RE.search(sql)
    body = m.group(1) if m else sql
    items = []
    for part in body.split(","):
        toks = [t for t in re.split(r"\s+", part.strip()) if t and t.upper() != "AS"]
        if not toks:
            continue
        table = toks[0].lower()
        alias = toks[1].lower() if len(toks) > 1 else table
        items.append(f"{table}:{alias}")
    return tuple(sorted(items))


class TemplateIndex:
    """Template ids in first-seen order over an ordered qid list; persisted as JSON."""

    def __init__(self):
        self.keys: List[Tuple[str, ...]] = []
        self.first_qid: List[str] = []
        self._id: Dict[Tuple[str, ...], int] = {}

    def add(self, qid: str, sql: str) -> int:
        k = template_key(sql)
        if k not in self._id:
            self._id[k] = len(self.keys)
            self.keys.append(k)
            self.first_qid.append(qid)
        return self._id[k]

    def get(self, sql: str) -> Optional[int]:
        return self._id.get(template_key(sql))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"keys": [list(k) for k in self.keys], "first_qid": self.first_qid}, f)

    @classmethod
    def load(cls, path: str) -> "TemplateIndex":
        t = cls()
        with open(path) as f:
            d = json.load(f)
        for k, q in zip(d["keys"], d["first_qid"]):
            k = tuple(k)
            t._id[k] = len(t.keys)
            t.keys.append(k)
            t.first_qid.append(q)
        return t


def gated_qids(table: ReplayTable, gate: str = "contiguous", max_qid: int = None) -> List[str]:
    """Stream order. 'contiguous': complete qids in numeric order up to (excluding) the
    first qid that is absent or still being collected; a qid whose 6 arm records all
    exist but which is unusable (e.g. EXPLAIN error) is skipped, not a stopper.
    'any': every complete qid in numeric order (holes ignored)."""
    if gate == "any":
        return table.complete_qids()
    if gate != "contiguous":
        raise ValueError(f"unknown gate {gate!r}")
    complete = set(table.complete_qids())
    by_int: Dict[int, str] = {}
    for q in table.arms:
        try:
            by_int[int(q)] = q
        except ValueError:
            continue
    if not by_int:
        return []
    hi = max(by_int) if max_qid is None else int(max_qid)
    out: List[str] = []
    for i in range(0, hi + 1):
        q = by_int.get(i)
        if q is None:
            break                                   # not collected yet -> stop
        if q in complete:
            out.append(q)
            continue
        if config.VARIABLE_ARMS or len(table.arms[q]) >= len(table.arm_names):   # variable arm sets: every collected qid is terminal
            log.warning("gated_qids: qid %s has all arm records but is unusable; skipped", q)
            continue                                # terminal -> skip
        break                                       # collector still working on it -> stop
    return out


def make_batches(qids: Sequence[str], size: int, max_batches: int = None,
                 single_batch: bool = False) -> List[List[str]]:
    """Cut the stream into full batches of `size` (a trailing partial batch is DROPPED).

    single_batch=True (--single-batch, evaluation mode): exactly ONE batch holding every
    qid -- `size` is ignored and nothing is dropped. Because a silently empty stream would
    evaluate zero queries, that case raises instead of returning [] (so does --max-batches 0)."""
    if single_batch:
        one = list(qids)
        if not one:
            raise ValueError("--single-batch: the stream is empty, the single evaluation batch "
                             "would hold 0 queries (check --stream-qids / --gate / the arm bank)")
        if max_batches is not None and int(max_batches) < 1:
            raise ValueError(f"--single-batch with --max-batches {max_batches} would evaluate 0 queries")
        return [one]
    b = [list(qids[i:i + size]) for i in range(0, len(qids), size)]
    if b and len(b[-1]) < size:
        b = b[:-1]
    if max_batches is not None:
        b = b[:max_batches]
    return b


def parse_qid_ranges(spec: str) -> set:
    """'0-11199,19200-19999' -> {0, ..., 11199, 19200, ..., 19999} (inclusive ranges, comma-separated;
    a bare integer is a single qid)."""
    out: set = set()
    if str(spec).startswith("@"):          # '@/path/file': the spec is read from a file (long id lists, e.g. Stack's 1,548 ranges)
        spec = open(str(spec)[1:]).read().strip()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"bad qid range {part!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    if not out:
        raise ValueError(f"empty qid range spec {spec!r}")
    return out


def split_by_ranges(ordered: Sequence[str], pretrain_spec: str, stream_spec: str
                    ) -> Tuple[List[str], List[str], set, set]:
    """Pretrain / stream qids = the gated complete qids (in their order, i.e. numeric) that fall
    inside the two explicit range specs. The specs must not overlap; qids in neither are unused."""
    pre, st = parse_qid_ranges(pretrain_spec), parse_qid_ranges(stream_spec)
    if pre & st:
        raise ValueError(f"pretrain and stream qid ranges overlap on {len(pre & st)} qids")
    pretrain = [q for q in ordered if int(q) in pre]
    stream = [q for q in ordered if int(q) in st]
    return pretrain, stream, pre, st


def val_split(qids: Sequence[str], fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    """Query-level split (never puts sibling arms on both sides)."""
    qids = list(qids)
    n_val = int(round(len(qids) * fraction))
    if n_val <= 0 or n_val >= len(qids):
        return qids, []
    rng = np.random.default_rng([seed, 0x5A17])
    perm = rng.permutation(len(qids))
    val = set(qids[i] for i in perm[:n_val])
    return [q for q in qids if q not in val], [q for q in qids if q in val]


def _finite(v) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_manifest(d: str) -> Optional[dict]:
    p = os.path.join(d, "manifest.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def publish_latest(work_dir: str, tmp_tag: str = LATEST_TMP_TAG, tag: str = LATEST_TAG,
                   bak_tag: str = LATEST_BAK_TAG) -> str:
    """Atomically make work_dir/<tmp_tag>/ the new work_dir/<tag>/: the old directory is
    renamed to <bak_tag> first, the new one renamed into place, the backup removed. At no
    point does <tag>/ hold a mix of old and new files (each rename is atomic)."""
    latest = os.path.join(work_dir, tag)
    tmp = os.path.join(work_dir, tmp_tag)
    bak = os.path.join(work_dir, bak_tag)
    if not os.path.isdir(tmp):
        raise FileNotFoundError(f"publish_latest: {tmp} missing")
    if os.path.isdir(bak):
        shutil.rmtree(bak)
    if os.path.isdir(latest):
        os.rename(latest, bak)
    os.rename(tmp, latest)
    shutil.rmtree(bak, ignore_errors=True)
    return latest


def recover_latest(work_dir: str, tag: str = LATEST_TAG, tmp_tag: str = LATEST_TMP_TAG,
                   bak_tag: str = LATEST_BAK_TAG) -> Optional[str]:
    """Undo a crash in the middle of publish_latest: an incomplete <tmp_tag>/ is discarded;
    a <bak_tag>/ left behind while <tag>/ is missing is renamed back. Returns what was done."""
    latest = os.path.join(work_dir, tag)
    tmp = os.path.join(work_dir, tmp_tag)
    bak = os.path.join(work_dir, bak_tag)
    done = None
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
        done = "removed_tmp"
    if os.path.isdir(bak):
        if not os.path.isdir(latest):
            os.rename(bak, latest)
            done = "restored_bak"
        else:
            shutil.rmtree(bak)
            done = (done or "") + "+removed_bak"
    return done


def _maxima_workload_kw(sql_by_qid: Dict[str, str], db_name: str,
                        arm_paths: Sequence[str] = None) -> Dict[str, Any]:
    """canon_feats.maxima_workload_kw for THIS run: the legacy JOB-D directory when the bank
    is that workload on the default database, the bank itself otherwise (the arm file names
    are recorded in the maxima file as its sql_source)."""
    from . import canon_feats
    src = ",".join(os.path.basename(p) for p in (arm_paths or [])) or None
    return canon_feats.maxima_workload_kw(sql_by_qid, db_name=db_name, sql_source=src)


def _resolve_sice_maxima(work_dir: str, saved_tag: Optional[str], vocab_rows: Sequence[Row],
                         db_name: str = None, arm_paths: Sequence[str] = None) -> Tuple[Dict[str, int], str]:
    """The frozen Canon maxima for a sice run: the manifest of the weights
    about to be loaded (resume 'latest' or 'pretrained') wins -- the network was trained
    with that padding -- else the persisted workload maxima of THIS database and THIS
    workload (_maxima_workload_kw: the legacy config.CANON_MAXIMA_JSON over the JOB-D
    directory for an imdb JOB-D run, the bank's own file otherwise; label-free, computed
    once and saved). The two are cross-checked when both exist."""
    from . import canon_feats
    db_name = db_name or config.db_name()
    sql_by_qid: Dict[str, str] = {}
    for r in vocab_rows:
        sql_by_qid.setdefault(r.qid, r.sql)
    stored = None
    for tag in [t for t in (saved_tag, PRETRAIN_TAG) if t]:
        m = _read_manifest(os.path.join(work_dir, tag))
        if m and m.get("maxima"):
            stored = ({k: int(v) for k, v in m["maxima"].items()}, f"manifest:{tag}")
            break
    wl = canon_feats.workload_maxima(db_name=db_name,
                                     **_maxima_workload_kw(sql_by_qid, db_name, arm_paths))
    wl_max = canon_feats.maxima_only(wl)
    if stored is not None:
        if stored[0] != wl_max:
            log.warning("Canon maxima: %s has %s but the workload maxima are %s; using the manifest's "
                        "(the weights were trained with that padding)", stored[1], stored[0], wl_max)
        return stored[0], stored[1]
    return wl_max, f"workload:{wl.get('source')}:{wl.get('path')}"


def _assert_scale(m: Optional[dict], mini: float, maxi: float, where: str) -> None:
    if not m:
        return
    for k, v in (("mini", mini), ("maxi", maxi)):
        if k in m and m[k] is not None and abs(float(m[k]) - v) > 1e-9:
            raise RuntimeError(f"label scale mismatch in {where}: {k}={m[k]} vs run {v}")


def _truncate_csv(path: str, columns: List[str], keep_batch_lt: int) -> None:
    """Keep only rows with batch < keep_batch_lt (crash between save points)."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["batch"]) < keep_batch_lt]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def _append_csv(path: str, columns: List[str], rows: List[dict]) -> None:
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()


def _load_experience(batches_csv: str, table: ReplayTable, upto_batch: int) -> List[Row]:
    """Chosen (qid, arm) rows of batches < upto_batch, in batch/qid order."""
    if not os.path.exists(batches_csv):
        return []
    with open(batches_csv, newline="") as f:
        picked = [(int(r["batch"]), r["qid"], r["arm"]) for r in csv.DictReader(f)
                  if r["chosen"] in ("True", "true", "1") and int(r["batch"]) < upto_batch]
    out = []
    for _, q, a in picked:
        out.append(Row(qid=q, arm=a, sql=table.sql(q), plan=table.plan(q, a), label_ms=table.label(q, a)))
    return out


def _fmt(x) -> str:
    return "" if x is None else repr(float(x)) if isinstance(x, (float, np.floating)) else str(x)


def _accepts_kw(fn: Callable, name: str) -> bool:
    """True when `fn` takes a keyword argument `name` (or **kwargs)."""
    import inspect
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Online plan-steering harness (one run = method x policy x seed)")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--policy", default=config.DEFAULT_POLICY, choices=list(config.POLICIES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="torch device (default cuda:0 if available else cpu)")
    p.add_argument("--out", default=os.path.join(config.STEER_ROOT, "results"), help="results root")
    p.add_argument("--run-name", default=None, help="override <method>_<policy>_s<seed>")
    p.add_argument("--model-dir", default=None, help="model work_dir (default <run_dir>/model)")
    p.add_argument("--init-from", default=None,
                   help="directory with pretrained weights+manifest (e.g. another run's model/pretrained); "
                        "copied to <model-dir>/pretrained and loaded instead of pretraining")
    p.add_argument("--pretrain-only", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from progress.json / model latest")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--batch-queries", type=int, default=config.BATCH_QUERIES)
    p.add_argument("--single-batch", action="store_true",
                   help="evaluation mode: the stream is ONE batch with EVERY gated stream qid "
                        "(--batch-queries ignored, no trailing partial batch dropped); an empty "
                        "stream raises instead of evaluating zero queries")
    p.add_argument("--no-update", action="store_true",
                   help="evaluation mode: never call model.update() after a batch (no re-featurization, "
                        "update_ms = 0.0, so model time = featurize + score); the weights are unchanged, "
                        "so no 'latest' checkpoint is written")
    p.add_argument("--score-batch", type=int, default=config.SCORE_BATCH)
    p.add_argument("--update-epochs", type=int, default=config.UPDATE_EPOCHS)
    p.add_argument("--update-lr-mode", default=config.UPDATE_LR_MODE, choices=list(config.UPDATE_LR_MODES),
                   help="stream learning-rate rule applied to EVERY method")
    p.add_argument("--n-pretrain", type=int, default=config.N_PRETRAIN_QUERIES)
    p.add_argument("--pretrain-qids", default=None,
                   help="explicit pretraining qids as inclusive ranges, e.g. '0-11199,19200-19999'; "
                        "overrides --n-pretrain (must be given together with --stream-qids)")
    p.add_argument("--stream-qids", default=None,
                   help="explicit stream qids as inclusive ranges, e.g. '11200-19199'; the stream keeps "
                        "numeric qid order and is cut into full batches of --batch-queries")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="override config.HP[method]['learning_rate'] for this run (default: the paper's value)")
    p.add_argument("--early-stop-patience", type=int, default=None,
                   help="override the uniform stopping rule (default config.PRETRAIN_EARLY_STOP_PATIENCE = 0, no early stopping)")
    p.add_argument("--early-stop-after-epoch", type=int, default=None,
                   help="first epoch at which early stopping may trigger (with --early-stop-patience)")
    p.add_argument("--pretrain-epochs", type=int, default=None,
                   help="override the paper's pretraining epochs (config.HP[method]['num_epoch']); "
                        "smoke tests only -- passed as pretrain(epochs=) when the model accepts it and "
                        "as the constructor kw pretrain_epochs (Bao)")
    p.add_argument("--val-fraction", type=float, default=config.VAL_FRACTION)
    p.add_argument("--label-ceiling", default=config.LABEL_CEILING, choices=("timeout", "pretrain"))
    p.add_argument("--ceiling-factor", type=float, default=1.0,
                   help="label ceiling = ceiling_factor x timeout (label-ceiling=timeout); >1 places the cap inside the sigmoid's range so timed-out and fast arms of one query can still be separated")
    p.add_argument("--censor-timeouts", action="store_true",
                   help="SICE: a label at the cap is a lower bound (the plan was stopped), so the pointwise term only penalises predictions BELOW the cap for those rows")
    p.add_argument("--timeout-ms", type=float, default=None,
                   help="collector statement timeout of the replay bank (charged to timed-out arms and used as the label ceiling); default config.TIMEOUT_MS (360 s). Stack banks were collected with 60 s.")
    p.add_argument("--arms-glob", default=None,
                   help="glob of arm files (default config.ARMS_GLOB filtered to jobd_arms*.jsonl); "
                        "an explicit glob is used verbatim (tests pass the pilot file)")
    p.add_argument("--gate", default="contiguous", choices=("contiguous", "any"))
    p.add_argument("--arm-set", default="bao6", choices=("bao6", "bao49"),
                   help="bao6 = the six fixed arms; bao49 = all 49 Bao hint sets, each query keeping only "
                        "its distinct plans (one record per distinct plan in --arms-glob)")
    p.add_argument("--max-qid", type=int, default=None, help="upper bound of the qid universe for the gate")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--eps", type=float, default=None, help="epsgreedy exploration probability")
    p.add_argument("--margin", type=float, default=None,
                   help="margin policy: take a non-default arm only if predicted >= this factor faster than the default")
    p.add_argument("--loss", default=config.LOSS, choices=("mse", "expectile", "pairdiff", "ranknet", "listnet", "rawmse", "rawpairdiff", "wranknet", "wpairdiff"),
                   help="SICE training criterion for pretraining and stream updates (models/losses.py); "
                        "pairdiff/ranknet/listnet add a within-query ranking term over the six arms in pretraining")
    p.add_argument("--rank-lambda", type=float, default=config.RANK_LAMBDA, help="weight of the ranking term")
    p.add_argument("--rank-temp", type=float, default=config.RANK_TEMP,
                   help="listnet: softmax temperature in natural-log runtime (1 = prob ∝ 1/runtime); ranknet: logistic scale")
    p.add_argument("--loss-tau", type=float, default=config.LOSS_TAU, help="expectile level (0.5 = symmetric)")
    p.add_argument("--loss-beta", type=float, default=config.LOSS_BETA,
                   help="runtime-weight exponent: w = clip((ms/ms_min)^beta, 1, cap); 0 = unweighted")
    p.add_argument("--loss-cap", type=float, default=config.LOSS_CAP, help="cap of the runtime weight")
    p.add_argument("--db-name", default=config.DB_NAME,
                   help="database whose Canon statistics the SICE featurizer loads "
                        "(canon/statistics/<db>); it also selects the per-qid Canon feature cache "
                        "(<data/steering/canon_feats>_<db>) and the frozen Canon maxima file "
                        "(<stem>_<db>.json). Default %(default)s = today's behaviour: the legacy "
                        "cache and maxima paths. Featurizing a query against another database's "
                        "statistics is a hard error (canon_feats.CanonForeignDatabase). "
                        "Only sice (db-aware) and bao/native (plan-only, database-independent) "
                        "accept a non-default value; qf/aimai/e2e read the IMDb metadata of "
                        "config.IMDB_METADATA_DIR and are REFUSED rather than run silently on it")
    p.add_argument("--log-level", default="INFO")
    return p


def _setup_logging(run_dir: str, level: str) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    have_file = False
    for h in list(root.handlers):
        tag = getattr(h, "_steer_run", None)
        if tag is None:
            continue
        if tag == run_dir:
            have_file = True
        else:                       # a previous in-process run: stop writing into its log
            root.removeHandler(h)
            h.close()
    if not have_file:
        fh = logging.FileHandler(os.path.join(run_dir, "harness.log"))
        fh.setFormatter(fmt)
        fh._steer_run = run_dir  # type: ignore[attr-defined]
        root.addHandler(fh)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)


# =========================================================================== run
def run(args: argparse.Namespace, model_factory: Callable[..., CostModel] = None) -> str:
    """Execute one run; returns the run directory. model_factory(method, **kw) -> CostModel
    (default make_model) lets tests inject a fake model.

    The Canon statistics database (--db-name) is selected for the DURATION of the run and
    restored afterwards (config.use_db_name): _ACTIVE_DB is a process global, so leaving it
    set would make report.py, a multi-run driver's next run, or a test resolve Canon paths
    against this run's database. Set BEFORE _run so ensure_dirs creates the per-database
    feature cache directory."""
    config.setup_sys_path()
    with config.use_db_name(getattr(args, "db_name", None) or config.DB_NAME):
        return _run(args, model_factory)


def _run(args: argparse.Namespace, model_factory: Callable[..., CostModel] = None) -> str:
    """run() with config.db_name() already selected and restored around it."""
    db_name = config.db_name()
    args.db_name = db_name
    # a --db-name the chosen method does not honour is refused HERE, before any work
    check_db_support(args.method, db_name)
    config.ensure_dirs()
    model_factory = model_factory or make_model
    # one process = one card: restrict CUDA_VISIBLE_DEVICES BEFORE torch initialises CUDA,
    # then make the (effective) device the current one for every unqualified cuda call
    args.device, device_info = pin_visible_gpu(args.device)
    seed_everything(args.seed)
    try:
        set_current_device(args.device)
    except Exception as e:  # pragma: no cover
        log.warning("set_current_device(%s) failed: %r", args.device, e)
    timer = lambda: Timer(args.device)  # noqa: E731  (synchronizes THIS run's card)
    # evaluation mode (both default False -> the online protocol above, unchanged)
    single_batch = bool(getattr(args, "single_batch", False))
    no_update = bool(getattr(args, "no_update", False))

    run_name = args.run_name or f"{args.method}_{args.policy}_s{args.seed}"
    run_dir = os.path.join(args.out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    _setup_logging(run_dir, args.log_level)
    work_dir = args.model_dir or os.path.join(run_dir, "model")
    batches_csv = os.path.join(run_dir, "batches.csv")
    timing_csv = os.path.join(run_dir, "timing.csv")
    progress_json = os.path.join(run_dir, "progress.json")
    templates_json = os.path.join(run_dir, "templates.json")
    t_run0 = time.perf_counter()

    # ---- data ------------------------------------------------------------
    config.set_arm_set(getattr(args, "arm_set", "bao6"))      # before the table and the policy are built
    log.info("arm set %s: %d arm names%s", config.ARM_SET, len(config.ARM_NAMES),
             " (per-query distinct plans)" if config.VARIABLE_ARMS else "")
    if args.arms_glob:
        paths = sorted(glob.glob(args.arms_glob))
        if not paths:
            raise FileNotFoundError(f"--arms-glob matched nothing: {args.arms_glob}")
    else:
        paths = shard_paths()
    table = ReplayTable(load_arms(paths), timeout_ms=args.timeout_ms)
    log.info("replay timeout_ms=%s (label ceiling %s)", table.timeout_ms, args.label_ceiling)
    log.info("replay: %s", table.summary())
    ordered = gated_qids(table, args.gate, args.max_qid)
    if args.pretrain_qids or args.stream_qids:
        if not (args.pretrain_qids and args.stream_qids):
            raise ValueError("--pretrain-qids and --stream-qids must be given together")
        pretrain_qids, stream_qids, pre_set, st_set = split_by_ranges(ordered, args.pretrain_qids, args.stream_qids)
        if not pretrain_qids or not stream_qids:
            raise RuntimeError("explicit qid ranges select no gated pretrain or stream qids")
        batches = make_batches(stream_qids, args.batch_queries, args.max_batches, single_batch)
        log.info("explicit qid ranges: pretrain %s -> %d gated qids of %d requested; stream %s -> %d gated "
                 "qids of %d requested -> %d batches of %d (%d gated qids in neither range)",
                 args.pretrain_qids, len(pretrain_qids), len(pre_set), args.stream_qids, len(stream_qids),
                 len(st_set), len(batches), args.batch_queries,
                 sum(1 for q in ordered if int(q) not in pre_set and int(q) not in st_set))
    else:
        if len(ordered) < args.n_pretrain:
            raise RuntimeError(f"only {len(ordered)} gated complete qids; need {args.n_pretrain} for pretraining")
        pretrain_qids = ordered[:args.n_pretrain]
        stream_qids = ordered[args.n_pretrain:]
        batches = make_batches(stream_qids, args.batch_queries, args.max_batches, single_batch)
        log.info("gated qids: %d (pretrain %d, stream %d -> %d batches of %d)",
                 len(ordered), len(pretrain_qids), len(stream_qids), len(batches), args.batch_queries)
    if single_batch:
        # belt and braces: make_batches already refuses an empty stream, so this can only
        # fire if the plan is ever built some other way -- never evaluate zero queries silently
        if len(batches) != 1 or not batches[0]:
            raise RuntimeError(f"--single-batch: expected one non-empty evaluation batch, got "
                               f"{[len(b) for b in batches]}")
        log.info("--single-batch: ONE evaluation batch of %d queries (%s..%s); --batch-queries %d "
                 "ignored, no partial batch dropped", len(batches[0]), batches[0][0], batches[0][-1],
                 args.batch_queries)
    if no_update:
        log.info("--no-update: model.update() is never called; update_ms = 0.0 and the reported "
                 "model time is featurize + score only; no 'latest' checkpoint is written")

    # vocabularies are LABEL-FREE: every qid whose six EXPLAIN-only plans exist,
    # measured or not (a superset of complete_qids)
    vocab_qids = table.plan_complete_qids()
    vocab_rows = table.rows_for(vocab_qids, with_labels=False)
    mini, maxi = label_scale(table, pretrain_qids, args.label_ceiling, getattr(args, "ceiling_factor", 1.0))
    log.info("label scale: mini=%.6f maxi=%.6f (ceiling=%s); vocab: %d qids / %d rows (label-free)",
             mini, maxi, args.label_ceiling, len(vocab_qids), len(vocab_rows))

    # ---- templates (first-seen order over pretrain + stream) ------------------
    templates = TemplateIndex.load(templates_json) if (args.resume and os.path.exists(templates_json)) \
        else TemplateIndex()
    for q in ordered:
        templates.add(q, table.sql(q))
    templates.save(templates_json)

    # ---- resume state --------------------------------------------------------
    progress = None
    if args.resume and os.path.exists(progress_json):
        with open(progress_json) as f:
            progress = json.load(f)
        _assert_scale(progress, mini, maxi, "progress.json")
        rec = recover_latest(work_dir)
        if rec:
            log.warning("resume: repaired an interrupted checkpoint publish in %s (%s)", work_dir, rec)
        stored = os.path.join(run_dir, "batches.json")
        if os.path.exists(stored):
            with open(stored) as f:
                prev = json.load(f)
            done = int(progress["next_batch"])
            if prev.get("batches", [])[:done] != batches[:done]:
                raise RuntimeError("resume: stored batch plan differs from the recomputed one "
                                   f"for the {done} completed batches")
            if prev.get("pretrain_qids") != pretrain_qids:
                raise RuntimeError("resume: pretrain qids changed")
    elif os.path.exists(progress_json):
        log.warning("progress.json exists but --resume not given: starting fresh, overwriting %s", run_dir)
        for p in (batches_csv, timing_csv, progress_json):
            if os.path.exists(p):
                os.remove(p)

    train_qids, val_qids = val_split(pretrain_qids, args.val_fraction, args.seed)
    with open(os.path.join(run_dir, "batches.json"), "w") as f:
        json.dump({"pretrain_qids": pretrain_qids, "train_qids": train_qids, "val_qids": val_qids,
                   "batches": batches, "batch_queries": args.batch_queries, "gate": args.gate}, f)

    # ---- model ---------------------------------------------------------------
    # ONE protocol for all methods, passed explicitly (never per-model defaults): the stream
    # learning-rate rule and the pretraining stopping rule
    update_lr_mode = getattr(args, "update_lr_mode", None) or config.UPDATE_LR_MODE
    es_pat = getattr(args, "early_stop_patience", None)
    es_after = getattr(args, "early_stop_after_epoch", None)
    early_stop = {"early_stop_patience": int(config.PRETRAIN_EARLY_STOP_PATIENCE if es_pat is None else es_pat),
                  "early_stop_after_epoch": int(config.PRETRAIN_EARLY_STOP_AFTER_EPOCH if es_after is None else es_after)}
    lr_over = getattr(args, "learning_rate", None)
    if lr_over is not None:                 # per-run override of the method's paper learning rate (validation sweeps)
        config.HP[args.method] = dict(config.HP[args.method], learning_rate=float(lr_over))
        log.info("learning rate override for %s: %s", args.method, lr_over)
    model_kw = {"update_lr_mode": update_lr_mode, **early_stop}
    pre_epochs = getattr(args, "pretrain_epochs", None)
    if pre_epochs is not None:
        model_kw["pretrain_epochs"] = int(pre_epochs)
    maxima_source = None
    if args.method == "sice":
        saved_tag = progress.get("saved_tag", LATEST_TAG) if (progress is not None and int(progress["next_batch"]) > 0) else None
        maxima, maxima_source = _resolve_sice_maxima(work_dir, saved_tag, vocab_rows, db_name=db_name,
                                                     arm_paths=paths)
        model_kw["maxima"] = maxima
        model_kw["cache_qids"] = set(pretrain_qids)     # disk cache only for the pretrain set
        model_kw["db_name"] = db_name                  # Canon statistics database (--db-name)
        from . import canon_feats as _cf
        log.info("sice Canon maxima %s from %s (db=%s, statistics %s, cache %s)", maxima, maxima_source,
                 db_name, _cf.statistics_dir(db_name), _cf.default_cache_dir(db_name))
    if args.method in ("sice", "bao", "qf", "aimai", "e2e"):
        from .models.losses import RANK_MODES
        loss_name = getattr(args, "loss", config.LOSS)
        if args.method != "sice" and loss_name != "mse" and loss_name not in RANK_MODES:
            log.warning("--loss %s is only implemented for --method sice; %s keeps MSE", loss_name, args.method)
            loss_name = "mse"
        model_kw.update(loss=loss_name, loss_tau=getattr(args, "loss_tau", config.LOSS_TAU),
                        loss_beta=getattr(args, "loss_beta", config.LOSS_BETA), loss_cap=getattr(args, "loss_cap", config.LOSS_CAP),
                        rank_lambda=getattr(args, "rank_lambda", config.RANK_LAMBDA), rank_temp=getattr(args, "rank_temp", config.RANK_TEMP),
                        censor_ms=(table.timeout_ms if getattr(args, "censor_timeouts", False) else None))
        if model_kw["loss"] != "mse":
            log.info("%s criterion: %s tau=%s beta=%s cap=%s rank_lambda=%s rank_temp=%s", args.method, model_kw["loss"],
                     model_kw["loss_tau"], model_kw["loss_beta"], model_kw["loss_cap"], model_kw["rank_lambda"], model_kw["rank_temp"])
    elif getattr(args, "loss", config.LOSS) != config.LOSS:
        log.warning("--loss is not implemented for --method %s; it keeps its own criterion", args.method)
    model = model_factory(args.method, work_dir=work_dir, device=args.device, seed=args.seed,
                          mini=mini, maxi=maxi, vocab_rows=vocab_rows, **model_kw)
    policy_kw = {}
    if args.policy == "epsgreedy" and args.eps is not None:
        policy_kw["eps"] = args.eps
    if args.policy == "margin":
        policy_kw["scale"] = float(maxi) - float(mini)
        if args.margin is not None:
            policy_kw["margin"] = args.margin
    policy = bandit.make_policy(args.policy, seed=args.seed, **policy_kw)
    run_meta = {"args": vars(args), "run_dir": run_dir, "work_dir": work_dir, "method": args.method,
                "db_name": db_name,
                "policy": policy.describe(), "seed": args.seed, "device": args.device, "device_info": device_info,
                "update_lr_mode": update_lr_mode, "pretrain_early_stop": early_stop,
                "pretrain_epochs": pre_epochs if pre_epochs is not None else config.HP.get(args.method, {}).get("num_epoch"),
                "pretrain_qid_ranges": args.pretrain_qids, "stream_qid_ranges": args.stream_qids,
                "single_batch": single_batch, "no_update": no_update,
                "arm_set": config.ARM_SET, "variable_arms": config.VARIABLE_ARMS,
                "mini": mini, "maxi": maxi, "n_pretrain": len(pretrain_qids), "n_train_qids": len(train_qids),
                "n_val_qids": len(val_qids), "n_stream": len(stream_qids), "n_batches": len(batches),
                "n_vocab_qids": len(vocab_qids), "n_vocab_rows": len(vocab_rows), "vocab_label_free": True,
                "canon_maxima": model_kw.get("maxima"), "canon_maxima_source": maxima_source,
                "loss_cfg": getattr(model, "loss_cfg", None),
                "arm_files": paths, "n_templates": len(templates.keys),
                "replay": table.summary()}
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(run_meta, f, indent=1, default=str)

    # ---- pretrain or load ------------------------------------------------------
    pre_dir = os.path.join(work_dir, PRETRAIN_TAG)
    loaded_tag = PRETRAIN_TAG          # the tag whose weights this run scores with (--no-update)
    if progress is not None and int(progress["next_batch"]) > 0:
        saved_tag = progress.get("saved_tag", LATEST_TAG)
        loaded_tag = saved_tag
        latest = os.path.join(work_dir, saved_tag)
        m_latest = _read_manifest(latest)
        _assert_scale(m_latest, mini, maxi, latest)
        # the checkpoint must be the one progress.json describes: every model counts
        # update() calls in n_updates, one per completed batch (a --no-update run performs
        # none, so its progress.json points at the tag it loaded and this count is not tied
        # to the batch index)
        if not no_update and m_latest is not None and m_latest.get("n_updates") is not None \
                and int(m_latest["n_updates"]) != int(progress["next_batch"]):
            raise RuntimeError(f"resume: {latest} manifest n_updates={m_latest['n_updates']} != "
                               f"progress next_batch={progress['next_batch']} (torn checkpoint?)")
        if m_latest is not None and m_latest.get("update_lr_mode") not in (None, update_lr_mode):
            raise RuntimeError(f"resume: {latest} was trained with update_lr_mode="
                               f"{m_latest.get('update_lr_mode')!r}, run uses {update_lr_mode!r}")
        with timer() as t:
            model.load(saved_tag)
        log.info("resume: loaded %s (%.0f ms), next batch %d", latest, t.ms, progress["next_batch"])
    elif _read_manifest(pre_dir) is not None:
        _assert_scale(_read_manifest(pre_dir), mini, maxi, pre_dir)
        with timer() as t:
            model.load(PRETRAIN_TAG)
        log.info("loaded pretrained weights from %s (%.0f ms)", pre_dir, t.ms)
    elif args.init_from:
        src = args.init_from
        if _read_manifest(src) is None:
            raise FileNotFoundError(f"--init-from {src}: no manifest.json")
        _assert_scale(_read_manifest(src), mini, maxi, src)
        if os.path.exists(pre_dir):
            shutil.rmtree(pre_dir)
        shutil.copytree(src, pre_dir)
        model.load(PRETRAIN_TAG)
        log.info("initialised from %s", src)
    else:
        train_rows = table.rows_for(train_qids, with_labels=True)
        val_rows = table.rows_for(val_qids, with_labels=True)
        log.info("pretraining on %d rows (%d qids), val %d rows (%d qids)",
                 len(train_rows), len(train_qids), len(val_rows), len(val_qids))
        pre_kw = {}
        if pre_epochs is not None and _accepts_kw(model.pretrain, "epochs"):
            pre_kw["epochs"] = int(pre_epochs)
        for k, v in early_stop.items():            # the uniform stopping rule, when pretrain() takes it
            if _accepts_kw(model.pretrain, k):
                pre_kw[k] = v
        with timer() as t:
            stats = model.pretrain(train_rows, val_rows, **pre_kw)
        saved = model.save(PRETRAIN_TAG)
        _assert_scale(_read_manifest(saved), mini, maxi, saved)
        with open(os.path.join(run_dir, "pretrain.json"), "w") as f:
            json.dump({"pretrain_ms": t.ms, "n_train_rows": len(train_rows), "n_val_rows": len(val_rows),
                       "mini": mini, "maxi": maxi, "stats": stats, "saved": saved,
                       "early_stop": early_stop, "update_lr_mode": update_lr_mode,
                       "epochs_run": (stats or {}).get("epochs_run") if isinstance(stats, dict) else None},
                      f, indent=1, default=str)
        log.info("pretraining done in %.1f s -> %s", t.ms / 1000.0, saved)
    if args.pretrain_only:
        log.info("--pretrain-only: done")
        return run_dir

    # ---- stream --------------------------------------------------------------
    start = int(progress["next_batch"]) if progress is not None else 0
    _truncate_csv(batches_csv, BATCH_COLUMNS, start)
    _truncate_csv(timing_csv, TIMING_COLUMNS, start)
    experience: List[Row] = _load_experience(batches_csv, table, start)
    if progress is not None and progress.get("n_experience") is not None \
            and int(progress["n_experience"]) != len(experience):
        raise RuntimeError(f"resume: experience length {len(experience)} != progress {progress['n_experience']}")
    log.info("stream: batches %d..%d, experience %d rows", start, len(batches) - 1, len(experience))

    predicts_ms = bool(getattr(model, "predicts_ms", True))

    def save_progress(next_batch: int) -> None:
        # write into latest.tmp/, then swap directories (publish_latest) so latest/ is
        # never a mix of old and new files; progress.json is written last.
        # --no-update never called update(), so the weights are still exactly the loaded
        # ones: no checkpoint is written and progress.json keeps pointing at that tag.
        with timer() as t:
            if not no_update:
                model.save(LATEST_TMP_TAG)
                m_new = _read_manifest(os.path.join(work_dir, LATEST_TMP_TAG))
                if m_new is not None and m_new.get("n_updates") is not None and int(m_new["n_updates"]) != next_batch:
                    raise RuntimeError(f"checkpoint manifest n_updates={m_new['n_updates']} != next_batch={next_batch}")
                publish_latest(work_dir)
        prog = {"next_batch": next_batch, "n_experience": len(experience), "mini": mini, "maxi": maxi,
                "saved_tag": loaded_tag if no_update else LATEST_TAG, "save_ms": t.ms, "updated_at": time.time(),
                "update_lr_mode": update_lr_mode}
        if no_update:
            prog["no_update"] = True
            prog["single_batch"] = single_batch
        with open(progress_json + ".tmp", "w") as f:
            json.dump(prog, f, indent=1)
        os.replace(progress_json + ".tmp", progress_json)
        if no_update:
            log.info("no checkpoint written (--no-update: weights unchanged, tag %s) + progress "
                     "(next_batch=%d)", loaded_tag, next_batch)
        else:
            log.info("saved %s + progress (next_batch=%d, %.0f ms)", LATEST_TAG, next_batch, t.ms)

    def _lr_json(ustats) -> str:
        v = None
        try:
            v = model.current_lr()
        except Exception:  # pragma: no cover
            v = None
        if v is None and isinstance(ustats, dict):
            v = ustats.get("lr", ustats.get("lr_after"))
        return "" if v is None else json.dumps(v)

    for b in range(start, len(batches)):
        qids = batches[b]
        t_wall0 = time.perf_counter()
        rows = table.rows_for(qids, with_labels=False)
        model.timings = {}
        with timer() as t_score:
            preds = model.score(rows, batch_size=args.score_batch)
        preds = list(preds)
        if len(preds) != len(rows):
            raise RuntimeError(f"score() returned {len(preds)} predictions for {len(rows)} rows")
        feat_ms = _finite(model.timings.get("featurize_ms")) if isinstance(model.timings, dict) else None
        sc_ms = _finite(model.timings.get("score_ms")) if isinstance(model.timings, dict) else None
        if feat_ms is None:
            feat_ms = 0.0
        if sc_ms is None:
            sc_ms = max(t_score.ms - feat_ms, 0.0)

        scores_by_qid: Dict[str, Dict[str, Optional[float]]] = {q: {} for q in qids}
        for r, p in zip(rows, preds):
            scores_by_qid[r.qid][r.arm] = _finite(p)
        score_chunk = model.timings.get("score_chunk") if isinstance(model.timings, dict) else None
        with timer() as t_pol:
            chosen = policy.choose(scores_by_qid, batch_idx=b)
        fallback = set(policy.last_fallback)
        explore = set(policy.last_explore)

        new_exp: List[Row] = []
        for q in qids:
            a = chosen[q]
            new_exp.append(Row(qid=q, arm=a, sql=table.sql(q), plan=table.plan(q, a), label_ms=table.label(q, a)))
        experience.extend(new_exp)
        newest = experience[-len(qids):]
        if no_update:
            # model.update() is NOT called at all -- not even with epochs=0, which would still
            # re-featurize the chosen rows inside the update timer and inflate the model time
            # this experiment measures. No update rows are prepared either.
            upd_rows: List[Row] = []
            ustats = {"skipped": "no_update"}
            upd_ms = 0.0
        else:
            upd_rows = policy.update_rows(newest, b)
            with timer() as t_upd:
                ustats = model.update(upd_rows, args.update_epochs)
            upd_ms = t_upd.ms

        # ---- rows --------------------------------------------------------------
        out_rows = []
        sum_rep = sum_def = sum_best = sum_plan = 0.0
        for q in qids:
            a_ch = chosen[q]
            rep = table.label(q, a_ch)
            d_ms = table.default_ms(q)
            b_arm = table.best_arm(q)
            b_ms = table.label(q, b_arm)
            pl = table.planning_ms(q)
            sum_rep += rep
            sum_def += d_ms
            sum_best += b_ms
            sum_plan += pl
            tid = templates.get(table.sql(q))
            for a in table.arms_of(q):
                pn = scores_by_qid[q].get(a)
                pm = None
                if pn is not None and predicts_ms:
                    pm = _finite(model.unnormalize([pn])[0])
                out_rows.append({
                    "batch": b, "qid": q, "arm": a,
                    "pred_norm": _fmt(pn), "pred_ms": _fmt(pm),
                    "chosen": a == a_ch, "replayed_ms": _fmt(rep), "default_ms": _fmt(d_ms),
                    "best_ms": _fmt(b_ms), "best_arm": b_arm, "planning_ms": _fmt(pl),
                    "arm_ms": _fmt(table.label(q, a)), "template": "" if tid is None else tid,
                    "unscorable": pn is None, "fallback": q in fallback, "explore": q in explore,
                    "timed_out": table.timed_out(q, a),
                })
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        trow = {"batch": b, "n_queries": len(qids), "n_candidates": len(rows),
                "featurize_ms": _fmt(feat_ms), "score_ms": _fmt(sc_ms), "score_total_ms": _fmt(t_score.ms),
                "update_ms": _fmt(upd_ms), "model_ms": _fmt(t_score.ms + upd_ms),
                "planning_ms": _fmt(sum_plan), "policy_ms": _fmt(t_pol.ms), "wall_ms": _fmt(wall_ms),
                "n_update_rows": len(upd_rows), "n_fallback": len(fallback), "n_explore": len(explore),
                "replayed_ms": _fmt(sum_rep), "default_ms": _fmt(sum_def), "best_ms": _fmt(sum_best),
                "lr": _lr_json(ustats), "score_chunk": "" if score_chunk is None else int(score_chunk)}
        _append_csv(batches_csv, BATCH_COLUMNS, out_rows)
        _append_csv(timing_csv, TIMING_COLUMNS, [trow])
        log.info("batch %d/%d: replayed %.1fs default %.1fs best %.1fs | score %.0f ms (feat %.0f) "
                 "update %.0f ms | fallback %d explore %d | %s",
                 b + 1, len(batches), sum_rep / 1e3, sum_def / 1e3, sum_best / 1e3, t_score.ms, feat_ms,
                 upd_ms, len(fallback), len(explore), json.dumps(ustats, default=str)[:200])

        last = b + 1 == len(batches)
        if last or (args.save_every > 0 and (b + 1) % args.save_every == 0):
            save_progress(b + 1)

    if start >= len(batches):
        log.info("nothing to do: %d batches already completed", start)

    run_meta["wall_s"] = time.perf_counter() - t_run0
    run_meta["completed_batches"] = len(batches)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(run_meta, f, indent=1, default=str)
    return run_dir


def main(argv: Sequence[str] = None, model_factory: Callable[..., CostModel] = None) -> str:
    args = build_parser().parse_args(argv)
    return run(args, model_factory=model_factory)


if __name__ == "__main__":
    main()
