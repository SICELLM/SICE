"""Shared constants, paths and sys.path setup for the end-to-end plan-selection harness.

Inputs live under data/plan_selection/: the plan banks (<workload>_arms49.jsonl, one record per
distinct plan of Bao's 49 hint sets, built by bank_to_records.py), arms_bao49.json and splits/.
Run outputs (results/, Canon feature caches, frozen Canon maxima) are written there as well.
"""
import contextlib
import os
import sys
from typing import Optional

SICE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPERIMENTS = os.path.join(SICE_ROOT, "experiments")
EVALUATION = os.path.join(SICE_ROOT, "evaluation")
STEER_ROOT = os.path.join(SICE_ROOT, "data", "plan_selection")
ARMS_GLOB = os.path.join(STEER_ROOT, "jobd_arms*.jsonl")
WORKLOAD_DIR = os.path.join(SICE_ROOT, "data", "workloads", "job_d")
# Baseline metadata (col_min_max.csv, histogram_string.csv, long_df_samples.npy)
# shipped with the paper's IMDb plans; qf/e2e/aimai need them.
# STEER_IMDB_METADATA_DIR points the baselines at another database's metadata (Stack:
# data/plan_selection/metadata_stack, see run_plan_selection.sh).
IMDB_METADATA_DIR = os.environ.get("STEER_IMDB_METADATA_DIR") or os.path.join(SICE_ROOT, "queryPlans", "imdb")

DB_NAME = "imdb"              # DEFAULT database; Canon statistics: canon/statistics/imdb
# The ACTIVE database (harness --db-name). None = DB_NAME, i.e. every run configuration that
# does not pass --db-name behaves exactly as before. Read it through db_name(), never directly:
# it selects the Canon statistics directory (canon/statistics/<db>), the per-qid Canon feature
# cache (canon_cache_dir) and the frozen Canon maxima file (canon_maxima_path).
_ACTIVE_DB = None
ARM_NAMES = ["default", "no_nestloop", "no_indexscan+mergejoin",
             "no_nestloop+mergejoin+indexscan", "no_hashjoin", "no_mergejoin"]
N_ARMS = len(ARM_NAMES)
# Arm set (harness --arm-set). "bao6" = the six arms above, every query has all six. "bao49" = all 49
# Bao hint sets (data/hint_arms49/arms_bao49.json); each query keeps only its DISTINCT plans, so a query
# has its own subset of ARM_NAMES (VARIABLE_ARMS) and N_ARMS is None (no fixed group size).
ARM_SET = "bao6"
VARIABLE_ARMS = False
ARMS49_JSON = os.path.join(STEER_ROOT, "arms_bao49.json")


def set_arm_set(name: str) -> None:
    """Switch the module-level arm list before any ReplayTable / policy is built."""
    global ARM_NAMES, N_ARMS, ARM_SET, VARIABLE_ARMS
    if name == "bao6":
        ARM_NAMES = ["default", "no_nestloop", "no_indexscan+mergejoin",
                     "no_nestloop+mergejoin+indexscan", "no_hashjoin", "no_mergejoin"]
        N_ARMS, VARIABLE_ARMS = len(ARM_NAMES), False
    elif name == "bao49":
        import json
        names = [s["name"] for s in json.load(open(ARMS49_JSON))]
        assert len(names) == 49 and names[0] == "default", names[:3]
        ARM_NAMES, N_ARMS, VARIABLE_ARMS = names, None, True
    else:
        raise ValueError(f"unknown arm set {name!r}")
    ARM_SET = name


TIMEOUT_MS = 360_000         # collector statement_timeout; timed-out arms are charged this
N_PRETRAIN_QUERIES = 1000     # first 1,000 complete qids (file order)
BATCH_QUERIES = 100           # stream batch size
SCORE_BATCH = 60              # candidate plans per forward pass
PRETRAIN_EPOCHS = 30
UPDATE_EPOCHS = 3             # epochs per incremental update on the newest 100
VAL_FRACTION = 0.1            # query-level validation split for pretraining
LABEL_FIELD = "exec_ms"       # PostgreSQL 'Execution Time' of the executed arm (same for all methods)
# Label scale for every method: min over pretrain labels .. TIMEOUT_MS (known a priori, no leakage).
LABEL_CEILING = "timeout"     # "timeout" | "pretrain"

# Stream-phase learning-rate rule, the SAME for every method:
#   "hold"     = the learning rates stay where pretraining left them (Bao has no scheduler,
#                so this is the only rule all five models can implement identically);
#   "continue" = the persistent StepLR(20, 0.9) / LambdaLR keeps stepping once per update
#                epoch (Bao gets an equivalent StepLR over its Adam).
UPDATE_LR_MODE = "hold"
UPDATE_LR_MODES = ("hold", "continue")
# Pretraining stopping rule, the SAME for every method: fixed PRETRAIN_EPOCHS,
# no early stopping (patience 0). run_baselines.sh's 5/20 rule is NOT used here.
PRETRAIN_EARLY_STOP_PATIENCE = 0
PRETRAIN_EARLY_STOP_AFTER_EPOCH = 0
# Frozen Canon slot maxima over ALL workload SQL (label-free), persisted once.
# This is the path of the DEFAULT database (stamped db='imdb'); use canon_maxima_path(db)
# to get the file of the active database.
CANON_MAXIMA_JSON = os.path.join(STEER_ROOT, "jobd_canon_maxima.json")

METHODS = ("sice", "bao", "qf", "aimai", "e2e")
POLICIES = ("greedy", "bootstrap", "epsgreedy", "margin")
DEFAULT_POLICY = "greedy"
EPS_GREEDY = 0.1
MARGIN_RATIO = 1.5      # margin policy: leave the default plan unless predicted >= 1.5x faster

# Training criterion of the SICE model (models/losses.py). 'mse' = the paper's. 'expectile' =
# asymmetric squared error (tau-expectile: under-predictions weighted 2*tau, over-predictions
# 2*(1-tau)) with runtime weights clip((ms/ms_min)^beta, 1, cap).
# steering is hurt by the under-predicted tail on hinted plans; regret is paid in seconds.
LOSS = "mse"
LOSS_TAU = 0.8
LOSS_BETA = 0.5
LOSS_CAP = 20.0
# Grouped ranking criteria ('pairdiff' | 'ranknet' | 'listnet', models/losses.py): MSE +
# RANK_LAMBDA * rank term over the six sibling plans of a query; pretraining batches are then
# whole groups (GroupedBatchSampler). Stream updates have one executed arm per query -> MSE only.
RANK_LAMBDA = 1.0
RANK_TEMP = None        # None = mode default (listnet 1.0 = probability ∝ 1/runtime; ranknet 0.05)

# Paper hyperparameters (run_main.sh / run_baselines.sh)
HP = {
    "sice": dict(learning_rate=1e-4, batch_size=24, hid_units=2048, num_epoch=PRETRAIN_EPOCHS,
                 # SICE backbone: SICE_BACKBONE (env) selects it, e.g. google/bert_uncased_L-4_H-768_A-12
                 model_name=os.environ.get("SICE_BACKBONE", "sentence-transformers/all-MiniLM-L12-v2")),
    "bao": dict(learning_rate=1e-3, batch_size=16, num_epoch=PRETRAIN_EPOCHS),
    "qf": dict(learning_rate=1e-3, batch_size=64, hid_units=256, num_epoch=PRETRAIN_EPOCHS),
    "aimai": dict(learning_rate=1e-4, batch_size=64, hid_units=256, num_epoch=PRETRAIN_EPOCHS),
    "e2e": dict(learning_rate=1e-3, batch_size=64, hid_units=256, num_epoch=PRETRAIN_EPOCHS),
}

SICE_TRAIN_ARGV = [
    "--dat_paths_train", "../queryPlans/jobd/postgres/", "--dat_path_test", "../queryPlans/jobd/postgres/",
    "--db", "postgres", "--workloads_train", "jobd", "--workload_test", "jobd",
    "--algo", "llm_price_finetune", "--llm_mode", "lora",
    "--model_name", HP["sice"]["model_name"],
    "--learning_rate", str(HP["sice"]["learning_rate"]), "--batch_size", str(HP["sice"]["batch_size"]),
    "--hid_units", str(HP["sice"]["hid_units"]), "--train_ratio", "1.0",
    "--num_epoch", str(PRETRAIN_EPOCHS), "--seed", "42", "--quantification", "4-bit",
    "--canon", "--canon_or", "--price_random_init",
    "--n_cross_layers", "2", "--cross_attn_direction", "one", "--unified_window_pool",
    "--checkpoint_interval", "0",
]


def db_name() -> str:
    """The active Canon statistics database: DB_NAME unless set_db_name() selected another."""
    return _ACTIVE_DB or DB_NAME


def active_db_name() -> Optional[str]:
    """The RAW module global: None when nothing selected a database (i.e. db_name() == DB_NAME
    by default, not by an explicit choice). Only use_db_name() needs this distinction."""
    return _ACTIVE_DB


def set_db_name(db: str = None) -> str:
    """Select the database for the whole process (harness --db-name). None/'' restores DB_NAME."""
    global _ACTIVE_DB
    db = (db or DB_NAME).strip()
    if not db or db in (".", "..") or "/" in db or "\\" in db or os.path.sep in db:
        raise ValueError(f"invalid --db-name {db!r} (a single Canon statistics directory name)")
    _ACTIVE_DB = db
    return _ACTIVE_DB


@contextlib.contextmanager
def use_db_name(db: str = None):
    """Select the Canon statistics database for the duration of a block and RESTORE whatever
    was selected before (including 'nothing selected').

    _ACTIVE_DB is a process global: without this, a --db-name stats run would leave every
    later Canon path resolution in the same interpreter (report.py, the next run of a
    multi-run driver, a test) pointing at stats. Yields the active name."""
    global _ACTIVE_DB
    prev = _ACTIVE_DB
    try:
        yield set_db_name(db)
    finally:
        _ACTIVE_DB = prev


def canon_maxima_path(db: str = None, tag: str = None) -> str:
    """Frozen Canon maxima file of `db`. The DEFAULT database keeps the legacy path
    (CANON_MAXIMA_JSON, stamped db='imdb'), every other database gets <stem>_<db>.json,
    so a stats run can never recompute over -- and poison -- the imdb file.

    `tag` names a workload OTHER than the .sql directory (a replay bank, whose qids are its
    own): <stem>[_<db>]_<tag>.json. Without a tag the path is exactly the legacy one, so the
    published JOB-D file keeps being found at data/steering/jobd_canon_maxima.json."""
    db = db or db_name()
    suffix = "" if db == DB_NAME else f"_{db}"
    if tag:
        if "/" in tag or "\\" in tag or os.path.sep in tag:
            raise ValueError(f"invalid workload tag {tag!r} (a filename fragment, not a path)")
        suffix += f"_{tag}"
    if not suffix:
        return CANON_MAXIMA_JSON
    stem, ext = os.path.splitext(CANON_MAXIMA_JSON)
    return f"{stem}{suffix}{ext}"


def canon_cache_dir(db: str = None) -> str:
    """Per-qid raw Canon feature cache of `db`: the legacy directory for the DEFAULT database,
    <dir>_<db> for any other (features of different databases are NOT interchangeable)."""
    db = db or db_name()
    base = os.path.join(STEER_ROOT, "canon_feats")
    return base if db == DB_NAME else f"{base}_{db}"


def setup_sys_path():
    """Make sice_lib / utilsLLM / utilsTrain / trainer / feature_extractor / algorithms importable
    exactly as train.py does (utilsTrain.py:19-26 adds evaluation/ and algorithms/bao)."""
    for p in (SICE_ROOT, EXPERIMENTS, EVALUATION, os.path.join(EVALUATION, "algorithms", "bao"),
              os.path.join(EVALUATION, "algorithms")):
        if p not in sys.path:
            sys.path.insert(0, p)


def ensure_dirs():
    for d in ("canon_feats", "models", "results", "logs"):
        os.makedirs(os.path.join(STEER_ROOT, d), exist_ok=True)
    os.makedirs(canon_cache_dir(), exist_ok=True)   # no-op for the default database


def n_workload_queries(workload_dir: str = None) -> int:
    """Number of .sql files of the workload (JOB-D: 20,000; the directory also holds a
    README.md)."""
    d = workload_dir or WORKLOAD_DIR
    return sum(1 for f in os.listdir(d) if f.endswith(".sql"))
