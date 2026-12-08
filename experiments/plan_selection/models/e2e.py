"""End-to-End cost model (Sun & Li, "e2e_cost" baseline) for the online steering harness.

Reproduces the repo's training path (train.py:700-705, utilsTrain.py:666-686/731-755,
evaluation/trainer.train) on rows built from EXPLAIN-only plans:

  * ds_info    = feature_extractor.DatasetInfo: columns from col_min_max.csv (REQUIRED for
                 Constants.column_total_num), vocabularies from construct_from_plans over the
                 label-free vocab rows, cost_norm OVERRIDDEN with the frozen (mini, maxi)
                 (construct_from_plans on EXPLAIN-only roots gives mini == maxi -> NaN labels).
  * encoding   = ONE e2e_dataset.Encoding(ds_info) kept alive for the whole run (the repo builds a
                 fresh one per split; indices would differ between pretrain/score/update).
  * constants  = e2e_dataset.Constants(ds_info) cached on ds_info.constants.
  * model      = nn.Sequential(E2E_model(32, 64, 64, ds_info), trainer.Prediction(32, hid_units)).
  * pretrain / update = trainer.train(record=False) with a PERSISTENT Adam(lr) + StepLR(20, 0.9).
  * score      = model.eval() (BatchNorm1d!) + no_grad, model[1](model[0](batch).float()).

Hard vocabulary ceilings of the featurizer (e2e_dataset.py:85/98/120-121/154) are pre-checked
per row (`check_trees`); a row that would overflow is never handed to E2E_Dataset, gets None
from score() (harness falls back to the default arm) and is skipped by update().
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import pickle
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .. import config, plan_text
from .base import CostModel, HeldScheduler, Row, Timer, check_update_lr_mode
from .losses import GroupedRankLoss, baseline_criterion, grouped_sampler

try:  # shared with qf / aimai; e2e keeps a private fallback for build_ds_info
    from .. import baseline_common as _bc
except ImportError:  # pragma: no cover
    _bc = None

log = logging.getLogger("steering.e2e")

JOIN_TYPES = ("Hash Join", "Merge Join", "Nested Loop")      # e2e_dataset.encode_node:157
PASS_TYPES = ("Materialize", "BitmapAnd", "Result")          # e2e_dataset.encode_node:155
# vocabulary kind -> Encoding dict attribute; ceilings come from Constants (see _ceilings)
_VOCAB_DICTS = {"type": "type2idx", "col": "col2idx", "op": "op2idx",
                "table": "table2idx", "index": "index2idx"}
_ENCODE_FN = {"type": "encode_type", "col": "encode_col", "op": "encode_op",
              "table": "encode_table", "index": "encode_index"}

E2E_HIDDEN = 32          # train.py:702 input_dim / E2E_model hidden_dim
E2E_HID = 64             # E2E_model hid_dim
E2E_MID = 64             # E2E_model middle_result_dim (unused by the model)
MAX_NODE = 35            # utilsTrain.py:673 (stored, never used by E2E_Dataset)


# --------------------------------------------------------------------------- repo imports
_R = None


def repo():
    """Lazy import of the repo modules (train.py-relative sys.path)."""
    global _R
    if _R is None:
        config.setup_sys_path()
        import feature_extractor
        import trainer
        from algorithms.e2e_cost import e2e_dataset, e2e_model
        from dataset_utils import get_col_min_max
        from utils import Normalizer
        _R = types.SimpleNamespace(feature_extractor=feature_extractor, trainer=trainer,
                                   e2e_dataset=e2e_dataset, e2e_model=e2e_model,
                                   get_col_min_max=get_col_min_max, Normalizer=Normalizer)
    return _R


def default_col_min_max_path() -> str:
    """data/steering/metadata/col_min_max.csv if the harness materialised it, else the paper's
    IMDb metadata (config.IMDB_METADATA_DIR)."""
    local = os.path.join(config.STEER_ROOT, "metadata", "col_min_max.csv")
    if os.path.exists(local):
        return local
    return os.path.join(config.IMDB_METADATA_DIR, "col_min_max.csv")


# --------------------------------------------------------------------------- ds_info
def _build_ds_info_private(vocab_rows: Sequence[Row], col_min_max_path: str, mini: float, maxi: float):
    """DatasetInfo({}) + get_columns(col_min_max.csv) + construct_from_plans(label-free trees)
    + explicit cost_norm = Normalizer(mini, maxi). Trees are built one at a time (generator) so
    a 120k-row vocabulary does not need to be resident at once."""
    import pandas as pd
    R = repo()
    ds_info = R.feature_extractor.DatasetInfo({})
    ds_info.get_columns(R.get_col_min_max(pd.read_csv(col_min_max_path)))
    with contextlib.redirect_stdout(io.StringIO()):
        ds_info.construct_from_plans(plan_text.tree(r.plan) for r in vocab_rows)
    ds_info.cost_norm = R.Normalizer(float(mini), float(maxi))
    return ds_info


def build_ds_info(vocab_rows: Sequence[Row], col_min_max_path: str, mini: float, maxi: float):
    """baseline_common.build_ds_info(vocab_rows, mini, maxi, col_min_max_csv=path) when that
    module is importable (the SAME ds_info recipe qf/aimai use), else the private equivalent
    above. Either way: cost_norm == Normalizer(mini, maxi), .columns from the CSV,
    .constants = e2e_dataset.Constants(ds_info) cached (utilsTrain.py:669-670)."""
    R = repo()
    fn = getattr(_bc, "build_ds_info", None) if _bc is not None else None
    ds_info = None
    if fn is not None:
        try:
            ds_info = fn(vocab_rows, mini, maxi, col_min_max_csv=col_min_max_path)
        except TypeError as e:  # signature drift: fall back rather than fail
            log.warning("baseline_common.build_ds_info signature mismatch (%s); using private builder", e)
            ds_info = None
    if ds_info is None:
        ds_info = _build_ds_info_private(vocab_rows, col_min_max_path, mini, maxi)
    if not ds_info.columns:
        raise ValueError("ds_info.columns is empty: col_min_max.csv is required for e2e "
                         "(Constants.column_total_num = len(columns) + 5)")
    cn = ds_info.cost_norm
    if cn is None or not np.isclose(cn.mini, mini) or not np.isclose(cn.maxi, maxi):
        ds_info.cost_norm = R.Normalizer(float(mini), float(maxi))
    if not hasattr(ds_info, "constants"):
        ds_info.constants = R.e2e_dataset.Constants(ds_info)
    return ds_info


def _ceilings(constants) -> Dict[str, int]:
    """Maximum number of entries (including the 'NA' slot) each Encoding dict may hold before
    e2e_dataset indexes past a one-hot vector (IndexError)."""
    return {"type": constants.operator_len,               # encode_node:141/154
            "col": constants.column_total_num,            # encode_condition_op:85/98
            "op": constants.compare_ops_total_num,        # encode_condition_op:88/104
            "table": constants.extra_info_num,            # encode_node:142/168
            "index": constants.extra_info_num}


class EncodeError(ValueError):
    """A tree the repo featurizer cannot encode (would raise inside E2E_Dataset)."""


def plan_events(tree) -> Tuple[List[Tuple[str, Any]], int]:
    """Mirror e2e_dataset.encode_plan/encode_node/encode_condition_op WITHOUT numpy work:
    the ordered sequence of (vocab kind, token) lookups the featurizer performs on `tree`
    and the largest per-node condition count. Raises EncodeError for a join string that
    does not split into 'l op r' (encode_condition_op:83)."""
    nodes_by_level: List[list] = []

    def dfs(node, lvl=0):
        if len(nodes_by_level) <= lvl:
            nodes_by_level.append([])
        nodes_by_level[lvl].append(node)
        for ch in (node.children or []):
            dfs(ch, lvl + 1)

    dfs(tree)
    events: List[Tuple[str, Any]] = []
    max_conds = 0
    for level in nodes_by_level:
        for node in level:
            op = node.nodeType
            events.append(("type", op))
            if op in PASS_TYPES:
                continue
            if op in JOIN_TYPES:
                conds = list(node.filters or []) + [node.join]
            else:
                if node.table is not None:
                    events.append(("table", node.table))
                else:
                    events.append(("index", node.index))
                conds = list(node.filters or [])
            max_conds = max(max_conds, len(conds) if conds else 1)
            for c in conds:
                if c is None or (isinstance(c, str) and c == "NA"):
                    continue
                if isinstance(c, str):  # join 'a.x = b.y'
                    parts = c.split(" ")
                    if len(parts) != 3:
                        raise EncodeError(f"join condition {c!r} does not split into 3 tokens")
                    events.append(("col", parts[0]))
                    events.append(("op", parts[1]))
                    events.append(("col", parts[2]))
                else:  # filter [col, op, val]
                    events.append(("col", c[0]))
                    events.append(("op", c[1]))
    return events, max_conds


def check_trees(trees: Sequence[Any], encoding, constants) -> List[Optional[str]]:
    """Per tree: None if E2E_Dataset can encode it given the CURRENT encoding plus the growth
    the accepted trees before it would cause; else a reason string. Sequential simulation of
    the lazy Encoding growth against the hard ceilings, so handing exactly the accepted trees
    (in order) to E2E_Dataset can never raise."""
    ceil = _ceilings(constants)
    pending = {k: set() for k in _VOCAB_DICTS}
    out: List[Optional[str]] = []
    for tr in trees:
        try:
            events, max_conds = plan_events(tr)
        except EncodeError as e:
            out.append(str(e))
            continue
        if max_conds > constants.condition_max_num:
            out.append(f"{max_conds} conditions on one node > condition_max_num={constants.condition_max_num}")
            continue
        new = {k: set() for k in _VOCAB_DICTS}
        for kind, tok in events:
            d = getattr(encoding, _VOCAB_DICTS[kind])
            if tok not in d and tok not in pending[kind]:
                new[kind].add(tok)
        bad = None
        for kind, attr in _VOCAB_DICTS.items():
            have = len(getattr(encoding, attr)) + len(pending[kind])
            if have + len(new[kind]) > ceil[kind]:
                bad = (f"{kind} vocabulary full: {have}+{len(new[kind])} > {ceil[kind]} "
                       f"(new: {sorted(map(str, new[kind]))[:5]})")
                break
        if bad:
            out.append(bad)
            continue
        for kind in _VOCAB_DICTS:
            pending[kind] |= new[kind]
        out.append(None)
    return out


def prime_encoding(encoding, constants, trees) -> Dict[str, Any]:
    """Populate the Encoding with every token of `trees` (generator-friendly) in featurizer
    order, honouring the ceilings: a tree that would overflow is skipped and counted.
    Returns a report dict."""
    ceil = _ceilings(constants)
    n = n_skipped = 0
    reasons: Dict[str, int] = {}
    for tr in trees:
        n += 1
        why = check_trees([tr], encoding, constants)[0]
        if why is not None:
            n_skipped += 1
            key = why.split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        events, _ = plan_events(tr)
        for kind, tok in events:
            getattr(encoding, _ENCODE_FN[kind])(tok)
    return {"n_trees": n, "n_skipped": n_skipped, "skip_reasons": reasons,
            "sizes": encoding_sizes(encoding), "ceilings": ceil}


def encoding_sizes(encoding) -> Dict[str, int]:
    return {attr: len(getattr(encoding, attr)) for attr in
            ("type2idx", "col2idx", "op2idx", "table2idx", "index2idx", "join2idx")}


def constants_dict(constants) -> Dict[str, int]:
    return {k: int(v) for k, v in vars(constants).items()}


def _save_pickle(obj: Any, path: str) -> str:
    if _bc is not None and hasattr(_bc, "save_pickle"):
        return _bc.save_pickle(obj, path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def _load_pickle(path: str) -> Any:
    config.setup_sys_path()   # pickled DatasetInfo/Encoding reference utils / feature_extractor
    with open(path, "rb") as f:
        return pickle.load(f)


def _quiet_logger(name: str, log_file: Optional[str]) -> logging.Logger:
    lg = logging.getLogger(name)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
    if log_file:
        h = logging.FileHandler(log_file, mode="a")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
    else:
        lg.addHandler(logging.NullHandler())
        lg.setLevel(logging.WARNING)   # trainer.train's per-batch .info() becomes a cheap no-op
    return lg


def make_args(device: str, seed: int, hp: Dict[str, Any], main_logger: logging.Logger,
              num_epoch: int) -> types.SimpleNamespace:
    """The argparse namespace trainer.train / E2E_Dataset read (run_baselines.sh:55 values)."""
    return types.SimpleNamespace(
        algo="e2e_cost", card=False, db="postgres", workload_test="jobd",
        learning_rate=float(hp["learning_rate"]), batch_size=int(hp["batch_size"]),
        hid_units=int(hp["hid_units"]), num_epoch=int(num_epoch),
        early_stop_patience=0, early_stop_after_epoch=0,
        device=device, main_logger=main_logger, seed=int(seed),
        lr_schedule="step", checkpoint_interval=0, grad_accum_steps=1, freeze_llm_until_epoch=0,
    )


def qerror_stats(pred_ms, label_ms) -> Dict[str, float]:
    """trainer.print_qerror semantics without printing (keys n, q_50, q_90, q_95, q_max, q_mean)."""
    if _bc is not None and hasattr(_bc, "qerror_stats"):
        return _bc.qerror_stats(pred_ms, label_ms)
    p = np.asarray(pred_ms, dtype=np.float64)
    l = np.asarray(label_ms, dtype=np.float64)
    mask = (p != 0) & (l != 0) & np.isfinite(p) & np.isfinite(l)
    if not mask.any():
        return {"n": 0, "q_50": float("nan"), "q_90": float("nan"), "q_95": float("nan"),
                "q_max": float("nan"), "q_mean": float("nan")}
    q = np.maximum(p[mask] / l[mask], l[mask] / p[mask])
    return {"n": int(mask.sum()), "q_50": float(np.median(q)), "q_90": float(np.percentile(q, 90)),
            "q_95": float(np.percentile(q, 95)), "q_max": float(q.max()), "q_mean": float(q.mean())}


# --------------------------------------------------------------------------- the model
class E2eModel(CostModel):
    """CostModel over the repo's E2E_model + Prediction head.

    kw: col_min_max_path (default default_col_min_max_path()), hp (default config.HP['e2e']),
        prime (True: pre-populate the Encoding from vocab_rows so indices are frozen before
        pretraining), quiet (True: swallow trainer/featurizer stdout), log_file (trainer
        per-batch log; default none), update_lr_mode / update_lr (config.UPDATE_LR_MODE:
        "hold" (alias "freeze", the default) = a HeldScheduler keeps the lr reached at the
        end of pretraining during stream updates; "continue" (alias "step") = the persistent
        StepLR keeps stepping per update epoch, as trainer.train does).
    Construct with vocab_rows to build fresh, or with vocab_rows=None followed by load(tag).
    """
    name = "e2e"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, col_min_max_path: str = None,
                 hp: Dict[str, Any] = None, prime: bool = True, quiet: bool = True,
                 log_file: str = None, update_lr: str = None, update_lr_mode: str = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows=vocab_rows, **kw)
        self.hp = dict(config.HP["e2e"] if hp is None else hp)
        self.col_min_max_path = col_min_max_path or default_col_min_max_path()
        self.quiet = quiet
        alias = {"freeze": "hold", "step": "continue"}
        modes = {alias.get(m, m) for m in (update_lr, update_lr_mode) if m is not None}
        if len(modes) > 1:
            raise ValueError(f"update_lr={update_lr!r} conflicts with update_lr_mode={update_lr_mode!r}")
        self.update_lr_mode = check_update_lr_mode(next(iter(modes)) if modes else config.UPDATE_LR_MODE)
        self.epochs_run = 0
        self.early_stop: Dict[str, Any] = {}
        self.log_file = log_file
        self.main_logger = _quiet_logger("steering.e2e.trainer", log_file)
        self.args = make_args(device, seed, self.hp, self.main_logger, self.hp["num_epoch"])
        self.crit, self.loss_cfg = baseline_criterion(kw, mini, maxi, group_size=config.N_ARMS)
        self.ds_info = None
        self.encoding = None
        self.model: Optional[nn.Sequential] = None
        self.optimizer = None
        self.scheduler = None
        self.n_updates = 0
        self.pretrained = False
        self.prime_report: Dict[str, Any] = {}
        self.last_unscorable: List[Tuple[int, str]] = []
        self.stats: Dict[str, Any] = {}
        if vocab_rows is not None:
            self._build_from_vocab(vocab_rows, prime=prime)

    # ---- construction ----------------------------------------------------
    def _build_from_vocab(self, vocab_rows: Sequence[Row], prime: bool = True):
        R = repo()
        self.ds_info = build_ds_info(vocab_rows, self.col_min_max_path, self.mini, self.maxi)
        self.encoding = R.e2e_dataset.Encoding(self.ds_info)
        if prime:
            self.prime_report = prime_encoding(self.encoding, self.ds_info.constants,
                                               (plan_text.tree(r.plan) for r in vocab_rows))
            if self.prime_report["n_skipped"]:
                log.warning("e2e vocabulary: %d/%d vocab trees exceed the featurizer ceilings %s",
                            self.prime_report["n_skipped"], self.prime_report["n_trees"],
                            self.prime_report["skip_reasons"])
        self._build_model()

    def _build_model(self):
        R = repo()
        torch.manual_seed(self.seed)              # train.py:349 before model construction
        core = R.e2e_model.E2E_model(E2E_HIDDEN, E2E_HID, E2E_MID, self.ds_info)
        head = R.trainer.Prediction(E2E_HIDDEN, self.hp["hid_units"])
        self.model = nn.Sequential(core, head).to(self.device)
        # trainer.train's non-LLM branch (trainer.py:699, 763), built ONCE and reused
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hp["learning_rate"])
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 20, 0.9)
        self.model.eval()

    @property
    def constants(self):
        return self.ds_info.constants

    @property
    def update_lr(self) -> str:
        """Legacy name: 'freeze' for update_lr_mode 'hold', 'step' for 'continue'."""
        return {"hold": "freeze", "continue": "step"}[self.update_lr_mode]

    def vocab_summary(self) -> Dict[str, Any]:
        d = self.ds_info
        return {"nodeTypes": list(d.nodeTypes), "nodeParallels": list(d.nodeParallels),
                "tables": list(d.tables), "indexes": list(d.indexes), "n_joins": len(d.joins),
                "max_filters": int(d.max_filters), "n_columns": len(d.columns),
                "constants": constants_dict(d.constants), "encoding": encoding_sizes(self.encoding),
                "ceilings": _ceilings(d.constants)}

    # ---- featurization ---------------------------------------------------
    def _stdout(self):
        return contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext()

    def check_rows(self, rows: Sequence[Row]) -> List[Optional[str]]:
        """None per scorable row, else the reason it cannot be encoded (no state change)."""
        trees = [plan_text.tree(r.plan) for r in rows]
        return check_trees(trees, self.encoding, self.constants)

    def featurize(self, rows: Sequence[Row], labels: Optional[Sequence[float]] = None):
        """(dataset, keep, reasons): E2E_Dataset over the encodable rows (indices `keep`, in
        order) with labels normalised by the frozen cost_norm (dummy 0.0 when scoring)."""
        R = repo()
        trees = [plan_text.tree(r.plan) for r in rows]          # private trees (encode_plan writes node.idx)
        reasons = check_trees(trees, self.encoding, self.constants)
        keep = [i for i, why in enumerate(reasons) if why is None]
        if not keep:
            return None, keep, reasons
        labs = [float(labels[i]) for i in keep] if labels is not None else [0.0] * len(keep)
        with self._stdout():
            ds = R.e2e_dataset.E2E_Dataset(nodes=[trees[i] for i in keep], labels=labs,
                                           encoding=self.encoding, max_node=MAX_NODE,
                                           ds_info=self.ds_info, args=self.args)
        return ds, keep, reasons

    def _loader(self, ds, batch_size: int, shuffle: bool, drop_last: bool = False, seed: int = None,
                batch_sampler=None):
        R = repo()
        if batch_sampler is not None:                                   # whole six-arm groups (rank losses)
            return DataLoader(ds, batch_sampler=batch_sampler, collate_fn=R.e2e_dataset.collator)
        gen = torch.Generator().manual_seed(self.seed if seed is None else seed) if shuffle else None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                          collate_fn=R.e2e_dataset.collator, generator=gen)

    # ---- inference -------------------------------------------------------
    def _forward_loader(self, loader) -> np.ndarray:
        """model.eval() + no_grad over a loader; normalized predictions, one per item."""
        self.model.eval()
        preds = []
        with torch.no_grad():
            for batch, _y in loader:
                batch = batch.to(self.device)
                emb = self.model[0](batch)
                p = self.model[1](emb.float()).reshape(-1)
                preds.append(p.detach().cpu())
        return torch.cat(preds).numpy() if preds else np.zeros(0)

    def score(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[Optional[float]]:
        """Normalized prediction per row (None for rows the featurizer cannot encode; those are
        listed in self.last_unscorable and the harness falls back to the default arm). timings: featurize_ms (trees + ceiling check +
        encode_plan), score_ms (collate + forward)."""
        with Timer(self.device) as tf:
            ds, keep, reasons = self.featurize(rows)
        self.timings["featurize_ms"] = tf.ms
        self.last_unscorable = [(i, why) for i, why in enumerate(reasons) if why is not None]
        for i, why in self.last_unscorable:
            log.warning("e2e unscorable row %d (%s/%s): %s", i, rows[i].qid, rows[i].arm, why)
        out: List[Optional[float]] = [None] * len(rows)
        if not keep:
            self.timings["score_ms"] = 0.0
            return out
        with Timer(self.device) as ts:
            preds = self._forward_loader(self._loader(ds, batch_size, shuffle=False))
        self.timings["score_ms"] = ts.ms
        for j, i in enumerate(keep):
            out[i] = float(preds[j])
        return out

    def score_ms(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[Optional[float]]:
        """score() de-normalized to milliseconds (None preserved)."""
        return [None if p is None else float(self.unnormalize([p])[0]) for p in self.score(rows, batch_size)]

    # ---- training --------------------------------------------------------
    def _train_epochs(self, loader, start_epoch: int, end_epoch: int, scheduler=None):
        R = repo()
        self.args.num_epoch = int(end_epoch)
        self.args.early_stop_patience = 0
        self.model.train()
        with self._stdout():
            R.trainer.train(self.model, loader, None, self.ds_info, self.args, crit=self.crit,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler if scheduler is None else scheduler,
                            prints=False, record=False, start_epoch=int(start_epoch))
        self.model.eval()

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row],
                 epochs: int = None, early_stop_patience: int = 0,
                 early_stop_after_epoch: int = 0) -> Dict:
        """Paper protocol: Adam(lr) + StepLR(20, 0.9), MSE on normalized log ms, batch 64,
        `epochs` (default config.HP['e2e']['num_epoch']) epochs of trainer.train, one epoch per
        call so the val q-error is recorded per epoch (same loop body, same persistent
        optimizer/scheduler as a single call). Early stopping (repo rule on val q90, patience
        after `early_stop_after_epoch`) only when early_stop_patience > 0."""
        epochs = int(self.hp["num_epoch"] if epochs is None else epochs)
        bs = int(self.hp["batch_size"])
        tr_labels = [r.label_ms for r in train_rows]
        if any(l is None for l in tr_labels):
            raise ValueError("pretrain: every training row needs label_ms")
        with Timer(self.device) as tf:
            ds_tr, keep_tr, reasons_tr = self.featurize(train_rows, tr_labels)
            n_tr = len(keep_tr)
            if n_tr < 2:
                raise ValueError(f"pretrain: only {n_tr} encodable training rows")
            ds_va, keep_va, _ = (self.featurize(val_rows, [r.label_ms for r in val_rows])
                                 if val_rows else (None, [], []))
        self.timings["featurize_ms"] = tf.ms
        grouped = isinstance(self.crit, GroupedRankLoss)
        if grouped:
            sampler = grouped_sampler([train_rows[i].qid for i in keep_tr], bs, self.seed, config.N_ARMS, log, "e2e pretrain")
            if config.N_ARMS is None:
                self.crit.size_source = sampler    # variable arm sets: the loss reads each batch's group sizes
            train_loader = self._loader(ds_tr, bs, shuffle=False, batch_sampler=sampler)
            self.crit.set_grouped(True)
            log.info("e2e pretrain: grouped batches for %s (lambda=%s): %d batches of %s groups x %s arms",
                     self.crit.mode, self.crit.lam, len(train_loader), sampler.groups_per_batch, config.N_ARMS)
        else:
            train_loader = self._loader(ds_tr, bs, shuffle=True, drop_last=(n_tr % bs == 1 and n_tr > bs))
        val_loader = self._loader(ds_va, bs, shuffle=False) if ds_va is not None else None
        val_labels = np.asarray([val_rows[i].label_ms for i in keep_va], dtype=np.float64)
        self.early_stop = {"patience": int(early_stop_patience), "after_epoch": int(early_stop_after_epoch),
                           "stopped": False, "best_epoch": None}
        stats: Dict[str, Any] = {"epochs": epochs, "epochs_run": 0, "n_train": n_tr,
                                 "n_train_skipped": len(train_rows) - n_tr,
                                 "n_val": len(keep_va), "val": [], "lr": [], "early_stopped": False,
                                 "early_stop": self.early_stop}
        best_p90, wait, best_epoch = float("inf"), 0, -1
        with Timer(self.device) as tt:
            for epoch in range(epochs):
                self._train_epochs(train_loader, epoch, epoch + 1)
                stats["epochs_run"] = epoch + 1
                stats["lr"].append(self.current_lr())
                if val_loader is not None:
                    pv = self._forward_loader(val_loader)
                    q = qerror_stats(self.unnormalize(pv), val_labels)
                    stats["val"].append(q)
                    if early_stop_patience > 0 and epoch >= early_stop_after_epoch:
                        p90 = q.get("q_90", float("inf"))
                        if p90 < best_p90:
                            best_p90, wait, best_epoch = p90, 0, epoch
                        else:
                            wait += 1
                        if wait >= early_stop_patience:
                            stats["early_stopped"] = True
                            stats["best_epoch"] = best_epoch
                            self.early_stop["stopped"] = True
                            self.early_stop["best_epoch"] = best_epoch + 1
                            break
        if grouped:
            self.crit.set_grouped(False)           # stream updates: one arm per query -> MSE only
        self.timings["pretrain_ms"] = tt.ms
        stats["featurize_ms"], stats["train_ms"] = tf.ms, tt.ms
        self.epochs_run = int(stats["epochs_run"])
        self.pretrained = True
        self.model.eval()
        self.stats["pretrain"] = stats
        return stats

    def update(self, rows: Sequence[Row], epochs: int = config.UPDATE_EPOCHS) -> Dict:
        """Incremental fine-tune from the current weights on labeled rows with the persistent
        Adam/StepLR (trainer.train, record=False). Effective batches are kept > 1 for the
        train-mode BatchNorm1d: a single row is duplicated, a trailing batch of 1 is dropped."""
        labeled = [r for r in rows if r.label_ms is not None]
        bs = int(self.hp["batch_size"])
        with Timer(self.device) as t:
            ds, keep, reasons = self.featurize(labeled, [r.label_ms for r in labeled])
            n = len(keep)
            info: Dict[str, Any] = {"n_rows": n, "n_skipped": len(rows) - n, "epochs": int(epochs),
                                    "lr_before": self.current_lr(), "update_lr_mode": self.update_lr_mode}
            for i, why in enumerate(reasons):
                if why is not None:
                    log.warning("e2e update skips row %d (%s/%s): %s", i, labeled[i].qid, labeled[i].arm, why)
            if n == 0 or epochs <= 0:
                # n_updates counts update() CALLS (one per stream batch): the harness asserts
                # manifest n_updates == progress next_batch on resume
                self.n_updates += 1
                info.update(lr_after=self.current_lr(), lr=self.current_lr(), batches=0, padded=False,
                            n_updates=self.n_updates)
                self.timings["update_ms"] = t.ms
                return info
            padded = False
            if n == 1:  # BatchNorm1d needs >1 sample: duplicate (same tree, encode_plan is idempotent)
                R = repo()
                tree = ds.nodes[0]
                with self._stdout():
                    ds = R.e2e_dataset.E2E_Dataset(nodes=[tree, tree], labels=[ds.costs[0]] * 2,
                                                   encoding=self.encoding, max_node=MAX_NODE,
                                                   ds_info=self.ds_info, args=self.args)
                n, padded = 2, True
            drop_last = (n % bs == 1) and n > bs
            loader = self._loader(ds, bs, shuffle=True, drop_last=drop_last,
                                  seed=self.seed * 1000 + self.n_updates + 1)
            # 'hold': HeldScheduler (no scheduler steps at all, lr and last_epoch untouched);
            # 'continue': the persistent StepLR steps once per update epoch
            sched = HeldScheduler(self.scheduler) if self.update_lr_mode == "hold" else self.scheduler
            self._train_epochs(loader, 0, int(epochs), scheduler=sched)
            self.n_updates += 1
            info.update(lr_after=self.current_lr(), lr=self.current_lr(), batches=len(loader), padded=padded,
                        drop_last=drop_last, n_updates=self.n_updates)
        self.timings["update_ms"] = t.ms
        return info

    # ---- persistence -----------------------------------------------------
    def manifest(self) -> Dict:
        m = super().manifest()
        m.update({"hp": self.hp, "col_min_max_path": self.col_min_max_path,
                  "n_updates": self.n_updates, "pretrained": self.pretrained,
                  "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop),
                  "lr": self.current_lr() if self.optimizer is not None else None,
                  "update_lr": self.update_lr, "prime_report": self.prime_report,
                  "vocab": self.vocab_summary() if self.ds_info is not None else None,
                  "arch": {"hidden": E2E_HIDDEN, "hid": E2E_HID, "mid": E2E_MID, "max_node": MAX_NODE}})
        return m

    def save(self, tag: str = "latest") -> str:
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(d, "model.pt"))
        torch.save({"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                    "n_updates": self.n_updates, "pretrained": self.pretrained,
                    "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop)},
                   os.path.join(d, "optim.pt"))
        _save_pickle(self.ds_info, os.path.join(d, "ds_info.pkl"))
        _save_pickle(self.encoding, os.path.join(d, "encoding.pkl"))
        self.write_manifest(d, extra={"stats": self.stats})
        return d

    def load(self, tag: str = "latest") -> None:
        R = repo()
        d = os.path.join(self.work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        if not (np.isclose(m["mini"], self.mini) and np.isclose(m["maxi"], self.maxi)):
            raise ValueError(f"label scale mismatch: saved ({m['mini']}, {m['maxi']}) vs "
                             f"model ({self.mini}, {self.maxi})")
        self.ds_info = _load_pickle(os.path.join(d, "ds_info.pkl"))
        self.encoding = _load_pickle(os.path.join(d, "encoding.pkl"))
        self.ds_info.cost_norm = R.Normalizer(self.mini, self.maxi)
        if not hasattr(self.ds_info, "constants"):
            self.ds_info.constants = R.e2e_dataset.Constants(self.ds_info)
        self.hp = dict(m.get("hp", self.hp))
        self.args = make_args(self.device, self.seed, self.hp, self.main_logger, self.hp["num_epoch"])
        self.prime_report = m.get("prime_report", {})
        self.stats = m.get("stats", {})
        self._build_model()
        self.model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=self.device))
        st = torch.load(os.path.join(d, "optim.pt"), map_location=self.device)
        self.optimizer.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        self.n_updates = int(st.get("n_updates", 0))
        self.pretrained = bool(st.get("pretrained", False))
        self.epochs_run = int(st.get("epochs_run", m.get("epochs_run", 0)) or 0)
        self.early_stop = dict(st.get("early_stop", m.get("early_stop", {})) or {})
        self.model.eval()
