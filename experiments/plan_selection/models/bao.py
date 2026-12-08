"""Bao (tree-convolution) cost model for the online steering harness.

Wraps evaluation/algorithms/bao/model.py::BaoRegression WITHOUT editing it.

Pretrain  = BaoRegression.fit(train_roots, costs, args, val_X, val_y) exactly as
            trainer.train_and_test_bao (trainer.py:1044-1098) does it, minus the
            name-keyed cache skip, with a query-level val split supplied by the harness.
Score     = batched version of trainer.py:1251-1282: TreeFeaturizer.transform ->
            featurize.collate -> BaoNet -> column 0 of the (B,64) output.
Update    = warm-start loop copied from bao/model.py:333-358 over the SAME BaoNet with
            a persistent Adam, MSELoss((B,64) vs (B,1) broadcast), frozen featurizer
            and frozen normalizer.

LABEL SCALE (why fit() is wrapped)
----------------------------------
BaoRegression.fit() always builds `Normalizer()` and calls normalize_labels(...,
reset_min_max=True) (model.py:216-221), i.e. it fits the label scale to the min/max
of the training labels.  The harness needs every method to train against ONE shared
(mini, maxi).  Pinning bao._BaoRegression__norm.mini/maxi AFTER fit would mismatch the
targets the net was trained on, so instead, for the duration of fit() only, the
`Normalizer` symbol of evaluation/utils.py is replaced by a subclass whose
constructor ignores its arguments and uses (self.mini, self.maxi) and whose
normalize_labels forces reset_min_max=False (utils.py:18-23 then never refits).
fit() resolves the symbol lazily (`from utils import Normalizer` inside fit), so
the patch takes effect and is restored afterwards; the pinned scale is asserted after
fit and persisted by BaoRegression.save (y_transform) + the manifest.

Two other call-time globals of bao/model.py are patched for the duration of fit():
`CUDA` (so `--device cpu` really trains on CPU) and torch.optim.Adam (only to CAPTURE
the optimizer fit() creates at model.py:302, so its moments persist into update();
if capture fails a fresh Adam(lr) over the same parameters is used).

Unscorable plans: featurize.py:153 raises NameError (undefined `plan`) for a node
that is neither join, scan nor unary.  Every plan is checked with a structural
predicate mirroring plan_to_feature_tree and additionally featurized under
try/except; a row that fails is reported as NaN by score() (index in
self.last_unscorable) and skipped by update()/pretrain() with a log line.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .. import config, plan_text
from .base import CostModel, Row, Timer, check_update_lr_mode
from .losses import GroupedRankLoss, baseline_criterion, grouped_sampler

log = logging.getLogger("steering.bao")

_SCAN_TYPES = None  # filled lazily from featurize.SCAN_TYPES


class _BaoNode:
    """Exactly the TreeNode attributes algorithms/bao/featurize.py reads (TreeBuilder:
    children / nodeType / table; StatExtractor + get_plan_stats: buffers / cost_est /
    card_est; _attach_buf_data + get_buffer_count_for_leaf: buffers / table / index),
    taken from the EXPLAIN dict with feature_extractor.extractNode's defaults
    (nodeType 'Unknown', cost_est/card_est 0, table/index/buffers only when the key
    exists, else the TreeNode default None). Skips extractNode's get_conditions
    (pyparsing over every filter/join, ~24 ms/plan) which Bao never consumes;
    test_bao asserts TreeFeaturizer equality against the full TreeNode path."""
    __slots__ = ("nodeType", "children", "table", "index", "buffers", "cost_est", "card_est")

    def __init__(self, node: dict):
        self.nodeType = node.get("Node Type", "Unknown")
        self.cost_est = node.get("Total Cost", 0)
        self.card_est = node.get("Plan Rows", 0)
        self.table = node.get("Relation Name")      # TreeNode default None
        self.index = node.get("Index Name")         # TreeNode default None
        self.buffers = node.get("Buffers")          # TreeNode default None
        self.children: List["_BaoNode"] = []


def bao_tree(plan_root: Any) -> _BaoNode:
    """Iterative _BaoNode tree over the EXPLAIN-only root (collector root, {'Plan': root}
    or a one-element list of either, like plan_text.tree); the input is not mutated."""
    root = plan_root[0] if isinstance(plan_root, list) and plan_root else plan_root
    if isinstance(root, dict) and "Plan" in root:
        root = root["Plan"]
    if not isinstance(root, dict):
        raise TypeError(f"plan root must be a dict, got {type(root).__name__}")
    top = _BaoNode(root)
    stack = [(root, top)]
    while stack:
        node, bn = stack.pop()
        for child in node.get("Plans", []) or []:
            cn = _BaoNode(child)
            bn.children.append(cn)
            stack.append((child, cn))
    return top


def build_tree(plan_root: Any, mode: str = "light"):
    if mode == "light":
        return bao_tree(plan_root)
    if mode == "full":
        return plan_text.tree(plan_root)
    raise ValueError(f"tree_mode must be 'light' or 'full', got {mode!r}")


# --------------------------------------------------------------------------- imports
def _imports():
    """(evaluation.utils, algorithms.bao.model, algorithms.bao.featurize) with the
    sys.path layout train.py uses (evaluation/ AND evaluation/algorithms/bao)."""
    config.setup_sys_path()
    import utils as eval_utils
    import algorithms.bao.model as bao_model
    from algorithms.bao import featurize
    assert os.path.abspath(eval_utils.__file__).startswith(os.path.abspath(config.EVALUATION)), (
        f"'utils' resolved to {eval_utils.__file__}, expected evaluation/utils.py")
    global _SCAN_TYPES
    _SCAN_TYPES = tuple(featurize.SCAN_TYPES)
    return eval_utils, bao_model, featurize


def _seed_everything(seed: int):
    """train.py:349-352 (plus python/numpy) - fit() consumes the GLOBAL torch RNG for
    BaoNet init and its shuffle=True DataLoader (no generator)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _pinned_normalizer_class(base_cls, mini: float, maxi: float):
    class PinnedNormalizer(base_cls):
        """utils.Normalizer with a frozen (mini, maxi); refitting is disabled."""
        def __init__(self, *_a, **_k):
            base_cls.__init__(self, float(mini), float(maxi))

        def normalize_labels(self, labels, reset_min_max=False):
            return base_cls.normalize_labels(self, labels, reset_min_max=False)
    return PinnedNormalizer


def _move_opt_state(opt: torch.optim.Optimizer, dev: torch.device):
    for st in opt.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and v.device != dev and v.dim() > 0:
                st[k] = v.to(dev)


def tree_ok(node) -> bool:
    """Structural predicate mirroring featurize.TreeBuilder.plan_to_feature_tree
    (featurize.py:117-153): True iff featurization cannot reach the NameError at
    line 153 (node neither join, scan nor unary)."""
    if _SCAN_TYPES is None:
        _imports()
    ch = getattr(node, "children", None)
    try:
        n = len(ch)
    except TypeError:
        return False
    if n >= 2:                                   # is_join
        if not (tree_ok(ch[0]) and tree_ok(ch[1])):
            return False
        if n == 3 and not tree_ok(ch[2]):
            return False
        return True
    if ch == []:                                 # leaf scan
        return True
    if getattr(node, "nodeType", None) in _SCAN_TYPES:   # scan with a sub-plan
        return n >= 1 and tree_ok(ch[0])
    if n == 1:                                   # transparent unary node
        return tree_ok(ch[0])
    return False


class BaoModel(CostModel):
    """Bao TCNN in the CostModel contract (see module docstring)."""
    name = "bao"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows=vocab_rows)
        hp = dict(config.HP["bao"])
        self.lr = float(kw.get("learning_rate", hp["learning_rate"]))
        self.crit, self.loss_cfg = baseline_criterion(kw, mini, maxi, group_size=config.N_ARMS)
        self.batch_size = int(kw.get("batch_size", hp["batch_size"]))
        self.pretrain_epochs = int(kw.get("num_epoch", kw.get("pretrain_epochs", hp["num_epoch"])))
        # Fixed epochs, no early stopping, the same rule as the other four
        # (config.PRETRAIN_EARLY_STOP_*); run_baselines.sh's 5/20 is NOT the default here.
        self.early_stop_patience = int(kw.get("early_stop_patience", config.PRETRAIN_EARLY_STOP_PATIENCE))
        self.early_stop_after_epoch = int(kw.get("early_stop_after_epoch", config.PRETRAIN_EARLY_STOP_AFTER_EPOCH))
        self.hid_units = int(kw.get("hid_units", 256))           # no-op for plain Bao
        self.carry_pretrain_optimizer = bool(kw.get("carry_pretrain_optimizer", True))
        # stream LR rule: 'hold' = bare Adam at its constant lr (fit() has no scheduler);
        # 'continue' = StepLR(20, 0.9) over the same Adam stepped once per update epoch,
        # advanced by the pretraining epochs first, i.e. the other methods' persistent schedule.
        self.update_lr_mode = check_update_lr_mode(kw.get("update_lr_mode", config.UPDATE_LR_MODE))
        self.tree_mode = kw.get("tree_mode", "light")
        if self.tree_mode not in ("light", "full"):
            raise ValueError(f"tree_mode must be 'light' or 'full', got {self.tree_mode!r}")
        self._dev = torch.device(device)
        self._bao = None            # BaoRegression
        self._opt: Optional[torch.optim.Optimizer] = None
        self._sched = None          # StepLR under update_lr_mode == 'continue'
        self._opt_origin = None
        self.n_updates = 0
        self.n_train_rows = 0
        self.n_val_rows = 0
        self.epochs_run = 0
        self.last_unscorable: List[int] = []
        self.last_stats: Dict = {}

    # ---- private accessors to the name-mangled BaoRegression state ------------
    @property
    def net(self):
        return self._bao._BaoRegression__net if self._bao is not None else None

    @property
    def norm(self):
        return self._bao._BaoRegression__norm if self._bao is not None else None

    @property
    def tree_transform(self):
        return self._bao._BaoRegression__tree_transform if self._bao is not None else None

    @property
    def optimizer(self):
        return self._opt

    def _require(self):
        if self._bao is None or self.net is None:
            raise RuntimeError("BaoModel: call pretrain() or load() first")

    def _cuda_ctx(self):
        return torch.cuda.device(self._dev) if self._dev.type == "cuda" else contextlib.nullcontext()

    # ---- featurization ----------------------------------------------------------
    def roots(self, rows: Sequence[Row]) -> Tuple[list, List[int], List[int]]:
        """Bao input trees (_BaoNode by default; feature_extractor TreeNode deep copies
        under tree_mode='full') for rows whose plan passes tree_ok.
        Returns (roots, ok_indices, bad_indices)."""
        roots, ok, bad = [], [], []
        for i, r in enumerate(rows):
            try:
                root = build_tree(r.plan, self.tree_mode)
                if not tree_ok(root):
                    raise ValueError("plan has a node that is neither join, scan nor unary")
            except Exception as e:  # noqa: BLE001
                log.warning("bao: unfeaturizable plan qid=%s arm=%s: %r", r.qid, r.arm, e)
                bad.append(i)
                continue
            roots.append(root)
            ok.append(i)
        return roots, ok, bad

    def _featurize(self, rows: Sequence[Row]) -> Tuple[list, List[int], List[int]]:
        """Featurized Bao trees (frozen TreeFeaturizer) for scorable rows; guards
        featurize.py:153 (NameError) and any TreeBuilder/TreeConvolution error."""
        self._require()
        tt = self.tree_transform
        trees, ok, bad = [], [], []
        roots, ok_r, bad = self.roots(rows)
        for root, i in zip(roots, ok_r):
            try:
                trees.append(tt.transform([root])[0])
                ok.append(i)
            except Exception as e:  # noqa: BLE001  (NameError from featurize.py:153 included)
                log.warning("bao: featurization failed qid=%s arm=%s: %r", rows[i].qid, rows[i].arm, e)
                bad.append(i)
        bad.sort()
        return trees, ok, bad

    # ---- pretrain ---------------------------------------------------------------
    @contextlib.contextmanager
    def _fit_context(self, eval_utils, bao_model, holder: dict):
        pinned = _pinned_normalizer_class(eval_utils.Normalizer, self.mini, self.maxi)
        real_norm, real_cuda, real_adam = eval_utils.Normalizer, bao_model.CUDA, torch.optim.Adam

        def adam_factory(*a, **k):
            opt = real_adam(*a, **k)
            holder["opt"] = opt
            return opt

        eval_utils.Normalizer = pinned
        bao_model.CUDA = self._dev.type == "cuda"
        torch.optim.Adam = adam_factory
        try:
            with self._cuda_ctx():
                yield
        finally:
            eval_utils.Normalizer = real_norm
            bao_model.CUDA = real_cuda
            torch.optim.Adam = real_adam

    def _check_pinned(self):
        nm = self.norm
        if nm is None or abs(nm.mini - self.mini) > 1e-9 or abs(nm.maxi - self.maxi) > 1e-9:
            raise AssertionError(f"bao normalizer not pinned: ({getattr(nm, 'mini', None)}, "
                                 f"{getattr(nm, 'maxi', None)}) != ({self.mini}, {self.maxi})")

    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row]) -> Dict:
        eval_utils, bao_model, _ = _imports()
        train_rows = [r for r in train_rows if r.label_ms is not None]
        val_rows = [r for r in (val_rows or []) if r.label_ms is not None]
        with Timer(self.device) as t_feat:
            train_roots, ok_tr, bad_tr = self.roots(train_rows)
            val_roots, ok_va, bad_va = self.roots(val_rows)
        train_costs = [float(train_rows[i].label_ms) for i in ok_tr]
        val_costs = [float(val_rows[i].label_ms) for i in ok_va]
        if not train_roots:
            raise ValueError("bao pretrain: no featurizable training rows")
        args = SimpleNamespace(learning_rate=self.lr, batch_size=self.batch_size,
                               num_epoch=self.pretrain_epochs,
                               early_stop_patience=self.early_stop_patience,
                               early_stop_after_epoch=self.early_stop_after_epoch,
                               seed=self.seed, hid_units=self.hid_units)
        self._bao = bao_model.BaoRegression(have_cache_data=True, verbose=False,
                                            price_embedder=None, hid_units=self.hid_units)
        holder: Dict = {}
        grouped = isinstance(self.crit, GroupedRankLoss)
        if grouped:
            args.num_epoch = 0          # fit() only builds the featurizer, normalizer, net and Adam; the grouped loop trains
        _seed_everything(self.seed)
        with Timer(self.device) as t_fit:
            with self._fit_context(eval_utils, bao_model, holder):
                self._bao.fit(train_roots, train_costs, args,
                              val_X=val_roots if val_roots else None,
                              val_y=val_costs if val_costs else None)
        self._check_pinned()
        self.net.to(self._dev)
        self.net.eval()
        opt = holder.get("opt") if self.carry_pretrain_optimizer else None
        if opt is not None and [id(p) for g in opt.param_groups for p in g["params"]] == \
                [id(p) for p in self.net.parameters()]:
            self._opt = opt
            self._opt_origin = "captured_from_fit"
            _move_opt_state(self._opt, self._dev)
        else:
            self._opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            self._opt_origin = "fresh_after_fit"
        t_fit_ms = t_fit.ms
        if grouped:
            with Timer(self.device) as t_grp:
                self._grouped_pretrain(train_roots, train_costs, [train_rows[i].qid for i in ok_tr])
            t_fit_ms += t_grp.ms
        # epochs fit() actually ran (early stopping is off by default): Adam step count
        # over the batches per epoch of fit()'s shuffle=True DataLoader (no drop_last)
        self.epochs_run = self.pretrain_epochs
        if opt is not None and opt.state:
            n_batches = max(1, math.ceil(len(train_roots) / self.batch_size))
            steps = int(next(iter(opt.state.values())).get("step", 0))
            self.epochs_run = int(round(steps / n_batches))
        self._sched = self._make_scheduler(advance=self.epochs_run)
        self.n_updates = 0
        self.n_train_rows, self.n_val_rows = len(train_roots), len(val_roots)
        self.timings.update(featurize_ms=t_feat.ms, pretrain_ms=t_fit_ms)
        stats = {"n_train": len(train_roots), "n_val": len(val_roots),
                 "n_train_unfeaturizable": len(bad_tr), "n_val_unfeaturizable": len(bad_va),
                 "epochs": self.pretrain_epochs, "epochs_run": self.epochs_run,
                 "early_stop": {"patience": self.early_stop_patience, "after_epoch": self.early_stop_after_epoch,
                                "stopped": self.epochs_run < self.pretrain_epochs},
                 "pretrain_ms": t_fit_ms, "lr": self.current_lr(), "update_lr_mode": self.update_lr_mode,
                 "featurize_ms": t_feat.ms, "optimizer": self._opt_origin,
                 "in_channels": int(self._bao._BaoRegression__in_channels)}
        if val_rows:
            stats.update(self._val_qerror([val_rows[i] for i in ok_va]))
        self.last_stats = stats
        return stats

    def _grouped_pretrain(self, roots: list, costs: Sequence[float], qids: Sequence[str]) -> None:
        """Pretraining epochs with the grouped ranking criterion: the loop of update() (bao/model.py:333-358,
        pointwise MSE broadcast over the 64 outputs as the original) plus lambda * rank term on output
        column 0 -- the column predict() reads -- over whole six-arm groups."""
        _, _, featurize = _imports()
        from torch.utils.data import DataLoader
        X = self.tree_transform.transform(roots)
        y = np.asarray(self.norm.normalize_labels(list(costs)), dtype=np.float32).reshape(-1)   # no refit
        pairs = list(zip(X, y.tolist()))
        sampler = grouped_sampler(qids, self.batch_size, self.seed, config.N_ARMS, log, "bao pretrain")
        loader = DataLoader(pairs, batch_sampler=sampler, collate_fn=featurize.collate)
        log.info("bao pretrain: grouped batches for %s (lambda=%s): %d batches of %s groups x %s arms, %d epochs",
                 self.crit.mode, self.crit.lam, len(loader), sampler.groups_per_batch, config.N_ARMS, self.pretrain_epochs)
        self.crit.set_grouped(True)
        net, opt, mse, G = self.net, self._opt, torch.nn.MSELoss(), config.N_ARMS
        net.train()
        for _epoch in range(int(self.pretrain_epochs)):
            for x, yb in loader:
                yb = yb.to(self._dev)                      # (B,1)
                x = x.to(self._dev)
                y_pred = net(x)                            # (B,64)
                if G is None:                              # variable arm sets: group sizes from the sampler
                    rank = self.crit.rank_term_var(y_pred[:, 0], yb.view(-1), sampler.pop_sizes(yb.numel()))
                else:
                    rank = self.crit.rank_term(y_pred[:, 0].view(-1, G), yb.view(-1, G))
                loss = mse(y_pred, yb) + self.crit.lam * rank
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        self.crit.set_grouped(False)

    def _make_scheduler(self, advance: int = 0):
        """StepLR(20, 0.9) over the persistent Adam for update_lr_mode == 'continue'
        (advanced by `advance` epochs so its counter equals the pretraining epochs, like
        the other methods' persistent scheduler); None under 'hold'."""
        if self.update_lr_mode != "continue" or self._opt is None:
            return None
        sched = torch.optim.lr_scheduler.StepLR(self._opt, 20, 0.9)
        for _ in range(int(advance)):
            sched.step()
        return sched

    def current_lr(self) -> Optional[float]:
        if self._opt is None:
            return None
        return float(self._opt.param_groups[0]["lr"])

    def _val_qerror(self, rows: Sequence[Row]) -> Dict:
        pred = np.asarray(self.predict_ms(rows), dtype=np.float64)
        true = np.asarray(self.unnormalize(self.normalize([r.label_ms for r in rows])), dtype=np.float64)
        keep = ~np.isnan(pred)
        if not keep.any():
            return {}
        p = np.clip(pred[keep], 1e-6, None)
        t = np.clip(true[keep], 1e-6, None)
        q = np.maximum(p / t, t / p)
        return {"val_qerr_p50": float(np.median(q)), "val_qerr_p90": float(np.percentile(q, 90)),
                "val_qerr_mean": float(q.mean())}

    # ---- score ------------------------------------------------------------------
    def score(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[float]:
        """Normalized prediction per row (column 0 of BaoNet's (B,64) output); NaN for
        an unscorable row (indices in self.last_unscorable). Never reads label_ms."""
        self._require()
        _, _, featurize = _imports()
        preds = np.full(len(rows), np.nan, dtype=np.float64)
        failures: List[int] = []
        feat_ms = fwd_ms = 0.0
        net = self.net
        net.eval()
        for start in range(0, len(rows), max(1, int(batch_size))):
            chunk = rows[start:start + batch_size]
            with Timer(self.device) as tf:
                trees, ok, bad = self._featurize(chunk)
                failures.extend(start + i for i in bad)
                if trees:
                    batch, _ = featurize.collate(list(zip(trees, [0.0] * len(trees))))
            feat_ms += tf.ms
            if not trees:
                continue
            with Timer(self.device) as ts:
                batch = batch.to(self._dev)
                with torch.no_grad():
                    raw = net(batch)[:, 0]
                vals = raw.detach().cpu().numpy().astype(np.float64)
            fwd_ms += ts.ms
            preds[[start + i for i in ok]] = vals
        self.timings.update(featurize_ms=feat_ms, score_ms=fwd_ms)
        self.last_unscorable = failures
        return preds.tolist()

    def predict_ms(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[float]:
        """De-normalized milliseconds (== self.norm.unnormalize_labels, scale is pinned)."""
        return self.unnormalize(self.score(rows, batch_size)).tolist()

    # ---- update -----------------------------------------------------------------
    def update(self, rows: Sequence[Row], epochs: int = config.UPDATE_EPOCHS) -> Dict:
        """Warm start from the current weights (bao/model.py:333-358 with the persistent
        optimizer, frozen TreeFeaturizer + pinned Normalizer)."""
        self._require()
        _, _, featurize = _imports()
        from torch.utils.data import DataLoader
        rows = [r for r in rows if r.label_ms is not None]
        with Timer(self.device) as tf:
            trees, ok, bad = self._featurize(rows)
            y = self.norm.normalize_labels([float(rows[i].label_ms) for i in ok])   # no refit
            y = np.asarray(y, dtype=np.float32).reshape(-1)
            assert self.norm.mini == self.mini and self.norm.maxi == self.maxi
            pairs = list(zip(trees, y.tolist()))
        stats = {"n_rows": len(rows), "n_used": len(pairs), "n_unfeaturizable": len(bad),
                 "epochs": int(epochs), "losses": [], "lr": self.current_lr(),
                 "update_lr_mode": self.update_lr_mode}
        if not pairs or epochs <= 0:
            # n_updates counts update() CALLS (one per stream batch): the harness asserts
            # manifest n_updates == progress next_batch on resume
            self.n_updates += 1
            self.timings.update(featurize_ms=tf.ms, update_ms=0.0)
            stats["update_ms"] = 0.0
            stats["n_updates"] = self.n_updates
            self.last_stats = stats
            return stats
        gen = torch.Generator()
        gen.manual_seed(int(self.seed) * 100_003 + self.n_updates)      # private shuffle RNG
        loader = DataLoader(pairs, batch_size=self.batch_size, shuffle=True,
                            collate_fn=featurize.collate, generator=gen)
        loss_fn = torch.nn.MSELoss()
        net, optimizer = self.net, self._opt
        with Timer(self.device) as tu:
            net.train()
            for _epoch in range(int(epochs)):
                loss_accum = 0.0
                for x, yb in loader:                       # model.py:335-358, non-joint path
                    yb = yb.to(self._dev)                  # (B,1)
                    x = x.to(self._dev)
                    y_pred = net(x)                        # (B,64)
                    loss = loss_fn(y_pred, yb)             # broadcast (B,1)->(B,64) as model.py:353
                    loss_accum += loss.item()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                stats["losses"].append(loss_accum / len(loader))
                if self._sched is not None:                # 'continue': one scheduler step per epoch
                    self._sched.step()
            net.eval()
        self.n_updates += 1
        self.timings.update(featurize_ms=tf.ms, update_ms=tu.ms)
        stats["update_ms"] = tu.ms
        stats["featurize_ms"] = tf.ms
        stats["n_updates"] = self.n_updates
        stats["lr"] = self.current_lr()
        self.last_stats = stats
        return stats

    # ---- persistence --------------------------------------------------------------
    def manifest(self) -> Dict:
        m = super().manifest()
        m.update({"hp": {"learning_rate": self.lr, "batch_size": self.batch_size,
                         "num_epoch": self.pretrain_epochs,
                         "early_stop_patience": self.early_stop_patience,
                         "early_stop_after_epoch": self.early_stop_after_epoch,
                         "hid_units": self.hid_units},
                  "n_updates": self.n_updates, "n_train_rows": self.n_train_rows,
                  "n_val_rows": self.n_val_rows, "optimizer": self._opt_origin,
                  "epochs_run": self.epochs_run, "lr": self.current_lr(),
                  "tree_mode": self.tree_mode,
                  "scheduler": None if self._sched is None else "StepLR(20,0.9)",
                  "normalizer": "utils.Normalizer pinned to (mini, maxi) during fit()",
                  "torch": torch.__version__})
        if self._bao is not None:
            m["in_channels"] = int(self._bao._BaoRegression__in_channels or 0)
            m["n_items_trained_on"] = int(self._bao.num_items_trained_on())
        return m

    def save(self, tag: str = "latest") -> str:
        self._require()
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        self._bao.save(d)                       # nn_weights, x_transform, y_transform, channels, n
        torch.save({"optimizer": self._opt.state_dict(),
                    "scheduler": None if self._sched is None else self._sched.state_dict(),
                    "update_lr_mode": self.update_lr_mode, "epochs_run": self.epochs_run},
                   os.path.join(d, "optimizer.pt"))
        self.write_manifest(d)
        return d

    def load(self, tag: str = "latest") -> None:
        eval_utils, bao_model, _ = _imports()
        d = os.path.join(self.work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        if m.get("name") != self.name:
            raise ValueError(f"manifest at {d} is for '{m.get('name')}', not bao")
        if abs(float(m["mini"]) - self.mini) > 1e-9 or abs(float(m["maxi"]) - self.maxi) > 1e-9:
            raise ValueError(f"label scale mismatch: manifest ({m['mini']}, {m['maxi']}) vs "
                             f"model ({self.mini}, {self.maxi})")
        self._bao = bao_model.BaoRegression(have_cache_data=True, verbose=False,
                                            price_embedder=None, hid_units=self.hid_units)
        with self._cuda_ctx():
            self._bao.load(d)                   # net (eval), Normalizer(mini, maxi), TreeFeaturizer
        self.net.to(self._dev)
        self.net.eval()
        self._check_pinned()
        self._opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.tree_mode = m.get("tree_mode", self.tree_mode)
        self.epochs_run = int(m.get("epochs_run", 0) or 0)
        opt_path = os.path.join(d, "optimizer.pt")
        sched_state = None
        if os.path.exists(opt_path):
            st = torch.load(opt_path, map_location=self._dev, weights_only=False)
            if isinstance(st, dict) and "optimizer" in st and "param_groups" not in st:
                self._opt.load_state_dict(st["optimizer"])
                sched_state = st.get("scheduler")
                self.epochs_run = int(st.get("epochs_run", self.epochs_run) or 0)
            else:                                   # legacy: the bare optimizer state_dict
                self._opt.load_state_dict(st)
            _move_opt_state(self._opt, self._dev)
            self._opt_origin = "loaded:" + str(m.get("optimizer"))
        else:
            self._opt_origin = "fresh_after_load"
        self._sched = self._make_scheduler(advance=0)
        if self._sched is not None and sched_state:
            self._sched.load_state_dict(sched_state)
        elif self._sched is not None:
            self._sched = self._make_scheduler(advance=self.epochs_run)
        self.n_updates = int(m.get("n_updates", 0))
        self.n_train_rows = int(m.get("n_train_rows", 0))
        self.n_val_rows = int(m.get("n_val_rows", 0))
