"""AI-meets-AI (aimai) cost model for the online steering harness.

Reproduces the paper's baseline code path (run_baselines.sh: hid_units 256,
lr 1e-4, batch_size 64) on top of the repo modules, without editing them:

  features  evaluation/algorithms/aimeetsai.get_aimeetsai_ds(ds_info, trees, labels, args)
            per plan: a 5-vector per (Node Type, Parallel Aware) bucket, flattened to
            5 * len(ds_info.nodeParallels); called under redirect_stdout because
            Normalizer.normalize_label prints one line per plan node (utils.py:35).
  model     trainer.Prediction(5 * len(ds_info.nodeParallels), hid_units)  (train.py:690-693)
  training  trainer.train(record=False) with ONE persistent torch.optim.Adam built here
            (trainer.train would otherwise recreate Adam + StepLR on every call).

Vocabulary policy: ``ds_info`` is built ONCE from label-free
EXPLAIN-only plans (``vocab_rows``) and frozen. Its ``nodeParallels`` ORDER is the
feature layout (node2id = {np: i}); any (Node Type, Parallel Aware) pair outside it
raises KeyError inside get_aimeetsai_feature, so ``score()`` detects such plans
BEFORE featurizing and returns ``None`` for them (the harness then falls back to the
default arm). ``update()`` drops such rows and reports them in its stats.

Label scale: ds_info.cost_norm is overridden to Normalizer(mini, maxi) (the shared
scale of all methods) because construct_from_plans on EXPLAIN-only roots yields
mini == maxi (feature_extractor.py:207-208).

ds_info construction, trainer args, q-error stats and ds_info pickling come from
steering.baseline_common (shared with qf / e2e).
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set

from .. import baseline_common, config, plan_text
from .base import CostModel, Row, Timer, check_update_lr_mode
from .losses import GroupedRankLoss, baseline_criterion, grouped_sampler

log = logging.getLogger("steering.aimai")

FEATS_PER_NODE_TYPE = 5   # aimeetsai.get_aimeetsai_feature: feature_mat = zeros((dim, 5))
DEFAULT_COL_MIN_MAX = os.path.join(config.IMDB_METADATA_DIR, "col_min_max.csv")
qerror_stats = baseline_common.qerror_stats


def quiet_normalize_label(normalizer):
    """A print-free function with EXACTLY the arithmetic of evaluation/utils.py
    Normalizer.normalize_label (log(x+0.001) min-max, clipped to [0.001, 1], numpy
    scalar result) bound to `normalizer`'s (mini, maxi). utils.py:35 prints one line per
    call and get_aimeetsai_feature calls it twice per plan node (~24k lines per 600
    candidates); formatting those lines inside a redirect_stdout still costs ~30 ms per
    batch inside the featurize timer. test_aimai asserts equality against the original."""
    import numpy as np
    mini, maxi = normalizer.mini, normalizer.maxi

    def normalize_label(label):
        label_norm = ((np.log(float(label) + 0.001)) - mini) / (maxi - mini)
        label_norm = np.minimum(label_norm, 1)
        label_norm = np.maximum(label_norm, 0.001)
        return label_norm

    return normalize_label


@contextlib.contextmanager
def quiet_normalizers(ds_info):
    """Temporarily replace ds_info.cost_est_norm / card_norm .normalize_label with the
    print-free equivalent (instance attributes, removed again on exit so the pickled
    ds_info is untouched)."""
    targets = [nz for nz in (getattr(ds_info, "cost_est_norm", None), getattr(ds_info, "card_norm", None))
               if nz is not None]
    for nz in targets:
        nz.normalize_label = quiet_normalize_label(nz)
    try:
        yield
    finally:
        for nz in targets:
            try:
                del nz.normalize_label
            except AttributeError:  # pragma: no cover
                pass


# --------------------------------------------------------------------------- helpers
def node_parallel_key(node: dict) -> str:
    """The bucket key feature_extractor.extractNode assigns: 'Node Type_ParallelAware'
    with the same .get defaults ('Unknown', False)."""
    return node.get("Node Type", "Unknown") + "_" + str(node.get("Parallel Aware", False))


def plan_node_parallels(plan_root: Any) -> Set[str]:
    """All (Node Type, Parallel Aware) keys of an EXPLAIN-only plan dict (no TreeNode
    construction, no mutation). Accepts the collector root, a {'Plan': root} wrapper
    or a one-element list of either (like plan_text.tree)."""
    root = plan_root[0] if isinstance(plan_root, list) and plan_root else plan_root
    if isinstance(root, dict) and "Plan" in root:
        root = root["Plan"]
    out: Set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        out.add(node_parallel_key(node))
        for child in node.get("Plans", []) or []:
            stack.append(child)
    return out


def _tree_node_parallels(tree) -> Set[str]:
    out: Set[str] = set()
    stack = [tree]
    while stack:
        n = stack.pop()
        out.add(n.nodeParallel)
        stack.extend(n.children)
    return out


class _LightNode:
    """The subset of feature_extractor.TreeNode that aimeetsai.get_aimeetsai_feature reads
    (nodeParallel, cost_est, card_est, width, children), taken from the plan dict with the
    same .get defaults as feature_extractor.extractNode. Skips get_conditions (pyparsing over
    every filter/join condition, ~97% of traversePlan's time, ~24 ms/plan) which aimai never
    consumes. test_aimai asserts feature equality against the full TreeNode path."""
    __slots__ = ("nodeParallel", "cost_est", "card_est", "width", "children")

    def __init__(self, node: dict):
        self.nodeParallel = node_parallel_key(node)
        self.cost_est = node.get("Total Cost", 0)
        self.card_est = node.get("Plan Rows", 0)
        self.width = node.get("Plan Width", 0)
        self.children: List["_LightNode"] = []


def light_tree(plan_root: Any) -> _LightNode:
    """Iterative build of the _LightNode tree (no deepcopy, no mutation of the input)."""
    root = plan_root[0] if isinstance(plan_root, list) and plan_root else plan_root
    if isinstance(root, dict) and "Plan" in root:
        root = root["Plan"]
    top = _LightNode(root)
    stack = [(root, top)]
    while stack:
        node, ln = stack.pop()
        for child in node.get("Plans", []) or []:
            cn = _LightNode(child)
            ln.children.append(cn)
            stack.append((child, cn))
    return top


def build_tree(plan_root: Any, mode: str = "light"):
    if mode == "light":
        return light_tree(plan_root)
    if mode == "full":
        return plan_text.tree(plan_root)
    raise ValueError(f"tree_mode must be 'light' or 'full', got {mode!r}")


def build_ds_info(vocab_rows: Sequence[Row], col_min_max_path: Optional[str],
                  mini: float, maxi: float):
    """baseline_common.build_ds_info with cost_norm pinned to the shared (mini, maxi)."""
    ds_info = baseline_common.build_ds_info(vocab_rows, mini, maxi, col_min_max_csv=col_min_max_path)
    baseline_common.assert_ds_info_scale(ds_info, mini, maxi)
    return ds_info


# --------------------------------------------------------------------------- model
class AimaiModel(CostModel):
    name = "aimai"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None,
                 col_min_max_path: Optional[str] = DEFAULT_COL_MIN_MAX,
                 hp: Optional[Dict] = None, train_log: Optional[str] = None,
                 tree_mode: str = "light", update_lr_mode: Optional[str] = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows=vocab_rows, **kw)
        self.hp = dict(config.HP["aimai"])
        if hp:
            self.hp.update(hp)
        if tree_mode not in ("light", "full"):
            raise ValueError(f"tree_mode must be 'light' or 'full', got {tree_mode!r}")
        self.tree_mode = tree_mode
        self.crit, self.loss_cfg = baseline_criterion(kw, mini, maxi, group_size=config.N_ARMS)
        # 'hold' (config default): constant LambdaLR at the end-of-pretraining lr for the
        # stream; 'continue': the persistent StepLR(20, 0.9) keeps stepping per update epoch.
        self.update_lr_mode = check_update_lr_mode(update_lr_mode or config.UPDATE_LR_MODE)
        self.epochs_run: int = 0
        self.early_stop: Dict[str, Any] = {}
        self.col_min_max_path = col_min_max_path if (col_min_max_path and os.path.exists(col_min_max_path)) else None
        if col_min_max_path and self.col_min_max_path is None:
            log.warning("col_min_max.csv not found at %s; ds_info.columns stays empty (aimai does not use it)",
                        col_min_max_path)
        self.ds_info = None
        self.node2id: Dict[str, int] = {}
        self.input_dim: int = 0
        self.model = None
        self.optimizer = None
        self._pretrain_scheduler = None
        self._update_scheduler = None
        self.update_lr_factor: float = 1.0
        self.pretrain_epochs_done: int = 0
        self.n_updates: int = 0
        self.n_update_rows: int = 0
        self.args = self._make_args(train_log)
        if vocab_rows is not None:
            self.fit_vocab(vocab_rows)

    # ---- construction -----------------------------------------------------
    def _make_args(self, train_log: Optional[str]) -> SimpleNamespace:
        """The attributes trainer.train / get_aimeetsai_ds read (run_baselines.sh:53 values)
        via baseline_common.make_args; hp overrides (tests) win over config.HP."""
        lg = baseline_common.make_logger(f"steering.aimai.trainer.s{self.seed}", train_log)
        return baseline_common.make_args(
            "aimai", device=self.device, seed=int(self.seed), main_logger=lg,
            learning_rate=float(self.hp["learning_rate"]), batch_size=int(self.hp["batch_size"]),
            hid_units=int(self.hp["hid_units"]), num_epoch=int(self.hp["num_epoch"]))

    def fit_vocab(self, vocab_rows: Sequence[Row]) -> None:
        """Freeze ds_info (operator vocabulary + normalizers) and build model/optimizer."""
        self.ds_info = build_ds_info(vocab_rows, self.col_min_max_path, self.mini, self.maxi)
        self._finalize_from_ds_info()
        self._build_model_and_optimizer()

    def _finalize_from_ds_info(self) -> None:
        nps = list(self.ds_info.nodeParallels)
        self.node2id = dict(zip(nps, range(len(nps))))      # aimeetsai.py:53 order
        self.input_dim = len(nps) * FEATS_PER_NODE_TYPE

    def _build_model_and_optimizer(self) -> None:
        import torch
        config.setup_sys_path()
        import trainer
        torch.manual_seed(self.seed)                          # train.py:349-352 seeds torch
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.model = trainer.Prediction(self.input_dim, int(self.hp["hid_units"])).to(self.device)
        self.model.eval()
        # ONE Adam for the whole run (trainer.py:699 would build a new one per call).
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.hp["learning_rate"]))
        # Paper schedule for pretraining (trainer.py:763): StepLR(20, 0.9).
        self._pretrain_scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 20, 0.9)
        self._update_scheduler = None

    def _make_update_scheduler(self):
        """Constant-lr LambdaLR at `update_lr_factor` x base lr for the stream phase (the
        final pretraining lr is held; a persistent StepLR would decay 0.9 every 20
        update epochs, i.e. ~0.04x after the full stream)."""
        import torch
        factor = float(self.update_lr_factor)
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _e, f=factor: f)

    # ---- vocabulary checks -------------------------------------------------
    def unseen_pairs(self, plan_root: Any) -> Set[str]:
        """(Node Type, Parallel Aware) keys of this plan absent from the frozen vocabulary."""
        return {k for k in plan_node_parallels(plan_root) if k not in self.node2id}

    def scorable(self, row: Row) -> bool:
        return not self.unseen_pairs(row.plan)

    # ---- featurization -----------------------------------------------------
    def _dataset(self, rows: Sequence[Row], with_labels: bool):
        """TensorDataset(features, normalized labels) via the repo's get_aimeetsai_ds.
        Every row MUST be scorable (caller filters). Labels 0.0 when with_labels=False."""
        config.setup_sys_path()
        from algorithms.aimeetsai import get_aimeetsai_ds
        if not rows:
            raise ValueError("_dataset: no rows to featurize")
        trees = [build_tree(r.plan, self.tree_mode) for r in rows]
        if with_labels:
            labels = [float(r.label_ms) for r in rows]
        else:
            labels = [0.0] * len(rows)
        # print-free per-node normalizers (utils.py:35) + redirect for whatever else prints
        with quiet_normalizers(self.ds_info), contextlib.redirect_stdout(io.StringIO()):
            ds = get_aimeetsai_ds(self.ds_info, trees, labels, self.args)
        assert ds.tensors[0].shape[1] == self.input_dim, (ds.tensors[0].shape, self.input_dim)
        return ds

    def _partition(self, rows: Sequence[Row]):
        ok_idx, bad = [], {}
        for i, r in enumerate(rows):
            u = self.unseen_pairs(r.plan)
            if u:
                bad[i] = sorted(u)
            else:
                ok_idx.append(i)
        return ok_idx, bad

    # ---- lifecycle -----------------------------------------------------
    def _train_epochs(self, loader, start_epoch: int, end_epoch: int, scheduler) -> None:
        """trainer.train over [start_epoch, end_epoch) with the persistent optimizer."""
        import torch.nn as nn
        config.setup_sys_path()
        import trainer
        self.args.num_epoch = int(end_epoch)
        # trainer.train prints progress marks with flush=True (trainer.py:822,849,910):
        # keep them out of the terminal and out of the timed bracket, as qf / e2e do
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.train(self.model, loader, None, self.ds_info, self.args, crit=self.crit,
                          optimizer=self.optimizer, scheduler=scheduler, prints=False,
                          record=False, start_epoch=int(start_epoch))

    def current_lr(self) -> Optional[float]:
        if self.optimizer is None:
            return None
        return float(self.optimizer.param_groups[0]["lr"])

    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row],
                 epochs: Optional[int] = None, val_every: int = 1,
                 early_stop_patience: int = 0, early_stop_after_epoch: int = 0) -> Dict:
        """Paper protocol: bs 64, lr 1e-4, StepLR(20, 0.9), MSE, `epochs` (config 30)
        epochs of trainer.train(record=False). Validation q-error (own no_grad scoring,
        de-normalized ms) is recorded every `val_every` epochs. Early stopping (repo rule:
        val q90, patience counted from early_stop_after_epoch, current weights kept) only
        when early_stop_patience > 0 -- the harness passes config.PRETRAIN_EARLY_STOP_* (0)."""
        import torch
        from torch.utils.data import DataLoader
        if self.model is None:
            raise RuntimeError("fit_vocab() (vocab_rows) must precede pretrain()")
        epochs = int(self.hp["num_epoch"] if epochs is None else epochs)
        es_patience, es_after = int(early_stop_patience or 0), int(early_stop_after_epoch or 0)
        if es_patience > 0 and val_rows:
            val_every = 1
        self.early_stop = {"patience": es_patience, "after_epoch": es_after, "stopped": False, "best_epoch": None}
        ok_idx, bad = self._partition(train_rows)
        if bad:
            log.warning("pretrain: %d/%d rows have operators outside the frozen vocabulary; dropped",
                        len(bad), len(train_rows))
        rows = [train_rows[i] for i in ok_idx]
        stats: Dict[str, Any] = {"epochs": epochs, "n_train": len(rows), "n_dropped": len(bad),
                                 "n_val": len(val_rows), "val": [], "early_stop": self.early_stop}
        with Timer(self.device) as t_feat:
            ds = self._dataset(rows, with_labels=True)
        grouped = isinstance(self.crit, GroupedRankLoss)
        if grouped:
            sampler = grouped_sampler([r.qid for r in rows], int(self.hp["batch_size"]), self.seed,
                                      config.N_ARMS, log, "aimai pretrain")
            if config.N_ARMS is None:
                self.crit.size_source = sampler    # variable arm sets: the loss reads each batch's group sizes
            loader = DataLoader(ds, batch_sampler=sampler)
            self.crit.set_grouped(True)
            log.info("aimai pretrain: grouped batches for %s (lambda=%s): %d batches of %s groups x %s arms",
                     self.crit.mode, self.crit.lam, len(loader), sampler.groups_per_batch, config.N_ARMS)
        else:
            loader = DataLoader(ds, batch_size=int(self.hp["batch_size"]), shuffle=True,
                                generator=torch.Generator().manual_seed(int(self.seed)))
        best_p90, wait = float("inf"), 0
        with Timer(self.device) as t_train:
            start = self.pretrain_epochs_done
            e = start
            while e < epochs:
                nxt = min(epochs, e + max(1, int(val_every)))
                self._train_epochs(loader, e, nxt, self._pretrain_scheduler)
                e = nxt
                self.pretrain_epochs_done = e
                if val_rows:
                    v = self.evaluate(val_rows)
                    v["epoch"] = e
                    stats["val"].append(v)
                    log.info("pretrain epoch %d/%d val q50=%.3f q90=%.3f", e, epochs, v["q_50"], v["q_90"])
                    if es_patience > 0 and e - 1 >= es_after:
                        p90 = v.get("q_90", float("inf"))
                        if p90 < best_p90:
                            best_p90, wait = p90, 0
                            self.early_stop["best_epoch"] = e
                        else:
                            wait += 1
                        if wait >= es_patience:
                            self.early_stop["stopped"] = True
                            break
        self.model.eval()
        if grouped:
            self.crit.set_grouped(False)           # stream updates: one arm per query -> MSE only
        self.epochs_run = self.pretrain_epochs_done - start
        stats["epochs_run"] = self.epochs_run
        # Stream phase: 'hold' keeps the final pretraining lr (constant LambdaLR).
        base = float(self.hp["learning_rate"])
        self.update_lr_factor = float(self.optimizer.param_groups[0]["lr"]) / base
        self._update_scheduler = self._make_update_scheduler()
        stats["final_lr"] = float(self.optimizer.param_groups[0]["lr"])
        stats["update_lr_mode"] = self.update_lr_mode
        stats["train"] = self.evaluate(rows)
        self.timings["pretrain_featurize_ms"] = t_feat.ms
        self.timings["pretrain_train_ms"] = t_train.ms
        stats["featurize_ms"] = t_feat.ms
        stats["train_ms"] = t_train.ms
        return stats

    def score(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[Optional[float]]:
        """Normalized prediction per row (same order); None for a plan whose
        (Node Type, Parallel Aware) pairs are not all in the frozen vocabulary.
        Never reads label_ms. Records timings['featurize_ms'|'score_ms']."""
        import torch
        from torch.utils.data import DataLoader
        if self.model is None:
            raise RuntimeError("model not built: fit_vocab()/load() first")
        out: List[Optional[float]] = [None] * len(rows)
        with Timer(self.device) as t_feat:
            ok_idx, bad = self._partition(rows)
            ds = self._dataset([rows[i] for i in ok_idx], with_labels=False) if ok_idx else None
        self.last_unscorable = {rows[i].qid + "/" + rows[i].arm: v for i, v in bad.items()}
        if bad:
            log.warning("score: %d/%d rows unscorable (unseen operators), e.g. %s",
                        len(bad), len(rows), next(iter(self.last_unscorable.items())))
        with Timer(self.device) as t_score:
            if ds is not None:
                loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False)
                self.model.eval()
                preds: List[float] = []
                with torch.no_grad():
                    for x, _y in loader:
                        p = self.model(x.to(self.device)).reshape(-1)
                        preds.extend(p.detach().float().cpu().numpy().tolist())
                for i, p in zip(ok_idx, preds):
                    out[i] = float(p)
        self.timings["featurize_ms"] = t_feat.ms
        self.timings["score_ms"] = t_score.ms
        return out

    def predict_ms(self, rows: Sequence[Row], batch_size: int = config.SCORE_BATCH) -> List[Optional[float]]:
        """score() de-normalized to milliseconds (None preserved)."""
        norm = self.score(rows, batch_size=batch_size)
        return [None if p is None else float(self.unnormalize([p])[0]) for p in norm]

    def evaluate(self, rows: Sequence[Row]) -> Dict[str, float]:
        """q-error of predict_ms vs label_ms over the scorable labeled rows."""
        preds = self.predict_ms(rows)
        pairs = [(p, r.label_ms) for p, r in zip(preds, rows) if p is not None and r.label_ms is not None]
        st = qerror_stats([p for p, _ in pairs], [l for _, l in pairs])
        st["n_unscorable"] = len(rows) - len(pairs)
        return st

    def update(self, rows: Sequence[Row], epochs: int = config.UPDATE_EPOCHS) -> Dict:
        """k epochs of trainer.train(record=False) on `rows` (labels normalized by the
        frozen cost_norm) FROM CURRENT WEIGHTS with the persistent Adam; bs 64, shuffle
        with a private torch Generator. Rows with unseen operators are dropped."""
        import torch
        from torch.utils.data import DataLoader
        if self.model is None:
            raise RuntimeError("model not built: fit_vocab()/load() first")
        if self._update_scheduler is None:
            # update() before/without pretrain(): hold the current lr.
            self.update_lr_factor = float(self.optimizer.param_groups[0]["lr"]) / float(self.hp["learning_rate"])
            self._update_scheduler = self._make_update_scheduler()
        # config.UPDATE_LR_MODE: 'hold' -> constant LambdaLR; 'continue' -> persistent StepLR
        scheduler = self._update_scheduler if self.update_lr_mode == "hold" else self._pretrain_scheduler
        ok_idx, bad = self._partition(rows)
        rows_ok = [rows[i] for i in ok_idx if rows[i].label_ms is not None]
        stats: Dict[str, Any] = {"n_rows": len(rows), "n_used": len(rows_ok), "n_dropped": len(rows) - len(rows_ok),
                                 "epochs": int(epochs), "update_index": self.n_updates,
                                 "update_lr_mode": self.update_lr_mode}
        if bad:
            log.warning("update: %d/%d rows dropped (unseen operators)", len(bad), len(rows))
        with Timer(self.device) as t:
            if rows_ok and epochs > 0:
                ds = self._dataset(rows_ok, with_labels=True)
                x_all, y_all = ds.tensors
                stats["mse_before"] = self._mse(x_all, y_all)
                gen = torch.Generator().manual_seed(int(self.seed) * 7919 + 104729 * (self.n_updates + 1))
                loader = DataLoader(ds, batch_size=int(self.hp["batch_size"]), shuffle=True, generator=gen)
                self._train_epochs(loader, 0, int(epochs), scheduler)
                self.model.eval()
                stats["mse_after"] = self._mse(x_all, y_all)
                self.n_update_rows += len(rows_ok)
            self.n_updates += 1
        self.timings["update_ms"] = t.ms
        stats["update_ms"] = t.ms
        stats["lr"] = float(self.optimizer.param_groups[0]["lr"])
        stats["n_updates"] = self.n_updates
        return stats

    def _mse(self, x, y) -> float:
        import torch
        self.model.eval()
        with torch.no_grad():
            p = self.model(x.to(self.device)).reshape(-1)
            return float(torch.mean((p - y.to(self.device).reshape(-1)) ** 2).item())

    # ---- persistence ------------------------------------------------------
    def manifest(self) -> Dict:
        m = super().manifest()
        m.update({
            "hp": self.hp, "input_dim": self.input_dim,
            "node_parallels": list(self.ds_info.nodeParallels) if self.ds_info is not None else [],
            "col_min_max_path": self.col_min_max_path,
            "pretrain_epochs_done": self.pretrain_epochs_done, "n_updates": self.n_updates,
            "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop), "lr": self.current_lr(),
            "n_update_rows": self.n_update_rows, "update_lr_factor": self.update_lr_factor,
            "has_update_scheduler": self._update_scheduler is not None,
            "feats_per_node_type": FEATS_PER_NODE_TYPE, "tree_mode": self.tree_mode,
        })
        return m

    def save(self, tag: str = "latest") -> str:
        import torch
        if self.model is None:
            raise RuntimeError("nothing to save: model not built")
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(d, "model.pt"))
        torch.save({"optimizer": self.optimizer.state_dict(),
                    "pretrain_scheduler": self._pretrain_scheduler.state_dict(),
                    "update_scheduler": (self._update_scheduler.state_dict()
                                         if self._update_scheduler is not None else None)},
                   os.path.join(d, "optim.pt"))
        baseline_common.save_ds_info(self.ds_info, os.path.join(d, "ds_info.pkl"))
        self.write_manifest(d, {"ds_info": baseline_common.ds_info_summary(self.ds_info)})
        return d

    def load(self, tag: str = "latest") -> None:
        import torch
        d = os.path.join(self.work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        if abs(m["mini"] - self.mini) > 1e-9 or abs(m["maxi"] - self.maxi) > 1e-9:
            raise ValueError(f"label scale mismatch: manifest ({m['mini']}, {m['maxi']}) vs "
                             f"model ({self.mini}, {self.maxi})")
        self.ds_info = baseline_common.load_ds_info(os.path.join(d, "ds_info.pkl"))
        baseline_common.assert_ds_info_scale(self.ds_info, self.mini, self.maxi)
        self.hp = dict(m["hp"])
        self.tree_mode = m.get("tree_mode", self.tree_mode)
        self.args = self._make_args(None)
        self._finalize_from_ds_info()
        assert self.input_dim == m["input_dim"], (self.input_dim, m["input_dim"])
        assert list(self.ds_info.nodeParallels) == m["node_parallels"]
        self._build_model_and_optimizer()
        self.model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=self.device))
        self.model.eval()
        st = torch.load(os.path.join(d, "optim.pt"), map_location=self.device)
        self.optimizer.load_state_dict(st["optimizer"])
        self._pretrain_scheduler.load_state_dict(st["pretrain_scheduler"])
        self.pretrain_epochs_done = int(m["pretrain_epochs_done"])
        self.n_updates = int(m["n_updates"])
        self.epochs_run = int(m.get("epochs_run", 0) or 0)
        self.early_stop = dict(m.get("early_stop", {}) or {})
        self.n_update_rows = int(m.get("n_update_rows", 0))
        self.update_lr_factor = float(m["update_lr_factor"])
        if m.get("has_update_scheduler"):
            self._update_scheduler = self._make_update_scheduler()
            if st.get("update_scheduler"):
                self._update_scheduler.load_state_dict(st["update_scheduler"])
