"""QueryFormer baseline for the online steering harness (paper path: train.py:694-699 +
trainer.train, run_baselines.sh:54 hyper-parameters via config.HP['qf']).

Reproduced code paths
  * features: algorithms.queryformer.dataset_utils.QueryFormerDataset(hist_file, table_sample,
    nodes=trees, encoding=ONE Encoding, labels, ds_info, max_node=35, query_ids, args)
    (utilsTrain.py:637-664) with ONE lazily-growing Encoding kept alive for the life of the
    model and pickled with the weights; query_ids >= len(table_sample) so the 1000-dim sample
    channel is zeros instead of an unrelated synthetic query's bitmap (dataset_utils.py:149-153).
  * model: nn.Sequential(QueryFormer(emb_size=64, use_sample=True, use_hist=True),
    trainer.Prediction(393, hid_units=256)) (train.py:694-699).
  * training: trainer.train(model, loader, None, ds_info, args, crit=MSELoss, optimizer=Adam(lr)
    and scheduler=StepLR(20, 0.9) built ONCE here and passed in every call, record=False).
  * scoring: model.eval(); no_grad; model[1](model[0](batch).float()) exactly as trainer.evaluate's
    Sequential branch (trainer.py:394-405) without its double forward.

Featurization is done eagerly once per call (the repo's __getitem__ recomputes Floyd-Warshall
per access; precomputing the identical items is what lets featurize_ms be measured separately
from score_ms/update_ms).
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .. import baseline_common as bc
from .. import config, plan_text
from .base import CostModel, HeldScheduler, Row, Timer, check_update_lr_mode
from .losses import GroupedRankLoss, baseline_criterion, grouped_sampler

log = logging.getLogger("steering.qf")

# nn.Embedding capacities inside FeatureEmbed (queryformer/model.py:55-89); the dataset pads
# features with +1 (dataset_utils.py:510) so an Encoding dict of size n needs n < capacity.
EMBED_CAPACITY = {"type2idx": 30, "table2idx": 40, "col2idx": 550, "op2idx": 10, "join2idx": 300}
MAX_FILTERS = 23          # node2feature / FeatureEmbed default
MAX_NODE = 35             # utilsTrain.py:647-652 for JOB-style workloads
EMB_SIZE = 64             # train.py:696
HIDDEN_DIM = 393          # train.py:697 == 64*4 + 64//8 + 1 + 64 (sample) + 64 (hist)
BIN_NUMBER = 50
SAMPLE_DIM = 1000
ENC_DIM = 3 + MAX_FILTERS * 4 + BIN_NUMBER * MAX_FILTERS + SAMPLE_DIM   # model.py forward: 2245

_METADATA_CACHE: Dict[str, Any] = {}


# --------------------------------------------------------------------------- encoding helpers
def encoding_sizes(encoding) -> Dict[str, int]:
    return {k: len(getattr(encoding, k)) for k in EMBED_CAPACITY}


def check_encoding_capacity(encoding, capacity: Dict[str, int] = None, raise_: bool = True) -> Dict[str, int]:
    """Headroom (capacity - size - 1) per table; negative means the model would IndexError."""
    capacity = capacity or EMBED_CAPACITY
    sizes = encoding_sizes(encoding)
    headroom = {k: capacity[k] - sizes[k] - 1 for k in capacity}
    bad = {k: v for k, v in headroom.items() if v < 0}
    if bad and raise_:
        raise AssertionError(f"qf Encoding exceeds nn.Embedding capacity: sizes={sizes} "
                             f"capacity={capacity} (over: {bad})")
    return headroom


def warm_encoding(encoding, trees: Sequence[Any], max_filters: int = MAX_FILTERS) -> Dict[str, int]:
    """Assign Encoding indices for everything node2feature would encode on `trees`, in its
    order (filters' col/op, then type, join, table; BFS over nodes as topo_sort does).  Makes the
    indices a function of the vocab plans instead of the stream order.  Filters are NOT truncated
    on the trees here (node2feature does that on the trees it is fed)."""
    from collections import deque
    for root in trees:
        q = deque([root])
        while q:
            node = q.popleft()
            filters = (node.filters or [])[:max_filters]
            for col, op, _val in filters:
                encoding.encode_col(col)
                encoding.encode_op(op)
            encoding.encode_type(node.nodeType)
            encoding.encode_join(node.join)
            encoding.encode_table(node.table)
            q.extend(node.children)
    return encoding_sizes(encoding)


def tree_tokens(root, max_filters: int = MAX_FILTERS) -> Dict[str, set]:
    """The Encoding keys node2feature would look up / insert for one tree (BFS as
    topo_sort; filters truncated to max_filters exactly as node2feature does):
    {'type2idx': {...}, 'table2idx': {...}, 'col2idx': {...}, 'op2idx': {...}, 'join2idx': {...}}."""
    from collections import deque
    toks = {k: set() for k in EMBED_CAPACITY}
    q = deque([root])
    while q:
        node = q.popleft()
        for col, op, _val in (node.filters or [])[:max_filters]:
            toks["col2idx"].add(col)
            toks["op2idx"].add(op)
        toks["type2idx"].add(node.nodeType)
        toks["join2idx"].add(node.join)
        toks["table2idx"].add(node.table)
        q.extend(node.children)
    return toks


def check_trees(trees: Sequence[Any], encoding, capacity: Dict[str, int] = None,
                max_filters: int = MAX_FILTERS) -> List[Optional[str]]:
    """Per tree: None if QueryFormerDataset can encode it given the CURRENT Encoding plus the
    growth the accepted trees before it would cause, else the reason. Mirrors e2e.check_trees:
    a sequential simulation of the lazy Encoding growth against the nn.Embedding capacities
    (index = size + 1 shift, so a table may hold at most capacity - 1 entries), so handing
    exactly the accepted trees (in order) to the dataset can never overflow the model."""
    capacity = capacity or EMBED_CAPACITY
    pending = {k: set() for k in capacity}
    out: List[Optional[str]] = []
    for tr in trees:
        toks = tree_tokens(tr, max_filters)
        new = {k: {t for t in toks[k] if t not in getattr(encoding, k) and t not in pending[k]}
               for k in capacity}
        bad = None
        for k in capacity:
            have = len(getattr(encoding, k)) + len(pending[k])
            if have + len(new[k]) > capacity[k] - 1:
                bad = (f"{k} vocabulary full: {have}+{len(new[k])} > {capacity[k] - 1} "
                       f"(new: {sorted(map(str, new[k]))[:5]})")
                break
        if bad:
            out.append(bad)
            continue
        for k in capacity:
            pending[k] |= new[k]
        out.append(None)
    return out


def load_metadata(metadata_dir: str = None) -> Tuple[Any, Any]:
    """(hist_file DataFrame, table_sample ndarray) exactly as utilsTrain.py:644-645 loads them
    from metadata_dir (data/steering/metadata by default); cached per process."""
    metadata_dir = metadata_dir or bc.METADATA_DIR
    key = os.path.abspath(metadata_dir)
    if key not in _METADATA_CACHE:
        config.setup_sys_path()
        from algorithms.queryformer.dataset_utils import get_hist_file, get_job_table_sample
        bc.prepare_metadata_dir(dst_dir=metadata_dir)
        hist_file = get_hist_file(os.path.join(metadata_dir, "histogram_string.csv"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            table_sample = get_job_table_sample(os.path.join(metadata_dir, "long_df"))
        log.info("qf metadata: hist rows=%d, table_sample entries=%d", len(hist_file), len(table_sample))
        _METADATA_CACHE[key] = (hist_file, table_sample)
    return _METADATA_CACHE[key]


class _ItemsDataset(Dataset):
    """Precomputed (sample_dict, label) items of a QueryFormerDataset (identical tensors)."""
    def __init__(self, items: List[Tuple[dict, torch.Tensor]]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# --------------------------------------------------------------------------- model
class QfModel(CostModel):
    name = "qf"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, ds_info=None, encoding=None,
                 vocab_trees: Optional[Sequence[Any]] = None, metadata_dir: str = None,
                 log_path: str = None, quiet: bool = True, update_lr_mode: str = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows=vocab_rows, **kw)
        config.setup_sys_path()
        from algorithms.queryformer.dataset_utils import Encoding
        self.quiet = quiet
        self.update_lr_mode = check_update_lr_mode(update_lr_mode or config.UPDATE_LR_MODE)
        self.metadata_dir = metadata_dir or bc.METADATA_DIR
        self.hist_file, self.table_sample = load_metadata(self.metadata_dir)
        self.args = bc.make_args("qf", device=device, seed=seed,
                                 main_logger=bc.make_logger("steering.qf.trainer", log_path))
        self.crit, self.loss_cfg = baseline_criterion(kw, mini, maxi, group_size=config.N_ARMS)
        self.n_updates = 0
        self.epochs_done = 0
        self.epochs_run = 0
        self.early_stop: Dict[str, Any] = {}
        self.encoding_growth_log: List[Dict[str, int]] = []
        self.last_keep: List[int] = []                    # row indices the last featurize() kept
        self.last_reasons: List[Optional[str]] = []       # per row: None or why it was dropped
        self.last_unscorable: List[Tuple[int, str]] = []

        # ---- vocabularies (fixed BEFORE pretraining) ----
        self.ds_info = ds_info
        self.encoding = encoding
        if self.ds_info is None:
            if vocab_trees is None:
                if not vocab_rows:
                    raise ValueError("QfModel needs vocab_rows (or ds_info/vocab_trees) unless load() follows")
                vocab_trees = bc.trees_from_rows(vocab_rows)
            self.ds_info = bc.build_ds_info(None, mini, maxi, trees=vocab_trees)
        bc.assert_ds_info_scale(self.ds_info, mini, maxi)
        if self.encoding is None:
            self.encoding = Encoding(self.ds_info)
            if vocab_trees is None and vocab_rows:
                vocab_trees = bc.trees_from_rows(vocab_rows)
            if vocab_trees is not None:
                sizes = warm_encoding(self.encoding, vocab_trees)
                log.info("qf Encoding warmed from %d vocab plans: %s", len(vocab_trees), sizes)
        self.encoding_sizes_at_pretrain = encoding_sizes(self.encoding)
        check_encoding_capacity(self.encoding)

        # ---- model + persistent optimizer / scheduler ----
        self.model = self._build_model()
        self._build_optim()
        self.gen = torch.Generator().manual_seed(int(seed))

    @classmethod
    def from_saved(cls, work_dir: str, device: str, tag: str = "latest", seed: int = None,
                   **kw) -> "QfModel":
        """Resume: read work_dir/<tag>/manifest.json for (mini, maxi, seed), construct with the
        pickled ds_info/Encoding and load the weights + optimizer/scheduler state."""
        d = os.path.join(work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        ds_info = bc.load_ds_info(os.path.join(d, "ds_info.pkl"))
        encoding = bc.load_pickle(os.path.join(d, "encoding.pkl"))
        obj = cls(work_dir, device, m["seed"] if seed is None else seed, m["mini"], m["maxi"],
                  ds_info=ds_info, encoding=encoding, **kw)
        obj.load(tag)
        return obj

    # ---- construction --------------------------------------------------------
    def _build_model(self) -> nn.Sequential:
        from algorithms.queryformer.model import QueryFormer
        from trainer import Prediction
        torch.manual_seed(self.seed)
        qf = QueryFormer(emb_size=EMB_SIZE, use_sample=True, use_hist=True)      # train.py:696
        assert qf.hidden_dim == HIDDEN_DIM, qf.hidden_dim
        mlp = Prediction(HIDDEN_DIM, self.args.hid_units)                         # train.py:697-698
        model = nn.Sequential(qf, mlp)
        return model.to(self.device)

    def _build_optim(self):
        # trainer.py:699 (single-group Adam) and :763 (StepLR(20, 0.9)) built once, reused always
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 20, 0.9)

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def current_lr(self) -> float:
        return self.lr

    # ---- featurization ------------------------------------------------------
    def featurize(self, rows: Sequence[Row], with_labels: bool) -> Tuple[_ItemsDataset, Dict[str, int]]:
        """Fresh TreeNode trees per row -> capacity pre-check (check_trees) -> QueryFormerDataset
        over the rows that fit -> eager items. Returns the dataset (kept rows only, in order;
        their indices are in self.last_keep, the per-row reasons in self.last_reasons) and the
        Encoding growth caused by these rows. A row whose tokens would push an Encoding table
        past its nn.Embedding capacity is NOT handed to the dataset (score() reports None for
        it, update() skips it) instead of raising."""
        from algorithms.queryformer.dataset_utils import QueryFormerDataset
        trees = [plan_text.tree(r.plan) for r in rows]
        reasons = check_trees(trees, self.encoding)
        keep = [i for i, why in enumerate(reasons) if why is None]
        self.last_keep, self.last_reasons = keep, reasons
        self.last_unscorable = [(i, why) for i, why in enumerate(reasons) if why is not None]
        for i, why in self.last_unscorable:
            log.warning("qf unscorable row %d (%s/%s): %s", i, rows[i].qid, rows[i].arm, why)
        if with_labels:
            if any(rows[i].label_ms is None for i in keep):
                raise ValueError("featurize(with_labels=True) on rows without label_ms")
            labels = [float(rows[i].label_ms) for i in keep]
        else:
            labels = [0.0] * len(keep)
        qids = [len(self.table_sample) + i for i in range(len(keep))]   # zeros sample channel
        before = encoding_sizes(self.encoding)
        items: List[Tuple[dict, torch.Tensor]] = []
        if keep:
            ds = QueryFormerDataset(hist_file=self.hist_file, table_sample=self.table_sample,
                                    nodes=[trees[i] for i in keep], encoding=self.encoding, labels=labels,
                                    ds_info=self.ds_info, max_node=MAX_NODE, query_ids=qids,
                                    args=self.args)
            items = [ds[i] for i in range(len(ds))]
        after = encoding_sizes(self.encoding)
        growth = {k: after[k] - before[k] for k in after}
        if any(growth.values()):
            self.encoding_growth_log.append({"n_rows": len(rows), **growth})
            log.info("qf Encoding grew on %d rows: %s -> sizes %s (headroom %s)", len(rows),
                     {k: v for k, v in growth.items() if v}, after,
                     check_encoding_capacity(self.encoding, raise_=False))
        check_encoding_capacity(self.encoding)      # cannot fire: check_trees guarantees it
        if items:
            assert items[0][0]["x"].shape[-1] == ENC_DIM, items[0][0]["x"].shape
        return _ItemsDataset(items), growth

    def _loader(self, ds: Dataset, shuffle: bool, batch_size: int, batch_sampler=None) -> DataLoader:
        from algorithms.queryformer.dataset_utils import collator
        if batch_sampler is not None:                                   # whole six-arm groups (rank losses)
            return DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collator)
        if shuffle:
            return DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collator,
                              generator=self.gen)                                # utilsTrain.py:717-721
        return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    # ---- training -----------------------------------------------------------
    def _train(self, loader: DataLoader, start_epoch: int, end_epoch: int, scheduler=None):
        import trainer
        self.args.num_epoch = int(end_epoch)
        # Dropout masks come from the global torch RNG, which is not part of the saved state;
        # key it on (seed, epochs so far) so a resumed run reproduces the unresumed one
        # (trainer.train itself re-seeds numpy with args.seed on every call, trainer.py:651-652).
        torch.manual_seed(self.seed * 1_000_003 + self.epochs_done + int(start_epoch))
        self.model.train()
        sink = io.StringIO() if self.quiet else None
        ctx = contextlib.redirect_stdout(sink) if sink is not None else contextlib.nullcontext()
        with ctx:
            trainer.train(self.model, loader, None, self.ds_info, self.args, crit=self.crit,
                          optimizer=self.optimizer, scheduler=self.scheduler if scheduler is None else scheduler,
                          prints=False, record=False, start_epoch=int(start_epoch))
        self.model.eval()

    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row], epochs: int = None,
                 eval_every: int = None, early_stop_patience: int = 0,
                 early_stop_after_epoch: int = 0) -> Dict:
        """config.PRETRAIN_EPOCHS epochs of trainer.train on `train_rows` (batch 64, Adam 1e-3,
        StepLR(20,0.9)); val q-error every `eval_every` epochs (default: once at the end).
        Early stopping (repo rule: val q90, patience counted from early_stop_after_epoch,
        current weights kept) only when early_stop_patience > 0 -- the harness passes
        config.PRETRAIN_EARLY_STOP_* (0)."""
        epochs = config.PRETRAIN_EPOCHS if epochs is None else int(epochs)
        es_patience, es_after = int(early_stop_patience or 0), int(early_stop_after_epoch or 0)
        if es_patience > 0 and val_rows:
            eval_every = 1
        eval_every = epochs if not eval_every else int(eval_every)
        self.early_stop = {"patience": es_patience, "after_epoch": es_after, "stopped": False, "best_epoch": None}
        stats: Dict[str, Any] = {"n_train": len(train_rows), "n_val": len(val_rows or []),
                                 "epochs": epochs, "val": [], "early_stop": self.early_stop}
        with Timer(self.device) as tf:
            ds, growth = self.featurize(train_rows, with_labels=True)
        stats["featurize_ms"] = tf.ms
        stats["n_train_skipped"] = len(train_rows) - len(ds)
        stats["encoding_growth"] = growth
        grouped = isinstance(self.crit, GroupedRankLoss)
        if grouped:
            sampler = grouped_sampler([train_rows[i].qid for i in self.last_keep], self.args.batch_size, self.seed,
                                      config.N_ARMS, log, "qf pretrain")
            if config.N_ARMS is None:
                self.crit.size_source = sampler    # variable arm sets: the loss reads each batch's group sizes
            loader = self._loader(ds, shuffle=False, batch_size=self.args.batch_size, batch_sampler=sampler)
            self.crit.set_grouped(True)
            log.info("qf pretrain: grouped batches for %s (lambda=%s): %d batches of %s groups x %s arms",
                     self.crit.mode, self.crit.lam, len(loader), sampler.groups_per_batch, config.N_ARMS)
        else:
            loader = self._loader(ds, shuffle=True, batch_size=self.args.batch_size)
        best_p90, wait = float("inf"), 0
        done = 0
        with Timer(self.device) as tt:
            while done < epochs:
                nxt = min(epochs, done + eval_every)
                self._train(loader, start_epoch=done, end_epoch=nxt)
                done = nxt
                if val_rows:
                    ev = self.evaluate(val_rows)
                    ev["epoch"] = done
                    ev["lr"] = self.lr
                    stats["val"].append(ev)
                    log.info("qf pretrain epoch %d/%d val q50=%.3f q90=%.3f", done, epochs,
                             ev["q_50"], ev["q_90"])
                    if es_patience > 0 and done - 1 >= es_after:
                        p90 = ev.get("q_90", float("inf"))
                        if p90 < best_p90:
                            best_p90, wait = p90, 0
                            self.early_stop["best_epoch"] = done
                        else:
                            wait += 1
                        if wait >= es_patience:
                            self.early_stop["stopped"] = True
                            break
        if grouped:
            self.crit.set_grouped(False)           # stream updates: one arm per query -> MSE only
        stats["train_ms"] = tt.ms
        stats["epochs_run"] = done
        self.epochs_run = done
        self.epochs_done += done
        self.timings["pretrain_ms"] = tf.ms + tt.ms
        stats["lr"] = self.lr
        return stats

    def update(self, rows: Sequence[Row], epochs: int) -> Dict:
        """`epochs` epochs of trainer.train on `rows` from the current weights with the
        persistent optimizer. update_lr_mode 'hold' (config default) passes a HeldScheduler
        so the learning rate stays at its end-of-pretraining value; 'continue' lets the
        persistent StepLR keep counting epochs across updates. Rows the Encoding cannot
        take (check_trees) are skipped. n_updates counts calls (one per stream batch)."""
        with Timer(self.device) as t:
            with Timer(self.device) as tf:
                ds, growth = self.featurize(rows, with_labels=True)
            n_skipped = len(rows) - len(ds)
            if len(ds) > 0 and int(epochs) > 0:
                loader = self._loader(ds, shuffle=True, batch_size=self.args.batch_size)
                sched = HeldScheduler(self.scheduler) if self.update_lr_mode == "hold" else self.scheduler
                self._train(loader, start_epoch=0, end_epoch=int(epochs), scheduler=sched)
                self.epochs_done += int(epochs)
        self.n_updates += 1
        self.timings["update_ms"] = t.ms
        self.timings["update_featurize_ms"] = tf.ms
        return {"n_rows": len(ds), "n_skipped": n_skipped, "epochs": int(epochs), "update_ms": t.ms,
                "featurize_ms": tf.ms, "encoding_growth": growth, "lr": self.lr,
                "n_updates": self.n_updates, "update_lr_mode": self.update_lr_mode}

    # ---- scoring ------------------------------------------------------------
    def _forward(self, ds: Dataset, batch_size: int) -> List[float]:
        loader = self._loader(ds, shuffle=False, batch_size=batch_size)
        self.model.eval()
        preds: List[float] = []
        with torch.no_grad():
            for x, _y in loader:
                x = x.to(self.device)
                emb = self.model[0](x)                       # trainer.py:396
                if emb.dtype != torch.float32:
                    emb = emb.float()
                p = self.model[1](emb).view(-1)              # trainer.py:404 (no squeeze surprises)
                preds.extend(p.detach().cpu().tolist())
        return preds

    def score(self, rows: Sequence[Row], batch_size: int = None) -> List[Optional[float]]:
        """Normalized predictions (sigmoid output in ds_info.cost_norm space), row order;
        None for a row the Encoding cannot take without overflowing an nn.Embedding
        (self.last_unscorable lists (index, reason); the harness falls back to the default arm)."""
        batch_size = config.SCORE_BATCH if batch_size is None else int(batch_size)
        with Timer(self.device) as tf:
            ds, _growth = self.featurize(rows, with_labels=False)
        keep = list(self.last_keep)
        out: List[Optional[float]] = [None] * len(rows)
        with Timer(self.device) as ts:
            if len(ds):
                preds = self._forward(ds, batch_size)
                for j, i in enumerate(keep):
                    out[i] = float(preds[j])
        self.timings["featurize_ms"] = tf.ms
        self.timings["score_ms"] = ts.ms
        return out

    def score_ms(self, rows: Sequence[Row], batch_size: int = None) -> Tuple[List[Optional[float]], List[Optional[float]]]:
        norm = self.score(rows, batch_size)
        ms = [None if v is None else float(self.ds_info.cost_norm.unnormalize_labels([v])[0]) for v in norm]
        return norm, ms

    def evaluate(self, rows: Sequence[Row], batch_size: int = None) -> Dict[str, float]:
        """q-error of the de-normalized predictions against label_ms (+ normalized MSE) over
        the scorable rows."""
        norm, ms = self.score_ms(rows, batch_size)
        keep = [i for i, v in enumerate(norm) if v is not None]
        labels = [float(rows[i].label_ms) for i in keep]
        st = bc.qerror_stats([ms[i] for i in keep], labels)
        y = self.normalize(labels)
        st["mse_norm"] = float(np.mean((np.asarray([norm[i] for i in keep]) - y) ** 2)) if keep else float("nan")
        st["n_unscorable"] = len(rows) - len(keep)
        return st

    # ---- persistence ----------------------------------------------------------
    def manifest(self) -> Dict:
        m = super().manifest()
        m.update({
            "hp": {k: self.args.__dict__[k] for k in ("learning_rate", "batch_size", "hid_units")},
            "pretrain_epochs": config.PRETRAIN_EPOCHS, "epochs_done": self.epochs_done,
            "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop),
            "n_updates": self.n_updates, "lr": self.lr,
            "arch": {"emb_size": EMB_SIZE, "hidden_dim": HIDDEN_DIM, "max_node": MAX_NODE,
                     "max_filters": MAX_FILTERS, "enc_dim": ENC_DIM, "use_sample": True, "use_hist": True},
            "n_params": int(sum(p.numel() for p in self.model.parameters())),
            "ds_info": bc.ds_info_summary(self.ds_info),
            "encoding_sizes": encoding_sizes(self.encoding),
            "encoding_sizes_at_pretrain": self.encoding_sizes_at_pretrain,
            "embed_capacity": EMBED_CAPACITY,
            "encoding_headroom": check_encoding_capacity(self.encoding, raise_=False),
            "encoding_growth_log": self.encoding_growth_log,
            "table_sample_len": int(len(self.table_sample)),
            "metadata_dir": self.metadata_dir,
        })
        return m

    def save(self, tag: str = "latest") -> str:
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(d, "model.pt"))
        torch.save({"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                    "generator": self.gen.get_state(), "n_updates": self.n_updates,
                    "epochs_done": self.epochs_done, "epochs_run": self.epochs_run,
                    "early_stop": dict(self.early_stop), "encoding_growth_log": self.encoding_growth_log},
                   os.path.join(d, "train_state.pt"))
        bc.save_ds_info(self.ds_info, os.path.join(d, "ds_info.pkl"))
        bc.save_pickle(self.encoding, os.path.join(d, "encoding.pkl"))
        self.write_manifest(d)
        return d

    def load(self, tag: str = "latest") -> None:
        d = os.path.join(self.work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        assert abs(m["mini"] - self.mini) < 1e-9 and abs(m["maxi"] - self.maxi) < 1e-9, \
            f"label scale mismatch: manifest {m['mini'], m['maxi']} vs model {self.mini, self.maxi}"
        self.ds_info = bc.load_ds_info(os.path.join(d, "ds_info.pkl"))
        bc.assert_ds_info_scale(self.ds_info, self.mini, self.maxi)
        self.encoding = bc.load_pickle(os.path.join(d, "encoding.pkl"))
        assert encoding_sizes(self.encoding) == m["encoding_sizes"], "encoding pickle/manifest disagree"
        self.encoding_sizes_at_pretrain = m.get("encoding_sizes_at_pretrain", encoding_sizes(self.encoding))
        check_encoding_capacity(self.encoding)
        self.model = self._build_model()
        self.model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=self.device))
        self.model.to(self.device).eval()
        self._build_optim()
        # CPU map: the torch.Generator state must stay a CPU ByteTensor; Optimizer.load_state_dict
        # casts its state tensors to the parameters' device itself.
        st = torch.load(os.path.join(d, "train_state.pt"), map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        self.gen = torch.Generator()
        self.gen.set_state(st["generator"].cpu())
        self.n_updates = int(st["n_updates"])
        self.epochs_done = int(st["epochs_done"])
        self.epochs_run = int(st.get("epochs_run", 0) or 0)
        self.early_stop = dict(st.get("early_stop", {}) or {})
        self.encoding_growth_log = list(st.get("encoding_growth_log", []))
