"""Contract every cost model implements for the online steering harness.

A *row* is one candidate plan of one query:

    Row(qid: str, arm: str, sql: str, plan: dict, label_ms: float | None)

`plan` is ALWAYS the EXPLAIN-only root node (collector field "plan"), never the
analyzed plan, so training rows and scoring rows serialize/featurize identically.
`label_ms` is the executed runtime (config.LABEL_FIELD) or None for candidates.

All methods share one label scale: Normalizer(mini, maxi) over log(ms + 0.001)
with (mini, maxi) fixed at pretraining (see harness.label_scale) and persisted in
the manifest. `score()` returns predictions in that normalized space (argmin per
qid is scale-free) plus the de-normalized milliseconds.

Timing: every public call returns/records wall time measured with
torch.cuda.synchronize() before and after (see Timer). Model time per batch =
featurize + score + update.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass
class Row:
    qid: str
    arm: str
    sql: str
    plan: dict
    label_ms: Optional[float] = None


class Timer:
    """Context manager: GPU-synchronized wall clock in milliseconds.

    `device` = the torch device the bracketed work runs on ('cuda:1', torch.device, ...):
    both brackets call torch.cuda.synchronize(device) so the timer never waits on the
    wrong (idle) card when --device is not cuda:0. A CPU device skips the sync; None
    falls back to the CURRENT cuda device (legacy behaviour)."""
    def __init__(self, device=None):
        self.ms = 0.0
        self.device = device
        self._sync_dev = None
        if device is not None:
            try:
                import torch
                d = torch.device(device)
                self._sync_dev = d if d.type == "cuda" else False
            except Exception:  # pragma: no cover
                self._sync_dev = None

    def _sync(self):
        if self._sync_dev is False:
            return
        try:
            import torch
            if torch.cuda.is_available():
                if self._sync_dev is None:
                    torch.cuda.synchronize()
                else:
                    torch.cuda.synchronize(self._sync_dev)
        except Exception:
            pass

    def __enter__(self):
        self._sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._sync()
        self.ms = (time.perf_counter() - self._t0) * 1000.0


class HeldScheduler:
    """Scheduler stand-in for the 'hold' update rule (config.UPDATE_LR_MODE): trainer.train
    calls scheduler.step() once per epoch; this leaves the learning rates exactly where
    pretraining ended. state_dict/load_state_dict pass through to the wrapped scheduler."""

    def __init__(self, inner):
        self.inner = inner

    def step(self, *a, **k):
        return None

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, sd):
        return self.inner.load_state_dict(sd)

    @property
    def last_epoch(self):
        return getattr(self.inner, "last_epoch", None)


def check_update_lr_mode(mode: str) -> str:
    from .. import config
    if mode not in config.UPDATE_LR_MODES:
        raise ValueError(f"update_lr_mode must be one of {config.UPDATE_LR_MODES}, got {mode!r}")
    return mode


class CostModel:
    """Base class. Subclasses: models/sice.py, bao.py, qf.py, aimai.py, e2e.py."""
    name = "base"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, **kw):
        """`mini`/`maxi` = the frozen label scale (log ms). `vocab_rows` = label-free
        rows (EXPLAIN-only plans of the whole workload) used to fix vocabularies /
        padding maxima BEFORE pretraining; ignored by models that need none."""
        self.work_dir = work_dir
        self.device = device
        self.seed = seed
        self.mini, self.maxi = float(mini), float(maxi)
        os.makedirs(work_dir, exist_ok=True)
        self.timings: Dict[str, float] = {}
        # stream-phase learning-rate rule; subclasses read it in update() (config.UPDATE_LR_MODE)
        self.update_lr_mode: str = "hold"

    def timer(self) -> Timer:
        """A Timer synchronized on THIS model's device."""
        return Timer(self.device)

    def current_lr(self):
        """Learning rate(s) of the persistent optimizer (float, list, or None when untrained)."""
        return None

    # ---- lifecycle -----------------------------------------------------
    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row]) -> Dict:
        """Full training with the paper's protocol (epochs/lr/batch from config.HP).
        Returns a dict of training stats (e.g. val q-error per epoch)."""
        raise NotImplementedError

    def score(self, rows: Sequence[Row], batch_size: int = 60) -> "list[float]":
        """Predicted normalized cost per row (same order). Never uses label_ms."""
        raise NotImplementedError

    def update(self, rows: Sequence[Row], epochs: int) -> Dict:
        """Incremental fine-tune FROM CURRENT WEIGHTS on labeled rows with a
        persistent optimizer (never re-created). Returns stats."""
        raise NotImplementedError

    def save(self, tag: str = "latest") -> str:
        """Persist weights + manifest (norm, vocab/maxima, argv) under work_dir/<tag>/.
        Returns the directory. Must be sufficient for load()."""
        raise NotImplementedError

    def load(self, tag: str = "latest") -> None:
        raise NotImplementedError

    # ---- helpers shared by all -------------------------------------------
    def normalize(self, ms_list):
        import numpy as np
        x = (np.log(np.asarray(ms_list, dtype=np.float64) + 0.001) - self.mini) / (self.maxi - self.mini)
        return np.clip(x, 0.001, 1.0)

    def unnormalize(self, y_list):
        import numpy as np
        y = np.asarray(y_list, dtype=np.float64)
        return np.exp(y * (self.maxi - self.mini) + self.mini) - 0.001

    def manifest(self) -> Dict:
        return {"name": self.name, "mini": self.mini, "maxi": self.maxi, "seed": self.seed,
                "device": self.device, "update_lr_mode": getattr(self, "update_lr_mode", None)}

    def write_manifest(self, d: str, extra: Optional[Dict] = None):
        m = self.manifest()
        if extra:
            m.update(extra)
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(m, f, indent=1)
        return m
