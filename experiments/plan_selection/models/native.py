"""'native' pseudo-method: PostgreSQL's own cost estimate as the arm scorer.

score() returns the root node's 'Total Cost' of each candidate (no training, no
label scale); the harness's argmin then picks the cheapest plan by the optimizer's
own estimate. pred_ms is not defined for this method (NaN in batches.csv).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence

from .base import CostModel, Row, Timer


def root_total_cost(plan) -> Optional[float]:
    """'Total Cost' of the root node of an EXPLAIN (FORMAT JSON) plan in any of the
    collector/repo shapes: root dict, {'Plan': root}, or [{'Plan': root}]."""
    node = plan
    if isinstance(node, list):
        node = node[0] if node else None
    if isinstance(node, dict) and "Plan" in node and isinstance(node["Plan"], dict):
        node = node["Plan"]
    if not isinstance(node, dict):
        return None
    v = node.get("Total Cost")
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class NativeModel(CostModel):
    name = "native"
    #: predictions are optimizer cost units, not normalized log-ms
    predicts_ms = False

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows, **kw)
        self.n_updates = 0

    def pretrain(self, train_rows, val_rows) -> Dict:
        return {"n_train": len(train_rows), "n_val": len(val_rows), "trained": False}

    def score(self, rows: Sequence[Row], batch_size: int = 60):
        with Timer(self.device) as t:
            out = [root_total_cost(r.plan) for r in rows]
        self.timings = {"featurize_ms": 0.0, "score_ms": t.ms}
        return out

    def update(self, rows, epochs: int) -> Dict:
        self.n_updates += 1
        return {"n_rows": len(rows), "epochs": 0, "trained": False}

    def save(self, tag: str = "latest") -> str:
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        self.write_manifest(d, {"n_updates": self.n_updates})
        return d

    def load(self, tag: str = "latest") -> None:
        with open(os.path.join(self.work_dir, tag, "manifest.json")) as f:
            m = json.load(f)
        self.n_updates = int(m.get("n_updates", 0))
