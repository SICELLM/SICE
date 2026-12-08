"""Arm-selection policies for the online steering harness.

A policy is orthogonal to the cost model. It sees, per query, the model's
prediction for every candidate arm (normalized cost; argmin is scale-free) and
returns one arm per query. Predictions may be None (unscorable candidate):
the query then falls back to the default arm and is logged in
``policy.last_fallback``.

    Greedy      argmin of the predictions.
    Bootstrap   Bao-style Thompson ablation: argmin, but the model update is
                trained on a bootstrap resample WITH replacement of the newest
                rows, drawn from a private numpy Generator seeded with
                seed*1000 + batch_idx (trainer.train re-seeds global numpy).
    EpsGreedy   with probability eps pick a uniformly random NON-default arm
                (among the scorable ones), else argmin. The random draw uses a
                private Generator seeded with (seed, batch_idx) so a resumed run
                reproduces the same choices.

update_rows(rows, batch_idx) -> rows is the hook the harness calls right
before model.update(): identity for Greedy/EpsGreedy, resample for Bootstrap.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import config

DEFAULT_ARM = "default"


def _is_score(v) -> bool:
    """A usable prediction: a finite real number (None/NaN/inf = unscorable)."""
    if v is None:
        return False
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def argmin_arm(scores: Mapping[str, Optional[float]], arm_order: Sequence[str] = None) -> Optional[str]:
    """Arm with the smallest finite score; ties -> first in arm_order (config.ARM_NAMES).
    None when no arm is scorable. Arms absent from arm_order sort after it."""
    arm_order = list(config.ARM_NAMES if arm_order is None else arm_order)
    rank = {a: i for i, a in enumerate(arm_order)}
    best, best_key = None, None
    for arm, v in scores.items():
        if not _is_score(v):
            continue
        key = (float(v), rank.get(arm, len(rank)), arm)
        if best_key is None or key < best_key:
            best, best_key = arm, key
    return best


class Policy:
    """Base class. Subclasses override choose_one() and/or update_rows()."""
    name = "base"
    #: any unscorable candidate -> the query executes the default arm.
    strict_unscorable = True

    def __init__(self, seed: int = 0, arm_order: Sequence[str] = None, **kw):
        self.seed = int(seed)
        self.arm_order = list(config.ARM_NAMES if arm_order is None else arm_order)
        self.last_fallback: List[str] = []   # qids that fell back to default in the last choose()
        self.last_explore: List[str] = []    # qids where the last choose() explored (EpsGreedy)

    # ---- selection ------------------------------------------------------
    def _fallback_needed(self, scores: Mapping[str, Optional[float]]) -> bool:
        if not scores:
            return True
        if self.strict_unscorable:
            return any(not _is_score(v) for v in scores.values())
        return argmin_arm(scores, self.arm_order) is None

    def choose_one(self, qid: str, scores: Mapping[str, Optional[float]], rng: np.random.Generator) -> str:
        return argmin_arm(scores, self.arm_order)

    def choose(self, scores_by_qid: Mapping[str, Mapping[str, Optional[float]]],
               batch_idx: Optional[int] = None) -> Dict[str, str]:
        """{qid: arm}. batch_idx seeds the private RNG of stochastic policies so a
        resumed run repeats its choices; None -> a per-instance running Generator."""
        rng = self._rng(batch_idx)
        self.last_fallback = []
        self.last_explore = []
        out: Dict[str, str] = {}
        for qid, scores in scores_by_qid.items():
            if self._fallback_needed(scores):
                self.last_fallback.append(qid)
                out[qid] = DEFAULT_ARM
                continue
            arm = self.choose_one(qid, scores, rng)
            out[qid] = DEFAULT_ARM if arm is None else arm
        return out

    # ---- update hook ----------------------------------------------------
    def update_rows(self, rows: Sequence, batch_idx: int) -> list:
        """Rows the model is updated on for this batch (identity here)."""
        return list(rows)

    # ---- rng ------------------------------------------------------------
    def rng_for(self, batch_idx: int) -> np.random.Generator:
        """Private Generator for one batch: default_rng(seed*1000 + batch_idx)."""
        return np.random.default_rng(self.seed * 1000 + int(batch_idx))

    def _rng(self, batch_idx: Optional[int]) -> np.random.Generator:
        if batch_idx is None:
            if not hasattr(self, "_running_rng"):
                self._running_rng = np.random.default_rng([self.seed, 0x5EED])
            return self._running_rng
        return self.rng_for(batch_idx)

    def describe(self) -> Dict:
        return {"policy": self.name, "seed": self.seed, "strict_unscorable": self.strict_unscorable}


class Greedy(Policy):
    name = "greedy"


class Bootstrap(Policy):
    """argmin selection; the update set is a bootstrap resample (with replacement,
    same size) of the rows handed to update_rows, indices from rng_for(batch_idx)."""
    name = "bootstrap"

    def resample_indices(self, n: int, batch_idx: int) -> np.ndarray:
        return self.rng_for(batch_idx).integers(0, n, size=n)

    def update_rows(self, rows: Sequence, batch_idx: int) -> list:
        rows = list(rows)
        if not rows:
            return rows
        idx = self.resample_indices(len(rows), batch_idx)
        self.last_indices = idx
        return [rows[i] for i in idx]


class EpsGreedy(Policy):
    name = "epsgreedy"

    def __init__(self, seed: int = 0, eps: float = None, **kw):
        super().__init__(seed=seed, **kw)
        self.eps = float(config.EPS_GREEDY if eps is None else eps)

    def choose_one(self, qid: str, scores: Mapping[str, Optional[float]], rng: np.random.Generator) -> str:
        # draw the coin for every query (keeps the RNG stream aligned across eps values)
        u = rng.random()
        if u < self.eps:
            cands = [a for a in self.arm_order if a in scores and a != DEFAULT_ARM and _is_score(scores[a])]
            cands += sorted(a for a in scores if a not in self.arm_order and a != DEFAULT_ARM
                            and _is_score(scores[a]))
            if cands:
                self.last_explore.append(qid)
                return cands[int(rng.integers(0, len(cands)))]
        return argmin_arm(scores, self.arm_order)

    def describe(self) -> Dict:
        d = super().describe()
        d["eps"] = self.eps
        return d


class Margin(Policy):
    """Bao-style bypass: argmin, but a non-default arm is taken only when the
    model predicts it to be at least `margin` times faster than the default arm;
    otherwise the query keeps the default plan. Scores are normalized log costs,
    so a runtime ratio r corresponds to a score gap log(r) / (maxi - mini); the
    harness passes scale = maxi - mini. Queries kept on the default by the rule
    are listed in `last_margin` (they are not fallbacks)."""
    name = "margin"

    def __init__(self, seed: int = 0, margin: float = None, scale: float = None, **kw):
        super().__init__(seed=seed, **kw)
        self.margin = float(config.MARGIN_RATIO if margin is None else margin)
        if self.margin <= 1.0:
            raise ValueError(f"margin must be > 1 (runtime ratio), got {self.margin}")
        if scale is None or not np.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError("Margin policy needs scale = maxi - mini of the label normalizer")
        self.gap = float(np.log(self.margin)) / float(scale)
        self.last_margin: List[str] = []

    def choose(self, scores_by_qid, batch_idx=None):
        self.last_margin = []
        return super().choose(scores_by_qid, batch_idx=batch_idx)

    def choose_one(self, qid: str, scores: Mapping[str, Optional[float]], rng: np.random.Generator) -> str:
        a = argmin_arm(scores, self.arm_order)
        d = scores.get(DEFAULT_ARM)
        if a is None or a == DEFAULT_ARM or not _is_score(d):
            return a
        if float(d) - float(scores[a]) >= self.gap:
            return a
        self.last_margin.append(qid)
        return DEFAULT_ARM

    def describe(self) -> Dict:
        d = super().describe()
        d["margin"] = self.margin
        d["score_gap"] = self.gap
        return d


POLICIES = {"greedy": Greedy, "bootstrap": Bootstrap, "epsgreedy": EpsGreedy, "margin": Margin}


def make_policy(name: str, seed: int = 0, **kw) -> Policy:
    try:
        cls = POLICIES[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from None
    return cls(seed=seed, **kw)


# ---- reporting helpers (label-only baselines) ---------------------------------
def default_choice(qids: Sequence[str]) -> Dict[str, str]:
    return {q: DEFAULT_ARM for q in qids}


def oracle_choice(labels_by_qid: Mapping[str, Mapping[str, float]], arm_order: Sequence[str] = None) -> Dict[str, str]:
    """Best arm per qid from the recorded labels (ties -> arm_order)."""
    return {q: argmin_arm(labs, arm_order) for q, labs in labels_by_qid.items()}
