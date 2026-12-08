"""Training criteria for the plan-selection harness.

The paper's models are trained with MSE on min-max normalized log runtime.  For plan
steering the damage comes from the under-predicted tail on hinted plans (an over-predicted
plan is never the argmin), so `ExpectileLoss` makes the criterion asymmetric and, optionally,
runtime-weighted:

    loss = mean_i  w_i * c_i * (pred_i - y_i)^2
    c_i  = 2*tau      if y_i > pred_i   (under-prediction: the plan ran slower than predicted)
         = 2*(1-tau)  otherwise         (over-prediction)
    w_i  = clip((ms_i / ms_min)^beta, 1, cap), normalized to mean 1 over the batch,
           ms_i = exp(y_i * (maxi - mini) + mini)   (y is the normalized log-ms label)

tau = 0.5 and beta = 0 recover plain MSE exactly.  The minimizer of the asymmetric squared
error is the tau-expectile of the conditional runtime distribution, so tau > 0.5 shifts every
prediction upwards by an amount that grows with that plan's conditional spread; the
runtime weight makes a miss on a slow plan count more than the same log-ratio miss on a fast
one (regret is paid in seconds).  E[c] = 1 for symmetric residuals and the weights average
1, so the loss magnitude -- and hence the learning-rate recipe -- stays comparable to MSE.
"""
from __future__ import annotations

import collections
import math
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

LOSSES = ("mse", "expectile", "pairdiff", "ranknet", "listnet", "rawmse", "rawpairdiff", "wranknet", "wpairdiff")
RAW_UNIT_MS = 360_000.0     # raw-scale losses measure seconds in units of the collector cap (config.TIMEOUT_MS)
RANK_MODES = ("pairdiff", "ranknet", "listnet", "wranknet", "wpairdiff")
DEFAULT_GROUP_SIZE = 6      # the six hint arms of one query (config.ARM_NAMES)


class GroupedBatchSampler(Sampler):
    """Batches made of WHOLE groups (the six arms of one query, consecutive dataset
    indices in arm order), `batch_size // group_size` groups per batch, groups shuffled
    with a per-epoch seed. The loss can then reshape a batch to (n_groups, group_size)
    by position alone -- no side channel between sampler and criterion."""

    def __init__(self, groups: Sequence[Sequence[int]], batch_size: int, seed: int, group_size: Optional[int] = DEFAULT_GROUP_SIZE):
        self.groups = [list(g) for g in groups]
        self.seed = int(seed)
        self.epoch = 0
        self.batch_size = int(batch_size)
        if group_size is None:
            # VARIABLE group sizes (--arm-set bao49: one group = a query's distinct plans). Shuffled whole
            # groups are packed greedily up to batch_size rows (a group larger than batch_size is a batch of
            # its own). The loss cannot reshape by position, so every yielded batch's group sizes are queued
            # in `sizes` and GroupedRankLoss pops them in the same order (a DataLoader consumes the sampler
            # in order, one loss call per batch).
            if any(len(g) < 1 for g in self.groups):
                raise ValueError("empty group")
            self.group_size = None
            self.groups_per_batch = None
            self.sizes = collections.deque()
            return
        bad = [g for g in groups if len(g) != group_size]
        if bad:
            raise ValueError(f"{len(bad)} groups do not have exactly {group_size} rows (first: {list(bad[0])})")
        self.group_size = int(group_size)
        self.groups_per_batch = max(1, int(batch_size) // self.group_size)
        self.sizes = None

    def _packed(self, epoch: int) -> List[List[int]]:
        """Variable mode: the epoch's batches as lists of group indices."""
        order = np.random.default_rng([self.seed, epoch]).permutation(len(self.groups))
        batches, cur, n = [], [], 0
        for g in order:
            k = len(self.groups[g])
            if cur and n + k > self.batch_size:
                batches.append(cur)
                cur, n = [], 0
            cur.append(int(g))
            n += k
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        if self.group_size is None:
            batches = self._packed(self.epoch)
            self.epoch += 1
            self.sizes.clear()
            for b in batches:
                self.sizes.append([len(self.groups[g]) for g in b])
                yield [i for g in b for i in self.groups[g]]
            return
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        order = rng.permutation(len(self.groups))
        for start in range(0, len(order), self.groups_per_batch):
            yield [i for g in order[start:start + self.groups_per_batch] for i in self.groups[g]]

    def pop_sizes(self, n_rows: int) -> List[int]:
        """Group sizes of the oldest batch not yet consumed by the loss (variable mode)."""
        if not self.sizes:
            raise RuntimeError("variable-group loss called with no pending batch from the sampler")
        sz = self.sizes.popleft()
        if sum(sz) != n_rows:
            raise RuntimeError(f"variable-group loss: batch has {n_rows} rows but the sampler sent groups {sz}")
        return sz

    def __len__(self) -> int:
        if self.group_size is None:
            return len(self._packed(self.epoch))
        return math.ceil(len(self.groups) / self.groups_per_batch)


def groups_by_qid(qids: Sequence[str], group_size: int = DEFAULT_GROUP_SIZE):
    """(complete_groups, incomplete_groups): dataset indices grouped by qid in first-seen order."""
    order: List[str] = []
    members = {}
    for i, q in enumerate(qids):
        if q not in members:
            members[q] = []
            order.append(q)
        members[q].append(i)
    if group_size is None:                      # variable arm sets: every query's rows form one group
        return [members[q] for q in order], []
    complete = [members[q] for q in order if len(members[q]) == group_size]
    incomplete = [members[q] for q in order if len(members[q]) != group_size]
    return complete, incomplete


def grouped_sampler(qids: Sequence[str], batch_size: int, seed: int, group_size: int = DEFAULT_GROUP_SIZE,
                    log=None, tag: str = "pretrain") -> GroupedBatchSampler:
    """GroupedBatchSampler over the complete groups of `qids` (one qid per dataset row, dataset order);
    queries without all `group_size` labeled arms are left out (warned)."""
    complete, incomplete = groups_by_qid(qids, group_size)
    if incomplete and log is not None:
        log.warning("%s: %d queries without all %d labeled arms are left out of the grouped batches (%d rows)",
                    tag, len(incomplete), group_size, sum(map(len, incomplete)))
    if not complete:
        raise ValueError("grouped ranking loss: no query has all arms labeled")
    return GroupedBatchSampler(complete, batch_size, seed=int(seed), group_size=group_size)


def baseline_criterion(kw: dict, mini: float, maxi: float, group_size: int = DEFAULT_GROUP_SIZE):
    """Criterion of a prior method (bao / qf / aimai / e2e) from the harness's loss kwargs: nn.MSELoss()
    (the paper's criterion) or, for the grouped ranking modes, GroupedRankLoss on the method's own label
    scale -- the same pointwise-MSE + lambda * rank term SICE trains with. Returns (criterion, loss_cfg)."""
    name = kw.get("loss", "mse") or "mse"
    if name == "mse":
        return nn.MSELoss(), {"loss": "mse"}
    if name not in RANK_MODES:
        raise ValueError(f"loss {name!r} is only implemented for --method sice")
    crit = make_criterion(name, mini=mini, maxi=maxi, rank_lambda=float(kw.get("rank_lambda", 1.0)),
                          rank_temp=kw.get("rank_temp"), group_size=group_size, censor_ms=kw.get("censor_ms"))
    return crit, describe_criterion(crit)


def raw_units(x: torch.Tensor, mini: float, maxi: float, unit_ms: float = RAW_UNIT_MS) -> torch.Tensor:
    """Normalized log-ms label/prediction -> runtime in units of `unit_ms` (default: the 360 s cap).
    The log-prediction is clamped to [mini - 2, maxi + 1] so an untrained head cannot overflow exp()."""
    log_ms = (x * (maxi - mini) + mini).clamp(min=mini - 2.0, max=maxi + 1.0)
    return torch.exp(log_ms) / unit_ms


class RawMSELoss(nn.Module):
    """TRUE mean squared error on the runtime scale: the paper's 'mse' is on
    min-max normalized LOG runtime, i.e. a Q-error-like objective that weights every plan equally;
    this one is mean((s_pred - s_true)^2) with s in units of the 360 s cap, so a miss on a plan
    that runs for a minute counts ~3,600x a miss of the same ratio on a plan that runs for a
    second -- the weighting the summed-runtime objective of plan selection actually has."""

    def __init__(self, mini: float, maxi: float, unit_ms: float = RAW_UNIT_MS):
        super().__init__()
        if mini is None or maxi is None:
            raise ValueError("rawmse needs the label scale mini/maxi")
        self.mini, self.maxi, self.unit_ms = float(mini), float(maxi), float(unit_ms)

    def forward(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1)
        y = y.reshape(-1).to(pred.dtype)
        if pred.shape != y.shape:
            raise ValueError(f"pred/label size mismatch: {tuple(pred.shape)} vs {tuple(y.shape)}")
        sp = raw_units(pred, self.mini, self.maxi, self.unit_ms)
        st = raw_units(y, self.mini, self.maxi, self.unit_ms)
        return ((sp - st) ** 2).mean()

    def describe(self) -> dict:
        return {"loss": "rawmse", "unit_ms": self.unit_ms}


class GroupedRankLoss(nn.Module):
    """MSE on normalized log runtime + lam * a ranking term over the `group_size` sibling
    plans of each query (the batch must be a whole number of groups in position order --
    see GroupedBatchSampler -- and `grouped` must be True; otherwise plain MSE, which is
    what the stream updates get: one executed arm per query, no siblings).

    pairdiff : mean over ordered pairs i != j of ((p_i - p_j) - (y_i - y_j))^2 -- regresses
               the WITHIN-QUERY differences, the quantity the argmin compares (query-level
               offsets cancel).
    ranknet  : mean over pairs with y_i < y_j of softplus((p_i - p_j) / temp) -- pairwise
               logistic ordering loss (Burges et al. 2005), temp in normalized units.
    listnet  : cross-entropy between softmax(-y*scale/temp) (target: probability
               proportional to runtime^(-1/temp), i.e. top-heavy) and softmax(-p*scale/temp)
               over the six plans (Cao et al. 2007); scale = maxi - mini turns the
               normalized labels back into natural-log runtime so temp = 1 means
               "a plan k times slower gets 1/k of the probability".
    """

    def __init__(self, mode: str, lam: float = 1.0, temp: Optional[float] = None,
                 group_size: int = DEFAULT_GROUP_SIZE, mini: Optional[float] = None, maxi: Optional[float] = None,
                 pointwise: str = "log"):
        super().__init__()
        if pointwise not in ("log", "raw"):
            raise ValueError(f"pointwise must be 'log' or 'raw', got {pointwise!r}")
        self.pointwise = pointwise
        self.raw = RawMSELoss(mini, maxi) if pointwise == "raw" else None
        if mode not in RANK_MODES:
            raise ValueError(f"mode must be one of {RANK_MODES}, got {mode!r}")
        if float(lam) < 0:
            raise ValueError(f"lambda must be >= 0, got {lam}")
        self.mode = mode
        self.lam = float(lam)
        self.temp = float(temp) if temp is not None else (1.0 if mode == "listnet" else 0.05)
        if self.temp <= 0:
            raise ValueError(f"temp must be > 0, got {self.temp}")
        self.group_size = None if group_size is None else int(group_size)   # None = variable (sampler sizes)
        self.scale = float(maxi - mini) if (mini is not None and maxi is not None) else 1.0
        if mode in ("wranknet", "wpairdiff") and (mini is None or maxi is None):
            raise ValueError("runtime-weighted ranking needs the label scale mini/maxi")
        self.mini_, self.maxi_ = (float(mini) if mini is not None else None), (float(maxi) if maxi is not None else None)
        self.censor_norm = None      # normalized label of the collector cap; rows at/above it are censored (see set_censor)
        self.grouped = False
        self.n_mse_only = 0          # batches scored without a rank term (diagnostic)
        self.size_source = None      # variable-size groups: the GroupedBatchSampler whose pop_sizes() gives each batch's groups

    def set_censor(self, censor_ms: Optional[float]) -> None:
        """Treat labels at the cap as lower bounds: for those rows the pointwise term penalises only
        predictions below the cap (a stopped plan may be far slower than the cap says)."""
        if censor_ms is None:
            self.censor_norm = None
        else:
            self.censor_norm = (math.log(float(censor_ms) + 0.001) - self.mini_) / (self.maxi_ - self.mini_) - 1e-4

    def _pointwise_term(self, p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.raw is not None:
            return self.raw(p, y)
        if self.censor_norm is None:
            return ((p - y) ** 2).mean()
        cens = y >= self.censor_norm
        resid = p - y
        sq = torch.where(cens, torch.clamp(-resid, min=0.0) ** 2, resid ** 2)
        return sq.mean()

    def set_grouped(self, flag: bool) -> None:
        self.grouped = bool(flag)

    def rank_term(self, P: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        G = P.shape[1]
        if self.mode in ("wranknet", "wpairdiff"):
            # RUNTIME-WEIGHTED pairwise ranking: every pair (i, j) of a query's arms is weighted by
            # |t_i - t_j| in seconds (the runtime at stake if the pair is mis-ordered), i.e. the training analogue of
            # the runtime-weighted pairwise ranking accuracy that tracks the selected plans' execution time.
            S = raw_units(Y.detach(), self.mini_, self.maxi_, 1000.0)          # seconds
            W = (S[:, :, None] - S[:, None, :]).abs()                          # [n_groups, G, G]
            dp = P[:, :, None] - P[:, None, :]
            dy = Y[:, :, None] - Y[:, None, :]
            if self.mode == "wpairdiff":
                per = (dp - dy) ** 2
            else:
                mask = (dy < 0).to(P.dtype)                                    # y_i < y_j: want p_i < p_j
                per = F.softplus(dp / self.temp) * mask
                W = W * mask
            return (per * W).sum() / W.sum().clamp(min=1e-9)
        if self.mode == "pairdiff":
            dp = P[:, :, None] - P[:, None, :]
            dy = Y[:, :, None] - Y[:, None, :]
            return (((dp - dy) ** 2).sum(dim=(1, 2)) / (G * (G - 1))).mean()
        if self.mode == "ranknet":
            dp = P[:, :, None] - P[:, None, :]           # p_i - p_j
            dy = Y[:, :, None] - Y[:, None, :]
            mask = (dy < 0).to(P.dtype)                  # y_i < y_j: want p_i < p_j
            per = (F.softplus(dp / self.temp) * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1.0)
            return per.mean()
        q = torch.softmax(-Y * self.scale / self.temp, dim=1)
        logr = torch.log_softmax(-P * self.scale / self.temp, dim=1)
        return -(q * logr).sum(dim=1).mean()

    def forward(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        p = pred.reshape(-1)
        y = y.reshape(-1).to(p.dtype)
        if p.shape != y.shape:
            raise ValueError(f"pred/label size mismatch: {tuple(p.shape)} vs {tuple(y.shape)}")
        mse = self._pointwise_term(p, y)
        if self.grouped and self.size_source is not None and p.numel() > 0:
            return mse + self.lam * self.rank_term_var(p, y, self.size_source.pop_sizes(p.numel()))
        if self.group_size is None and self.grouped:
            raise RuntimeError("variable-size groups need size_source (the GroupedBatchSampler) to be attached")
        if not self.grouped or p.numel() == 0 or self.group_size is None or p.numel() % self.group_size != 0:
            self.n_mse_only += 1
            return mse
        P = p.view(-1, self.group_size)
        Y = y.view(-1, self.group_size)
        return mse + self.lam * self.rank_term(P, Y)

    def rank_term_var(self, p: torch.Tensor, y: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
        """rank_term over groups of different sizes (consecutive rows): the groups are padded to the largest
        and padded pairs masked out. For groups of equal size this equals rank_term exactly. pairdiff averages
        each group's mean over its own s*(s-1) ordered pairs; the weighted modes normalise by the batch's total
        weight, as rank_term does. Groups with one row have no pair and are skipped."""
        G, n = max(sizes), len(sizes)
        idx = torch.zeros(n, G, dtype=torch.long, device=p.device)
        M = torch.zeros(n, G, dtype=p.dtype, device=p.device)
        start = 0
        for g, k in enumerate(sizes):
            idx[g, :k] = torch.arange(start, start + k, device=p.device)
            M[g, :k] = 1.0
            start += k
        P, Y = p[idx] * M, y[idx] * M
        MM = M[:, :, None] * M[:, None, :] * (1.0 - torch.eye(G, dtype=p.dtype, device=p.device))[None]
        dp = P[:, :, None] - P[:, None, :]
        dy = Y[:, :, None] - Y[:, None, :]
        s = torch.tensor([float(k) for k in sizes], dtype=p.dtype, device=p.device)
        keep = s > 1
        if not bool(keep.any()):
            return p.sum() * 0.0
        if self.mode == "pairdiff":
            per = (((dp - dy) ** 2) * MM).sum(dim=(1, 2)) / (s * (s - 1)).clamp(min=1.0)
            return per[keep].mean()
        if self.mode == "ranknet":
            mask = (dy < 0).to(p.dtype) * MM                       # y_i < y_j: want p_i < p_j
            per = (F.softplus(dp / self.temp) * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1.0)
            return per[keep].mean()
        if self.mode == "listnet":
            neg = torch.finfo(p.dtype).min / 4                     # padded rows get ~zero probability
            q = torch.softmax(torch.where(M > 0, -Y * self.scale / self.temp, torch.full_like(Y, neg)), dim=1)
            logr = torch.log_softmax(torch.where(M > 0, -P * self.scale / self.temp, torch.full_like(P, neg)), dim=1)
            per = -(q * logr * M).sum(dim=1)
            return per[keep].mean()
        S = raw_units(Y.detach(), self.mini_, self.maxi_, 1000.0)
        W = (S[:, :, None] - S[:, None, :]).abs() * MM
        if self.mode == "wpairdiff":
            return (((dp - dy) ** 2) * W).sum() / W.sum().clamp(min=1e-9)
        mask = (dy < 0).to(p.dtype)                                # wranknet
        W = W * mask
        return (F.softplus(dp / self.temp) * W).sum() / W.sum().clamp(min=1e-9)

    def describe(self) -> dict:
        d = {"loss": self.mode, "lambda": self.lam, "temp": self.temp,
             "group_size": "variable" if self.group_size is None else self.group_size}
        if self.raw is not None:
            d["loss"] = "raw" + self.mode; d["pointwise"] = "raw"; d["unit_ms"] = self.raw.unit_ms
        if self.censor_norm is not None:
            d["censor_norm"] = round(self.censor_norm, 4)
        return d


class ExpectileLoss(nn.Module):
    def __init__(self, tau: float = 0.8, beta: float = 0.5, cap: float = 20.0,
                 mini: Optional[float] = None, maxi: Optional[float] = None):
        super().__init__()
        if not 0.0 < float(tau) < 1.0:
            raise ValueError(f"tau must be in (0, 1), got {tau}")
        if float(beta) < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if float(cap) < 1.0:
            raise ValueError(f"cap must be >= 1, got {cap}")
        if float(beta) > 0.0 and (mini is None or maxi is None):
            raise ValueError("runtime weights (beta > 0) need the label scale mini/maxi")
        self.tau, self.beta, self.cap = float(tau), float(beta), float(cap)
        self.mini = None if mini is None else float(mini)
        self.maxi = None if maxi is None else float(maxi)

    def weights(self, y: torch.Tensor) -> torch.Tensor:
        """Per-row runtime weights (mean 1 over the batch); ones when beta == 0."""
        if self.beta == 0.0:
            return torch.ones_like(y)
        log_ratio = y * (self.maxi - self.mini)              # log(ms_i / ms_min)
        w = torch.exp(self.beta * log_ratio).clamp(min=1.0, max=self.cap)
        return w / w.mean()

    def forward(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1)
        y = y.reshape(-1).to(pred.dtype)
        if pred.shape != y.shape:
            raise ValueError(f"pred/label size mismatch: {tuple(pred.shape)} vs {tuple(y.shape)}")
        resid = pred - y
        c = torch.where(resid < 0, torch.full_like(resid, 2.0 * self.tau), torch.full_like(resid, 2.0 * (1.0 - self.tau)))
        w = self.weights(y.detach())
        return (w * c * resid * resid).mean()

    def describe(self) -> dict:
        return {"loss": "expectile", "tau": self.tau, "beta": self.beta, "cap": self.cap}


class CensoredMSE(nn.Module):
    """MSE on normalized log runtime where labels at the cap (stopped plans) are lower bounds: only
    predictions below the cap are penalised for those rows."""

    def __init__(self, mini: float, maxi: float, censor_ms: float):
        super().__init__()
        self.censor_norm = (math.log(float(censor_ms) + 0.001) - float(mini)) / (float(maxi) - float(mini)) - 1e-4

    def forward(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        p = pred.reshape(-1); y = y.reshape(-1).to(p.dtype)
        cens = y >= self.censor_norm; resid = p - y
        return torch.where(cens, torch.clamp(-resid, min=0.0) ** 2, resid ** 2).mean()

    def describe(self) -> dict:
        return {"loss": "mse", "censor_norm": round(self.censor_norm, 4)}


def make_criterion(name: str = "mse", tau: float = 0.8, beta: float = 0.5, cap: float = 20.0,
                   mini: Optional[float] = None, maxi: Optional[float] = None,
                   rank_lambda: float = 1.0, rank_temp: Optional[float] = None,
                   group_size: int = DEFAULT_GROUP_SIZE, censor_ms: Optional[float] = None) -> nn.Module:
    """'mse' -> nn.MSELoss() (the paper's criterion); 'expectile' -> ExpectileLoss(...);
    'pairdiff' / 'ranknet' / 'listnet' -> GroupedRankLoss(mode, ...)."""
    if name == "mse":
        return CensoredMSE(mini, maxi, censor_ms) if censor_ms is not None else nn.MSELoss()
    if name == "expectile":
        return ExpectileLoss(tau=tau, beta=beta, cap=cap, mini=mini, maxi=maxi)
    if name in RANK_MODES:
        crit = GroupedRankLoss(name, lam=rank_lambda, temp=rank_temp, group_size=group_size, mini=mini, maxi=maxi)
        if censor_ms is not None:
            crit.set_censor(censor_ms)
        return crit
    if name == "rawmse":
        return RawMSELoss(mini, maxi)
    if name == "rawpairdiff":   # true (runtime-scale) MSE + lam * the within-query pairdiff term (log scale)
        return GroupedRankLoss("pairdiff", lam=rank_lambda, temp=rank_temp, group_size=group_size, mini=mini, maxi=maxi, pointwise="raw")
    raise ValueError(f"unknown loss {name!r}; choose from {LOSSES}")


def describe_criterion(crit: nn.Module) -> dict:
    if isinstance(crit, (ExpectileLoss, GroupedRankLoss, RawMSELoss, CensoredMSE)):
        return crit.describe()
    return {"loss": "mse"}
