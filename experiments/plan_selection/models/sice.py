"""SICE cost model for the online steering harness (spec: SICE, Route B).

Builds the paper's joint model exactly as train.py does for --algo llm_price_finetune
(run_main.sh flags = config.SICE_TRAIN_ARGV) WITHOUT importing train.py (it is a script):

    argsP  = utilsTrain.parse_args(argv)  + the script-scope attributes trainer.train reads
    LLM    = utilsLLM.QueryPlanPredictor(model_name, 'lora', use_sliding_window=True,
                                         window_stride_ratio=0.8, quantification='4-bit')   # train.py:264-272
    argsP.embed_size = LLM.hidden_dim                                                        # utilsLLM.py:4964
    price_model = sice_lib.build_price_embedder(argsP, device, return_price_model=True)[2] # train.py:807
    fusion = sice_lib.PRICEEmbedder(price_model, n_cross_layers=2, llm_hidden_dim=embed_size,
                                    n_heads=8, dropout_rate=argsP.cross_attn_dropout,
                                    cross_attn_direction='one', unified_window_pool=True)   # train.py:815-826
    model  = sice_lib.LLMPriceJointModel(LLM, fusion, embed_size, fusion.price_output_dim, hid_units)

Training goes through evaluation/trainer.train (record=False) with ONE persistent
optimizer/scheduler built by verbatim copies of trainer.py:658-699 (param groups) and
700-763 (LambdaLR) -- trainer.train would otherwise recreate both on every call.

Data: utilsLLM.LLMPriceDataset over (plan_text.sice_text(row.plan), the qid's padded
Canon item broadcast to its arms, normalized labels); collate = verbatim copy of
train.py:403-430 llm_price_or_collate with an explicit device. Canon padding maxima are
FIXED before construction (canon_feats.global_maxima over the label-free workload SQL)
and set on argsP (price_max_n_*) so build_price_embedder sizes the encoder to them.

Label scale (mini, maxi) is the harness's frozen scale (CostModel); ds_info exposes it
as evaluation.utils.Normalizer(mini, maxi) because trainer.train touches
ds_info.cost_norm (trainer.py:898, 915, 944).
"""
from __future__ import annotations

import json
import logging
import math
import os
import types
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .. import canon_feats, config, plan_text
from .base import CostModel, HeldScheduler, Row, Timer, check_update_lr_mode
from .losses import GroupedBatchSampler, GroupedRankLoss, describe_criterion, groups_by_qid, make_criterion

log = logging.getLogger("steering.models.sice")

LLM_FILE, PRICE_FILE, MLP_FILE, OPT_FILE = "sice_llm.pt", "sice_price.pt", "sice_mlp.pt", "sice_opt.pt"


# --------------------------------------------------------------------------- collates
def make_llm_price_collate(device):
    """Verbatim copy of train.py:381-400 (llm_price_collate) with an explicit device.
    Used when the dataset has no num_clauses column (single-clause Canon layout)."""

    def _batch_llm_inputs(texts):
        """Batch the LLMPriceDataset 'texts' column: keep it a list for the
        LLM tokenizer."""
        return list(texts)

    def llm_price_collate(batch):
        texts, pf, pm, njc, nfo, ntb, nfc, labels = zip(*batch)
        labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)
        price_feats = torch.stack([f if isinstance(f, torch.Tensor) else torch.tensor(f, dtype=torch.float32) for f in pf]).float().to(device)
        pad_masks = torch.stack([m if isinstance(m, torch.Tensor) else torch.tensor(m) for m in pm]).float().to(device)
        njcs = torch.tensor(njc, dtype=torch.float32, device=device).unsqueeze(1)
        nfos = torch.tensor(nfo, dtype=torch.float32, device=device).unsqueeze(1)
        ntbs = torch.tensor(ntb, dtype=torch.float32, device=device).unsqueeze(1)
        nfcs = torch.tensor(nfc, dtype=torch.float32, device=device).unsqueeze(1)
        return (_batch_llm_inputs(texts), price_feats, pad_masks, njcs, nfos, ntbs, nfcs), labels_tensor

    return llm_price_collate


def make_llm_price_or_collate(device):
    """Verbatim copy of train.py:403-430 (llm_price_or_collate, --price_n_or multi-clause
    layout) with an explicit device instead of the script-global one."""

    def _batch_llm_inputs(texts):
        return list(texts)

    def llm_price_or_collate(batch):
        texts, pf, pm, njc, nfo, ntb, nfc, nc, labels = zip(*batch)
        labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)
        # Each pf[i]/pm[i] is (max_clauses, *) → stack gives (batch, max_clauses, *).
        price_feats = torch.stack([f if isinstance(f, torch.Tensor) else torch.tensor(f, dtype=torch.float32) for f in pf]).float().to(device)
        pad_masks = torch.stack([m if isinstance(m, torch.Tensor) else torch.tensor(m) for m in pm]).float().to(device)
        njcs = torch.tensor(njc, dtype=torch.float32, device=device).unsqueeze(1)
        nfos = torch.tensor(nfo, dtype=torch.float32, device=device).unsqueeze(1)
        ntbs = torch.tensor(ntb, dtype=torch.float32, device=device).unsqueeze(1)
        nfcs = torch.tensor(nfc, dtype=torch.float32, device=device).unsqueeze(1)
        num_clauses = torch.tensor(nc, dtype=torch.long, device=device)
        # Flatten (batch, max_clauses, *) → (batch * max_clauses, *) for both
        # the feature tensor (3D) and the padding mask (3D).
        if price_feats.dim() == 3:
            bsz, max_c, flat_size = price_feats.shape
            price_feats = price_feats.view(bsz * max_c, flat_size)
        if pad_masks.dim() == 3:
            bsz, max_c, mask_len = pad_masks.shape
            pad_masks = pad_masks.view(bsz * max_c, mask_len)
        return (_batch_llm_inputs(texts), price_feats, pad_masks, njcs, nfos, ntbs, nfcs, num_clauses), labels_tensor

    return llm_price_or_collate


# --------------------------------------------------------------------------- optimizer / scheduler
def build_optimizer(model, args):
    """Verbatim copy of trainer.py:656-699 (the `if not optimizer:` branch of train())."""
    lr = args.learning_rate

    if args.algo == "llm_price_finetune":
        # Separate parameter groups with different LRs
        _raw_price_lr = getattr(args, 'price_warmup_lr', None)
        price_lr = _raw_price_lr if _raw_price_lr is not None else (1e-3 if getattr(args, 'price_random_init', False) else 2.85e-5)

        # Split cross-attention params from PRICE core if available
        _has_cross_attn = hasattr(model.price, 'cross_attn_parameters')
        if _has_cross_attn:
            _ca_lr_arg = getattr(args, 'cross_attn_lr', None)
            # cross-attn group keeps the same base LR as the LLM/LoRA group
            # by default (same `lr`).
            _cross_attn_lr = _ca_lr_arg if _ca_lr_arg is not None else lr
            price_core_params = [p for p in model.price.price_core_parameters() if p.requires_grad]
            cross_attn_params = [p for p in model.price.cross_attn_parameters() if p.requires_grad]
            # Include refined_llm_proj if present (BiCrossAttn with refined pooling)
            if hasattr(model, 'refined_llm_proj') and model.refined_llm_proj is not None:
                cross_attn_params += [p for p in model.refined_llm_proj.parameters() if p.requires_grad]
            param_groups = [
                {'params': [p for p in model.llm.parameters() if p.requires_grad], 'lr': lr},
                {'params': price_core_params, 'lr': price_lr},
                {'params': cross_attn_params, 'lr': _cross_attn_lr},
                {'params': [p for p in model.mlp.parameters() if p.requires_grad], 'lr': lr},
            ]
            print(f"[Optimizer] Cross-attn param group: lr={_cross_attn_lr} "
                  f"({len(cross_attn_params)} params, "
                  f"{sum(p.numel() for p in cross_attn_params)} elements)")
        else:
            param_groups = [
                {'params': [p for p in model.llm.parameters() if p.requires_grad], 'lr': lr},
                {'params': [p for p in model.price.parameters() if p.requires_grad], 'lr': price_lr},
                {'params': [p for p in model.mlp.parameters() if p.requires_grad], 'lr': lr},
            ]
        # Drop empty param groups so the optimizer / scheduler match the
        # 3-group concat setup when cross-attn has no params (cx=0).
        param_groups = [g for g in param_groups if len(g['params']) > 0]
        optimizer = torch.optim.Adam(param_groups)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return optimizer


def build_scheduler(optimizer, args, epochs, model):
    """Copy of the `if not scheduler:` branch of trainer.train(): its LambdaLR lambdas go
    to `model`'s optimizer groups by their contents, as train() hands them out
    (trainer.group_lambdas); `epochs` = args.num_epoch at pretraining (only the cosine
    variants read it)."""
    import trainer  # evaluation/trainer.py, on the path after config.setup_sys_path()
    lr = args.learning_rate
    lr_schedule = getattr(args, 'lr_schedule', 'step')
    price_lr_schedule = getattr(args, 'price_lr_schedule', None) or lr_schedule
    warmup_epochs = getattr(args, 'warmup_epochs', 3)

    def make_lambda(schedule_type):
        """Create a lr_lambda function for a given schedule type."""
        if schedule_type == 'cosine':
            def fn(epoch):
                return max(1e-7, 0.5 * (1 + math.cos(math.pi * epoch / epochs)))
            return fn
        elif schedule_type == 'warmup_cosine':
            def fn(epoch):
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs
                progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
                return max(1e-7, 0.5 * (1 + math.cos(math.pi * progress)))
            return fn
        else:  # step
            def fn(epoch):
                return 0.9 ** (epoch // 20)
            return fn

    if args.algo == "llm_price_finetune" and getattr(args, 'price_random_init', False):
        # Random init: PRICE group uses 1e-3 base lr, drops to 2e-5 after warmup
        # Other groups (LLM, MLP, gate) use their regular schedule
        _raw_price_lr = getattr(args, 'price_warmup_lr', None)
        _price_lr_eff = _raw_price_lr if _raw_price_lr is not None else 1e-3
        _finetune_lr = 2e-5
        _price_warmup = getattr(args, 'price_warmup_epochs', 0)

        def _price_random_fn(epoch, _plr=_price_lr_eff, _flr=_finetune_lr, _pw=_price_warmup):
            if epoch < _pw:
                return 1.0
            else:
                return _flr / _plr
        regular_fn = make_lambda(lr_schedule)
        # Apply the price-random schedule ONLY to the PRICE_core group.
        lambdas = trainer.group_lambdas(model, optimizer, price_fn=_price_random_fn, other_fn=regular_fn)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        print(f"[Scheduler] Random init: PRICE lr={_price_lr_eff} for first {_price_warmup} epochs, then {_finetune_lr}, others={lr_schedule}")
    elif args.algo == "llm_price_finetune" and price_lr_schedule != lr_schedule:
        # Separate schedules: the PRICE_core group follows price_lr_schedule,
        # every other group (LLM, cross_attn, MLP) lr_schedule
        llm_fn = make_lambda(lr_schedule)
        price_fn = make_lambda(price_lr_schedule)
        lambdas = trainer.group_lambdas(model, optimizer, price_fn=price_fn, other_fn=llm_fn)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        print(f"[Scheduler] Separate: LLM={lr_schedule}, PRICE={price_lr_schedule}, warmup={warmup_epochs if 'warmup' in lr_schedule or 'warmup' in price_lr_schedule else 'N/A'}")
    elif lr_schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        print(f"[Scheduler] CosineAnnealingLR: T_max={epochs}, eta_min=1e-6")
    elif lr_schedule == 'warmup_cosine':
        fn = make_lambda('warmup_cosine')
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, fn)
        print(f"[Scheduler] WarmupCosine: warmup={warmup_epochs}, T_max={epochs}")
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 20, 0.9)
    return scheduler


# Scheduler stand-in for lr_mode='hold' (shared with qf / e2e): trainer.train calls .step()
# once per epoch; this leaves the learning rates where pretraining ended.
_HeldScheduler = HeldScheduler


# --------------------------------------------------------------------------- helpers
def qerror_stats(pred_ms, label_ms) -> Dict[str, float]:
    """max(p/l, l/p) summary in ms space (trainer.print_qerror's statistics, no printing)."""
    p = np.asarray(pred_ms, dtype=np.float64)
    l = np.asarray(label_ms, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(l) & (p > 0) & (l > 0)
    if not mask.any():
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "q90": float("nan"),
                "q95": float("nan"), "max": float("nan")}
    q = np.maximum(p[mask] / l[mask], l[mask] / p[mask])
    return {"n": int(mask.sum()), "median": float(np.median(q)), "mean": float(q.mean()),
            "q90": float(np.percentile(q, 90)), "q95": float(np.percentile(q, 95)), "max": float(q.max())}


def _file_logger(name: str, path: str) -> logging.Logger:
    """Private file logger (trainer.train calls args.main_logger.info per batch)."""
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    path = os.path.abspath(path)
    if not any(getattr(h, "baseFilename", None) == path for h in lg.handlers):
        h = logging.FileHandler(path, mode="a")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        lg.addHandler(h)
    return lg


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def pin_llm_to_device(LLM, dev: torch.device) -> Dict[str, Any]:
    """Put the whole 4-bit backbone on ONE device.

    utilsLLM's sentence-transformers loader hard-codes device_map='auto' (utilsLLM.py:870);
    with several visible GPUs accelerate shards the model and installs AlignDevicesHooks
    that keep routing inputs to the shard devices even after .to(dev). Remove the hooks,
    move params + buffers, and verify. No-op when everything is already on dev."""
    from accelerate.hooks import remove_hook_from_module
    m = LLM.model
    devs = {p.device for p in m.parameters()} | {b.device for b in m.buffers()}
    # PeftModel.__getattr__ forwards hasattr() to the base model, so test ownership
    # (accelerate's remove_hook_from_submodules would delattr on the wrapper and fail).
    hooked = [sub for _, sub in m.named_modules() if "_hf_hook" in vars(sub)]
    info = {"before": sorted(str(d) for d in devs), "hooked_modules": len(hooked),
            "hf_device_map": dict(getattr(m, "hf_device_map", {}) or {})}
    for sub in hooked:
        remove_hook_from_module(sub)
    LLM.to(dev)
    m.hf_device_map = {"": dev.index if dev.index is not None else dev.type}
    bad = [(n, str(p.device)) for n, p in m.named_parameters() if p.device != dev]
    bad += [(n, str(b.device)) for n, b in m.named_buffers() if b.device != dev]
    if bad:
        raise RuntimeError(f"LLM tensors still off {dev}: {bad[:5]}")
    if [n for n, sub in m.named_modules() if "_hf_hook" in vars(sub)]:
        raise RuntimeError("accelerate hooks survived removal")
    return info


# --------------------------------------------------------------------------- the model
class SiceModel(CostModel):
    """SICE (LLM+Canon joint model, LoRA, 4-bit) behind the CostModel contract.

    Constructor keywords beyond CostModel's:
      maxima          fixed Canon slot maxima (canon_feats.MAXIMA_KEYS); when None they are
                      the frozen maxima of the WHOLE workload (canon_feats.workload_maxima:
                      all workload SQL, label-free, persisted at config.canon_maxima_path(db):
                      config.CANON_MAXIMA_JSON for the default database, <stem>_<db>.json for
                      any other) merged with the SQL of `vocab_rows`.
      db_name         Canon statistics database (default config.db_name(), i.e. config.DB_NAME
                      unless the harness --db-name selected another one). It selects
                      canon/statistics/<db>, the raw feature cache directory and the maxima file.
      verify_db       check up front that every vocab query's tables exist in those statistics
                      (canon_feats.assert_workload_db). Default: only when db_name is not the
                      default database, so the imdb path does no extra work; True/False force it.
      cache_qids      qids whose raw Canon features may be served from / written to the
                      shared disk cache (the harness passes the pretrain qids). Every other
                      query (the stream) is featurized from SQL at first use INSIDE the
                      timed featurize() bracket, so featurize_ms carries the real SQL->Canon
                      cost like the tree featurizers of the other methods. None (default) =
                      no disk cache at all.
      canon_cache_dir per-qid raw feature cache (default canon_feats.DEFAULT_CACHE_DIR).
      argv            train.py argv tail (default config.SICE_TRAIN_ARGV).
      score_batch     candidates per forward pass in score() (default config.SCORE_BATCH);
                      halved on CUDA OOM down to 1 and kept for later calls.
      lr_mode / update_lr_mode
                      'hold' (default, config.UPDATE_LR_MODE): the learning rates stay
                      where pretraining left them during stream updates; 'continue': the
                      persistent LambdaLR keeps stepping once per update epoch exactly as
                      trainer.train does.
      log_dir         where train.log / inference.log go (default work_dir).
    """
    name = "sice"

    def __init__(self, work_dir: str, device: str, seed: int, mini: float, maxi: float,
                 vocab_rows: Optional[Sequence[Row]] = None, *, maxima: Optional[Dict[str, int]] = None,
                 canon_cache_dir: Optional[str] = None, argv: Optional[Sequence[str]] = None,
                 score_batch: int = config.SCORE_BATCH, lr_mode: Optional[str] = None,
                 update_lr_mode: Optional[str] = None, cache_qids: Optional[Iterable[str]] = None,
                 log_dir: Optional[str] = None, loss: str = config.LOSS, loss_tau: float = config.LOSS_TAU,
                 loss_beta: float = config.LOSS_BETA, loss_cap: float = config.LOSS_CAP,
                 rank_lambda: float = config.RANK_LAMBDA, rank_temp: Optional[float] = config.RANK_TEMP,
                 censor_ms: Optional[float] = None,
                 db_name: Optional[str] = None, verify_db: Optional[bool] = None, **kw):
        super().__init__(work_dir, device, seed, mini, maxi, vocab_rows=vocab_rows, **kw)
        # training criterion for pretraining AND stream updates (models/losses.py): 'mse' is the
        # paper's; 'expectile' = asymmetric, runtime-weighted squared error; 'pairdiff' /
        # 'ranknet' / 'listnet' = MSE + a within-query ranking term over the six arms, active
        # in pretraining only (grouped batches; stream updates see one arm per query) -- §5b
        self.crit = make_criterion(loss, tau=loss_tau, beta=loss_beta, cap=loss_cap, mini=mini, maxi=maxi,
                                   rank_lambda=rank_lambda, rank_temp=rank_temp, group_size=config.N_ARMS, censor_ms=censor_ms)
        self.loss_cfg = describe_criterion(self.crit)
        self._last_kept_qids: List[str] = []
        if lr_mode is not None and update_lr_mode is not None and lr_mode != update_lr_mode:
            raise ValueError(f"lr_mode={lr_mode!r} conflicts with update_lr_mode={update_lr_mode!r}")
        self.update_lr_mode = check_update_lr_mode(lr_mode or update_lr_mode or config.UPDATE_LR_MODE)
        config.setup_sys_path()
        self.score_batch = int(score_batch)
        # Canon statistics database: config.db_name() unless the caller (harness --db-name) says
        # otherwise. It picks canon/statistics/<db>, the raw feature cache and the maxima file --
        # featurizing a query against ANOTHER database's statistics yields zero-filled features.
        self.db_name = db_name or config.db_name()
        self.canon_cache_dir = canon_cache_dir or canon_feats.default_cache_dir(self.db_name)
        self.cache_qids: Optional[set] = None if cache_qids is None else set(cache_qids)
        self.n_epochs_trained = 0
        self.n_updates = 0
        self.epochs_run = 0
        self.early_stop: Dict[str, Any] = {}
        self.last_unscorable: List[Tuple[str, str]] = []

        # ---- argsP: parse_args(argv) + the script-scope attributes trainer needs (spec step 1)
        argsP = canon_feats.build_argsP(argv)
        argsP.seed = int(seed)
        argsP.device = device
        argsP.checkpoint_interval = 0
        argsP.early_stop_patience = 0
        argsP.early_stop_after_epoch = 0
        argsP.max_queries = -1
        argsP.embeddings_exist = False
        argsP.card = False
        argsP.freeze_llm_until_epoch = 0
        log_dir = log_dir or work_dir
        os.makedirs(log_dir, exist_ok=True)
        argsP.log_file = os.path.join(log_dir, "train.log")
        argsP.main_logger = _file_logger(f"steering.sice.main.{os.path.abspath(log_dir)}", argsP.log_file)
        argsP.inference_logger = _file_logger(f"steering.sice.inference.{os.path.abspath(log_dir)}",
                                              os.path.join(log_dir, "inference.log"))
        self.argsP = argsP

        # ---- cross-database guard: with a NON-default database the whole vocabulary is checked
        # against the loaded statistics once, here, OUTSIDE every timed featurize() bracket
        # (per-query the check costs nothing and stays on inside canon_feats.check_fallbacks).
        self.verify_db = (self.db_name != config.DB_NAME) if verify_db is None else bool(verify_db)
        if self.verify_db and vocab_rows:
            vocab_sql: Dict[str, str] = {}
            for r in vocab_rows:
                vocab_sql.setdefault(r.qid, r.sql)
            canon_feats.assert_workload_db(vocab_sql, db_name=self.db_name, label="sice vocab")

        # ---- Canon maxima fixed BEFORE construction: the frozen
        # maxima of the WHOLE workload (label-free), never of the qids collected so far.
        self.maxima_source = "argument"
        if maxima is None:
            sql_by_qid: Dict[str, str] = {}
            for r in (vocab_rows or []):
                sql_by_qid.setdefault(r.qid, r.sql)
            # the JOB-D .sql directory when these ARE its queries on the default database
            # (unchanged), else the vocabulary itself -- a bank whose qids come from an
            # --ids-file/--qid-offset has no directory to be read out of (canon_feats)
            maxima = canon_feats.workload_maxima(
                argsP, db_name=self.db_name,
                **canon_feats.maxima_workload_kw(sql_by_qid, db_name=self.db_name,
                                                 sql_source="sice vocab_rows"))
            self.maxima_source = f"workload:{maxima.get('source')}:{maxima.get('path')}"
        self.maxima = {k: int(maxima[k]) for k in canon_feats.MAXIMA_KEYS}
        canon_feats.apply_maxima_to_args(argsP, self.maxima)
        self.canon = canon_feats.CanonFeaturizer(argsP, self.maxima, cache_dir=self.canon_cache_dir,
                                                 db_name=self.db_name)
        self._collate = (make_llm_price_or_collate(device) if self.canon.multi_clause
                         else make_llm_price_collate(device))

        # ---- seed as train.py:349-352
        torch.manual_seed(argsP.seed)
        torch.cuda.manual_seed_all(argsP.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # ---- model (spec steps 2, 4)
        import sice_lib
        import utilsLLM
        from utils import Normalizer  # evaluation/utils.py (the module trainer imports)
        dev = torch.device(device)
        if dev.type == "cuda":
            # QueryPlanPredictor hard-codes device_map=self.device='cuda' (utilsLLM.py:155,537):
            # make 'cuda' resolve to the requested card so the 4-bit weights land there.
            torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
        LLM = utilsLLM.QueryPlanPredictor(
            argsP.model_name,
            argsP.llm_mode,
            use_sliding_window=True,
            window_stride_ratio=0.8,
            quantification=argsP.quantification,
        )
        self.llm_placement = pin_llm_to_device(LLM, dev)
        if self.llm_placement["hooked_modules"]:
            # device_map='auto' (utilsLLM.py:870) sharded the backbone across every visible
            # card; harness.pin_visible_gpu restricts CUDA_VISIBLE_DEVICES so this only
            # happens when the process was launched with several cards visible.
            log.warning("sice: the 4-bit LLM was sharded over %s by device_map='auto' and re-pinned to %s "
                        "(%d hooked modules); launch with CUDA_VISIBLE_DEVICES=<card> to avoid touching "
                        "other GPUs", self.llm_placement["before"], dev, self.llm_placement["hooked_modules"])
        LLM.device = dev
        LLM.stats_token_dim = int(getattr(argsP, "stats_token_dim", 5))
        LLM.stats_token_str = getattr(argsP, "stats_token_str", "[STAT]")
        argsP.embed_size = LLM.hidden_dim
        self.llm = LLM

        _, _, price_model = sice_lib.build_price_embedder(argsP, dev, return_price_model=True)
        n_cross = int(getattr(argsP, "n_cross_layers", 2))
        assert n_cross > 0, "steering SICE is the cross-attention design (n_cross_layers > 0)"
        fusion = sice_lib.PRICEEmbedder(
            price_model,
            n_cross_layers=n_cross,
            llm_hidden_dim=argsP.embed_size,
            n_heads=8,
            dropout_rate=getattr(argsP, "cross_attn_dropout", 0.1),
            cross_attn_direction=getattr(argsP, "cross_attn_direction", "one"),
            unified_window_pool=getattr(argsP, "unified_window_pool", False),
        )
        # --price_random_init: train.py:827-833 copies nothing from the cx=0 embedder.
        assert getattr(argsP, "price_random_init", False), "config.SICE_TRAIN_ARGV must carry --price_random_init"
        self.model = sice_lib.LLMPriceJointModel(LLM, fusion, argsP.embed_size, fusion.price_output_dim, argsP.hid_units)
        self.model.to(dev)
        self.model.eval()
        self.embed_size = int(argsP.embed_size)
        self.price_output_dim = int(fusion.price_output_dim)

        # ---- persistent optimizer / scheduler (trainer.train recreates them when None)
        self.opt = build_optimizer(self.model, argsP)
        self.sched = build_scheduler(self.opt, argsP, int(argsP.num_epoch), self.model)
        # ---- what trainer.train touches on ds_info: cost_norm (lines 898, 915, 944)
        self.ds_info = types.SimpleNamespace(cost_norm=Normalizer(self.mini, self.maxi), card_norm=None)

    # ------------------------------------------------------------------ featurization
    def featurize(self, rows: Sequence[Row], tag: Optional[str] = None):
        """(texts, items, ok) for rows: texts = plan_text.sice_text(row.plan); items = the
        qid's padded Canon item (arm-invariant, memoized per qid until forget()); ok[i]
        False when the query overflows the frozen maxima (row cannot be scored/trained on).
        Canon features come from the shared disk cache ONLY for qids in self.cache_qids
        (pretrain set); every other query is featurized from its SQL here, inside the
        timed bracket. Timed into self.timings['featurize_ms'] (+ 'featurize_text_ms',
        'featurize_canon_ms', 'featurize_canon_sql_ms' = the generate_price_features part,
        'featurize_n_fresh' = queries featurized from SQL in this call)."""
        with Timer(self.device) as t_all:
            with Timer(self.device) as t_text:
                texts = [plan_text.sice_text(r.plan, self.argsP) for r in rows]
            with Timer(self.device) as t_canon:
                pairs: Dict[str, str] = {}
                for r in rows:
                    pairs.setdefault(r.qid, r.sql)
                cached = [(q, s) for q, s in pairs.items() if self.cache_qids is not None and q in self.cache_qids]
                fresh = [(q, s) for q, s in pairs.items() if self.cache_qids is None or q not in self.cache_qids]
                got: Dict[str, tuple] = {}
                sql_ms = 0.0
                n_fresh = 0
                if cached:
                    got.update(self.canon.features_many(cached, tag=tag, use_cache=True))
                    sql_ms += self.canon.last_featurize_ms
                n0 = self.canon.n_featurized
                if fresh:
                    got.update(self.canon.features_many(fresh, tag=tag, use_cache=False))
                    sql_ms += self.canon.last_featurize_ms
                n_fresh = self.canon.n_featurized - n0
            items = [got.get(r.qid) for r in rows]
            ok = [it is not None for it in items]
        self.timings["featurize_ms"] = t_all.ms
        self.timings["featurize_text_ms"] = t_text.ms
        self.timings["featurize_canon_ms"] = t_canon.ms
        self.timings["featurize_canon_sql_ms"] = sql_ms
        self.timings["featurize_n_fresh"] = n_fresh
        self.last_unscorable = [(r.qid, r.arm) for r, o in zip(rows, ok) if not o]
        for qid, arm in self.last_unscorable:
            log.warning("sice: qid %s arm %s overflows the Canon maxima; unscorable", qid, arm)
        return texts, items, ok

    def _dataset(self, texts, items, labels_norm):
        import utilsLLM
        nc = [it[6] for it in items]
        return utilsLLM.LLMPriceDataset(
            list(texts), [it[0] for it in items], [it[1] for it in items],
            [it[2] for it in items], [it[3] for it in items], [it[4] for it in items], [it[5] for it in items],
            [float(x) for x in labels_norm],
            num_clauses_per_query=nc if self.canon.multi_clause else None)

    def _loader(self, ds, batch_size: int, shuffle: bool):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=self._collate)

    def _labeled(self, rows: Sequence[Row], tag: Optional[str] = None):
        """Dataset over the scorable labeled rows; returns (ds, n_dropped)."""
        texts, items, ok = self.featurize(rows, tag=tag)
        keep = [i for i, o in enumerate(ok) if o]
        for i in keep:
            if rows[i].label_ms is None:
                raise ValueError(f"row ({rows[i].qid},{rows[i].arm}) has no label_ms")
        labels = self.normalize([rows[i].label_ms for i in keep])
        ds = self._dataset([texts[i] for i in keep], [items[i] for i in keep], labels)
        self._last_kept_qids = [rows[i].qid for i in keep]      # dataset index -> qid (grouped sampler)
        return ds, len(rows) - len(keep)

    def _grouped_loader(self, ds, kept_qids: Sequence[str], batch_size: int):
        """DataLoader whose batches are whole six-arm groups (GroupedRankLoss pretraining)."""
        complete, incomplete = groups_by_qid(kept_qids, config.N_ARMS)   # N_ARMS None = variable arm sets
        if incomplete:
            log.warning("sice pretrain: %d queries without all %d labeled arms are left out of the "
                        "grouped batches (%d rows)", len(incomplete), config.N_ARMS, sum(map(len, incomplete)))
        if not complete:
            raise ValueError("grouped ranking loss: no query has all arms labeled")
        sampler = GroupedBatchSampler(complete, batch_size, seed=int(self.seed), group_size=config.N_ARMS)
        if config.N_ARMS is None:
            self.crit.size_source = sampler        # the loss reads each batch's group sizes from the sampler
            log.info("sice pretrain: variable arm sets -- %d query groups (%d-%d plans) packed up to %d rows per batch",
                     len(complete), min(map(len, complete)), max(map(len, complete)), batch_size)
        return DataLoader(ds, batch_sampler=sampler, collate_fn=self._collate)

    # ------------------------------------------------------------------ training
    def _train(self, loader, val_loader, epochs: int, start_epoch: int, prints: bool, scheduler):
        import trainer
        self.argsP.num_epoch = int(epochs)
        self.model.train()
        trainer.train(self.model, loader, val_loader, self.ds_info, self.argsP, crit=self.crit,
                      optimizer=self.opt, scheduler=scheduler, prints=prints, record=False,
                      start_epoch=int(start_epoch))
        self.model.eval()

    def pretrain(self, train_rows: Sequence[Row], val_rows: Sequence[Row], epochs: Optional[int] = None,
                 val_every: int = 0, early_stop_patience: int = 0, early_stop_after_epoch: int = 0) -> Dict:
        """trainer.train on the joint model with the paper's protocol (config.HP['sice']).
        record=False: no trainer.evaluate; validation q-error is computed here with
        score() -- after the last epoch, and every `val_every` epochs when > 0 (the
        per-epoch loop passes start_epoch so the persistent LambdaLR sees the same
        epoch sequence as one call). Early stopping (the repo rule: val q90, patience
        counted from `early_stop_after_epoch`, current weights kept) only when
        early_stop_patience > 0 -- the harness passes config.PRETRAIN_EARLY_STOP_* (0)."""
        epochs = int(config.HP["sice"]["num_epoch"] if epochs is None else epochs)
        bs = int(self.argsP.batch_size)
        es_patience = int(early_stop_patience or 0)
        es_after = int(early_stop_after_epoch or 0)
        if es_patience > 0 and val_rows:
            val_every = 1                       # the rule needs the val q-error every epoch
        with Timer(self.device) as t_feat:
            ds, n_drop = self._labeled(train_rows, tag=None)
        self._last_kept_qids_train = list(self._last_kept_qids)   # before _labeled(val_rows) overwrites it
        val_loader = None
        if val_rows:
            vds, _ = self._labeled(val_rows)
            val_loader = self._loader(vds, bs, shuffle=False)
        grouped = isinstance(self.crit, GroupedRankLoss)
        if grouped:
            loader = self._grouped_loader(ds, self._last_kept_qids_train, bs)
            self.crit.set_grouped(True)
            log.info("sice pretrain: grouped batches for %s (lambda=%s temp=%s): %d batches of %s groups x %s arms",
                     self.crit.mode, self.crit.lam, self.crit.temp, len(loader), loader.batch_sampler.groups_per_batch, config.N_ARMS)
        else:
            loader = self._loader(ds, bs, shuffle=True)
        history: List[Dict[str, Any]] = []
        self.early_stop = {"patience": es_patience, "after_epoch": es_after, "stopped": False, "best_epoch": None}
        best_p90, wait = float("inf"), 0
        epochs_run = 0
        with Timer(self.device) as t:
            if val_every and val_rows:
                for e in range(epochs):
                    self._train(loader, val_loader, e + 1, e, prints=True, scheduler=self.sched)
                    self.n_epochs_trained += 1
                    epochs_run = e + 1
                    if (e + 1) % val_every == 0 or e + 1 == epochs:
                        v = self._val_qerror(val_rows)
                        history.append({"epoch": e + 1, "val": v})
                        if es_patience > 0 and e >= es_after:
                            p90 = v.get("q90", float("inf"))
                            if p90 < best_p90:
                                best_p90, wait = p90, 0
                                self.early_stop["best_epoch"] = e + 1
                            else:
                                wait += 1
                            if wait >= es_patience:
                                self.early_stop["stopped"] = True
                                log.info("sice pretrain: early stop at epoch %d (best val q90 %.4f at %s)",
                                         e + 1, best_p90, self.early_stop["best_epoch"])
                                break
            else:
                self._train(loader, val_loader, epochs, 0, prints=True, scheduler=self.sched)
                self.n_epochs_trained += epochs
                epochs_run = epochs
        if grouped:
            self.crit.set_grouped(False)           # stream updates: one arm per query -> MSE only
            log.info("sice pretrain: %d of %d batches were scored without the rank term (expected 0)",
                     self.crit.n_mse_only, epochs_run * len(loader))
        self.epochs_run = epochs_run
        self.timings["pretrain_ms"] = t.ms
        self.timings["pretrain_featurize_ms"] = t_feat.ms
        stats = {"epochs": epochs, "epochs_run": epochs_run, "early_stop": dict(self.early_stop),
                 "n_train": len(ds), "n_train_dropped": n_drop, "n_val": len(val_rows or []),
                 "train_ms": t.ms, "history": history, "lr": self.current_lr(), "gpu": self.gpu_mem()}
        if val_rows and not history:
            stats["val"] = self._val_qerror(val_rows)
        elif history:
            stats["val"] = history[-1]["val"]
        # pretrain items are served from the disk cache (cache_qids) if needed again;
        # keep the in-memory memo bounded
        self.canon.forget()
        return stats

    def _val_qerror(self, rows: Sequence[Row]) -> Dict[str, float]:
        preds = self.score(rows)
        ms = self.unnormalize(preds)
        labs = [r.label_ms for r in rows]
        out = qerror_stats(ms, labs)
        # normalized-space MSE (the training criterion) for the same rows
        y = self.normalize(labs)
        p = np.asarray(preds, dtype=np.float64)
        m = np.isfinite(p)
        out["mse_norm"] = float(np.mean((p[m] - y[m]) ** 2)) if m.any() else float("nan")
        return out

    @property
    def lr_mode(self) -> str:
        return self.update_lr_mode

    def update(self, rows: Sequence[Row], epochs: int = config.UPDATE_EPOCHS) -> Dict:
        """Incremental fine-tune from the current weights with the persistent optimizer:
        trainer.train(record=False) over the labeled rows, argsP.num_epoch = epochs.
        update_lr_mode 'hold' passes a HeldScheduler (learning rates frozen at their
        end-of-pretraining values); 'continue' steps the persistent LambdaLR per epoch.
        The batch's memoized Canon items are dropped afterwards (bounded memory; the
        next batch pays its own featurization)."""
        bs = int(self.argsP.batch_size)
        if isinstance(self.crit, GroupedRankLoss):
            self.crit.set_grouped(False)           # one executed arm per query: no sibling groups
        with Timer(self.device) as t_feat:
            ds, n_drop = self._labeled(rows)
        with Timer(self.device) as t:
            if len(ds) > 0 and epochs > 0:
                sched = HeldScheduler(self.sched) if self.update_lr_mode == "hold" else self.sched
                self._train(self._loader(ds, bs, shuffle=True), None, epochs, 0, prints=False, scheduler=sched)
                self.n_epochs_trained += int(epochs)
        self.n_updates += 1
        self.canon.forget({r.qid for r in rows})
        self.timings["update_ms"] = t.ms
        self.timings["update_featurize_ms"] = t_feat.ms
        return {"n_rows": len(ds), "n_dropped": n_drop, "epochs": int(epochs), "update_ms": t.ms,
                "lr": self.current_lr(), "n_updates": self.n_updates, "update_lr_mode": self.update_lr_mode}

    # ------------------------------------------------------------------ scoring
    def _forward_batch(self, x) -> torch.Tensor:
        """One no-grad forward; separated so tests can inject OOM."""
        return self.model(x)

    def _try_forward_range(self, ds, lo: int, hi: int) -> Optional[np.ndarray]:
        """Collate + forward items [lo, hi) of ds. Returns None on CUDA OOM -- and only
        after the exception (whose traceback pins the forward's activations) has been
        released, so the caller's empty_cache() can actually free memory."""
        oom = False
        out = None
        x = None
        try:
            x, _ = self._collate([ds[i] for i in range(lo, hi)])
            out = self._forward_batch(x).detach().float().reshape(-1).cpu().numpy()
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            oom = True
        # `e` is gone here (end of the except block); drop our own references too
        del x
        if oom:
            torch.cuda.empty_cache()
            return None
        return out

    def _predict(self, ds, batch_size: int) -> np.ndarray:
        """Normalized predictions for every item of ds in order, in chunks of batch_size;
        a chunk that raises CUDA OOM is retried at half size (iteratively, outside the
        exception handler) down to 1; the reduced chunk is kept in self.score_batch for
        later calls."""
        self.model.eval()
        out = np.full(len(ds), np.nan, dtype=np.float64)
        chunk = max(1, int(batch_size))
        pos = 0
        with torch.no_grad():
            while pos < len(ds):
                hi = min(len(ds), pos + chunk)
                p = self._try_forward_range(ds, pos, hi)
                if p is None:
                    if hi - pos <= 1:
                        raise RuntimeError(f"sice.score: CUDA OOM on a single candidate (chunk {chunk})")
                    chunk = max(1, (hi - pos) // 2)
                    log.warning("sice.score: CUDA OOM on %d candidates; retrying in chunks of %d", hi - pos, chunk)
                    self.score_batch = min(self.score_batch, chunk)
                    continue                      # retry the same range with the smaller chunk
                out[pos:hi] = p
                pos = hi
        self.timings["score_chunk"] = chunk
        return out

    def score(self, rows: Sequence[Row], batch_size: Optional[int] = None) -> List[float]:
        """Normalized predicted cost per row (same order); NaN for a row whose query
        overflows the Canon maxima (self.last_unscorable lists them). Never reads label_ms.
        Featurization is timed into timings['featurize_ms'], the forwards into
        timings['score_ms']; timings['score_chunk'] is the effective chunk (the learned
        OOM reduction persists: the requested batch_size is capped by self.score_batch)."""
        bs = min(int(batch_size or self.score_batch), int(self.score_batch))
        texts, items, ok = self.featurize(rows)
        keep = [i for i, o in enumerate(ok) if o]
        preds = [float("nan")] * len(rows)
        self.timings["score_chunk"] = bs
        with Timer(self.device) as t:
            if keep:
                ds = self._dataset([texts[i] for i in keep], [items[i] for i in keep], [0.0] * len(keep))
                p = self._predict(ds, bs)
                for j, i in enumerate(keep):
                    preds[i] = float(p[j])
        self.timings["score_ms"] = t.ms
        self.timings["score_n"] = len(keep)
        return preds

    def predict_ms(self, rows: Sequence[Row], batch_size: Optional[int] = None) -> List[float]:
        """score() de-normalized to milliseconds (NaN stays NaN)."""
        return [float(v) for v in self.unnormalize(self.score(rows, batch_size))]

    # ------------------------------------------------------------------ persistence
    def manifest(self) -> Dict:
        m = super().manifest()
        m.update({
            "maxima": dict(self.maxima), "maxima_source": self.maxima_source, "canon": self.canon.manifest(),
            "db_name": self.db_name, "verify_db": self.verify_db,
            "cache_qids": None if self.cache_qids is None else len(self.cache_qids),
            "embed_size": self.embed_size,
            "price_output_dim": self.price_output_dim, "argv": list(self.argsP.train_argv),
            "hp": dict(config.HP["sice"]), "model_name": self.argsP.model_name, "score_batch": self.score_batch,
            # The LLM readout of the fused windows: a causal decoder's mean of real tokens, else position 0.
            "llm_mean_pool": bool(self.model.llm_mean_pool),
            "lr_mode": self.update_lr_mode, "n_epochs_trained": self.n_epochs_trained, "n_updates": self.n_updates,
            "loss_cfg": dict(self.loss_cfg),
            "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop),
            "lr": self.current_lr(), "timings": dict(self.timings), "files": [LLM_FILE, PRICE_FILE, MLP_FILE, OPT_FILE],
        })
        return m

    def save(self, tag: str = "latest") -> str:
        """work_dir/<tag>/{sice_llm,sice_price,sice_mlp}.pt as train.py:1322-1335 (+ the
        persistent optimizer/scheduler in sice_opt.pt) + manifest.json."""
        d = os.path.join(self.work_dir, tag)
        os.makedirs(d, exist_ok=True)
        torch.save(self.model.llm.model.state_dict(), os.path.join(d, LLM_FILE))
        torch.save(self.model.price.state_dict(), os.path.join(d, PRICE_FILE))
        torch.save(self.model.mlp.state_dict(), os.path.join(d, MLP_FILE))
        torch.save({"optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
                    "n_epochs_trained": self.n_epochs_trained, "n_updates": self.n_updates,
                    "epochs_run": self.epochs_run, "early_stop": dict(self.early_stop)},
                   os.path.join(d, OPT_FILE))
        self.write_manifest(d)
        return d

    def load(self, tag: str = "latest") -> None:
        """Load as train.py:1197-1208 (strict=False for the LLM: bitsandbytes quant
        metadata keys) plus the optimizer/scheduler state. The manifest's label scale,
        maxima and LLM readout (llm_mean_pool; absent: position 0) must equal this
        instance's."""
        d = os.path.join(self.work_dir, tag)
        with open(os.path.join(d, "manifest.json")) as f:
            m = json.load(f)
        if abs(m["mini"] - self.mini) > 1e-9 or abs(m["maxi"] - self.maxi) > 1e-9:
            raise ValueError(f"label scale mismatch: manifest ({m['mini']},{m['maxi']}) vs ({self.mini},{self.maxi})")
        if {k: int(v) for k, v in m["maxima"].items()} != self.maxima:
            raise ValueError(f"Canon maxima mismatch: manifest {m['maxima']} vs {self.maxima}")
        # A causal decoder (LLMPriceJointModel.llm_mean_pool) reads each fused window as the mean of
        # its real tokens. --resume, the pretrained tag and --init-from all load the fixed file names,
        # so weights of one readout (a manifest saved before decoders read the mean has no
        # llm_mean_pool: position 0) must never load into a model of the other.
        saved_mean_pool, mean_pool = bool(m.get("llm_mean_pool", False)), bool(self.model.llm_mean_pool)
        if saved_mean_pool != mean_pool:
            readouts = {False: "read at position 0", True: "read as the mean of its real tokens"}
            raise ValueError(f"LLM readout mismatch: manifest llm_mean_pool={saved_mean_pool} (each fused window "
                             f"{readouts[saved_mean_pool]}) vs llm_mean_pool={mean_pool} ({readouts[mean_pool]})")
        stored_loss = m.get("loss_cfg", {"loss": "mse"})
        if stored_loss != self.loss_cfg:
            # allowed on purpose (e.g. MSE-pretrained weights + expectile stream updates), but say so
            log.warning("sice.load: checkpoint %s was trained with %s, this run updates with %s",
                        tag, stored_loss, self.loss_cfg)
        dev = self.argsP.device
        r = self.model.llm.model.load_state_dict(torch.load(os.path.join(d, LLM_FILE), map_location=dev), strict=False)
        log.info("sice.load: LLM missing=%d unexpected=%d", len(r.missing_keys), len(r.unexpected_keys))
        r = self.model.price.load_state_dict(torch.load(os.path.join(d, PRICE_FILE), map_location=dev), strict=False)
        assert not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:5], r.unexpected_keys[:5])
        r = self.model.mlp.load_state_dict(torch.load(os.path.join(d, MLP_FILE), map_location=dev), strict=False)
        assert not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:5], r.unexpected_keys[:5])
        self.model.to(dev)
        opt_path = os.path.join(d, OPT_FILE)
        if os.path.exists(opt_path):
            st = torch.load(opt_path, map_location=dev)
            self.opt.load_state_dict(st["optimizer"])
            self.sched.load_state_dict(st["scheduler"])
            self.n_epochs_trained = int(st.get("n_epochs_trained", 0))
            self.n_updates = int(st.get("n_updates", 0))
            self.epochs_run = int(st.get("epochs_run", m.get("epochs_run", 0) or 0))
            self.early_stop = dict(st.get("early_stop", m.get("early_stop", {}) or {}))
        self.model.eval()

    # ------------------------------------------------------------------ introspection
    def current_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.opt.param_groups]

    def n_trainable(self) -> Dict[str, int]:
        return {"llm": sum(p.numel() for p in self.model.llm.parameters() if p.requires_grad),
                "price_core": sum(p.numel() for p in self.model.price.price_core_parameters() if p.requires_grad),
                "cross_attn": sum(p.numel() for p in self.model.price.cross_attn_parameters() if p.requires_grad),
                "mlp": sum(p.numel() for p in self.model.mlp.parameters() if p.requires_grad)}

    def gpu_mem(self) -> Dict[str, float]:
        dev = torch.device(self.device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return {}
        mb = 1024.0 ** 2
        return {"allocated_mb": torch.cuda.memory_allocated(dev) / mb,
                "max_allocated_mb": torch.cuda.max_memory_allocated(dev) / mb,
                "reserved_mb": torch.cuda.memory_reserved(dev) / mb}
