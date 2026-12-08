"""Replay table over a 6-arm collection; by default JOB-D (data/hint_arms/jobd_arms*.jsonl).

Any other 6-arm bank (imdb_arms_*.jsonl, stats_arms_*.jsonl, ...) is loaded by passing its
files explicitly (load_arms([...])) or an explicit glob (shard_paths(pattern), harness
--arms-glob), which is honoured verbatim; the no-argument default still selects exactly the
JOB-D shards. Merging two banks that share a qid namespace raises BankCollisionError.

One record per (qid, arm) as written by experiment_scripts/collect_hint_arms.py:
  qid, file, sql, arm, gucs, fingerprint, plan (EXPLAIN-only root), planning_ms,
  explain_error, measured, shared_from, exec_ms, planning_ms_run, total_ms,
  timed_out, error, wall_ms, analyzed_plan (only when measured).

Label policy (config.LABEL_FIELD, default exec_ms): the label of an arm is the
label of the arm that actually executed the identical plan (``shared_from``);
a timed-out or errored execution is charged config.TIMEOUT_MS.

Rows are built from the EXPLAIN-only ``plan`` field only (never analyzed_plan).
"""
from __future__ import annotations

import glob
import json
import logging
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import config
from .models.base import Row

log = logging.getLogger("steering.replay")

_EXCLUDED_PREFIXES = ("pilot", "calib")
JOBD_SHARD_PREFIX = "jobd_arms"   # the default (JOB-D) production-shard naming rule


def is_shard_path(path: str, prefix: Optional[str] = JOBD_SHARD_PREFIX) -> bool:
    """True for a production shard; False for pilot_*/calib_* files and non-.jsonl names.

    prefix defaults to "jobd_arms" (the JOB-D rule this harness shipped with, unchanged).
    Pass another prefix (e.g. "imdb_arms") for another workload's bank, or prefix=None/""
    to accept any .jsonl name that is not a pilot_*/calib_* file.
    """
    base = os.path.basename(path)
    if not base.endswith(".jsonl"):
        return False
    if base.startswith(_EXCLUDED_PREFIXES):
        return False
    return base.startswith(prefix) if prefix else True


def shard_paths(pattern: str = None, verbatim: Optional[bool] = None,
                prefix: Optional[str] = JOBD_SHARD_PREFIX) -> List[str]:
    """Sorted list of arm-bank files.

    pattern=None (the default, i.e. every existing run): config.ARMS_GLOB filtered by
    is_shard_path -> exactly today's JOB-D shards (jobd_arms*.jsonl, pilot_*/calib_* out).

    pattern given: the glob is honoured VERBATIM -- every file it matches, whatever its name
    (imdb_arms_job.jsonl, stats_arms_statsceb.jsonl, ...). This mirrors what harness.py has
    always done with an explicit --arms-glob. Pass verbatim=False to filter an explicit
    pattern with is_shard_path(prefix) instead.
    """
    if verbatim is None:
        verbatim = pattern is not None
    pattern = pattern or config.ARMS_GLOB
    hits = sorted(glob.glob(pattern))
    return hits if verbatim else [p for p in hits if is_shard_path(p, prefix)]


def iter_records(path: str) -> Iterable[dict]:
    """Yield parsed JSON records; a truncated/partial trailing line (collector still
    appending) or an unparsable line is skipped and logged, never raised."""
    with open(path, "r") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s:%d unparsable line skipped (%d bytes)", path, lineno, len(line))
                continue
            if not isinstance(rec, dict) or "qid" not in rec or "arm" not in rec:
                log.warning("%s:%d record without qid/arm skipped", path, lineno)
                continue
            yield rec


def _is_measured_rec(rec: dict) -> bool:
    """True when the record carries execution data (measured or shared_from an executed arm)."""
    return ("exec_ms" in rec) or ("shared_from" in rec) or ("timed_out" in rec)


class BankCollisionError(ValueError):
    """Two records share a (qid, arm) but carry DIFFERENT SQL text.

    The silent failure mode this guards against: two independent collections numbered from
    the same qid base (a training bank and a test bank both starting at 0) are merged by
    load_arms into one table, so half the queries quietly become the other workload's.
    """


def _sql_text(rec: dict) -> Optional[str]:
    sql = rec.get("sql")
    return sql if isinstance(sql, str) else None


def _check_sql_agreement(qid: str, arm: str, kept: dict, other: dict,
                         kept_path: Optional[str], other_path: str, strict: bool) -> bool:
    """Loud consistency check on a duplicate (qid, arm). Returns True when the texts agree
    (or cannot be compared); raises BankCollisionError when they differ (strict=True)."""
    a, b = _sql_text(kept), _sql_text(other)
    if a is None or b is None or a == b:
        return True
    msg = (f"arm banks disagree on the SQL of qid={qid!r} arm={arm!r}: "
           f"{kept_path or '<unknown file>'} has {a[:160]!r} but {other_path} has {b[:160]!r}. "
           "Two collections are sharing one qid namespace (e.g. a train bank and a test bank "
           "both numbered from 0) -- renumber one bank's qids or load the banks separately.")
    if strict:
        raise BankCollisionError(msg)
    log.error("load_arms: %s", msg)
    return False


def load_arms(paths: Union[None, str, Sequence[str]] = None,
              sources_out: Optional[Dict[str, Dict[str, int]]] = None,
              strict_sql: bool = True) -> Dict[str, Dict[str, dict]]:
    """Merge shard files into {qid: {arm: record}} (dict insertion = first-seen order).

    paths=None  -> every file matching config.ARMS_GLOB, pilot_*/calib_* files ignored.
    paths=str / list -> exactly those files (no filtering; used by the tests on the pilot).
    A (qid, arm) seen twice keeps the first occurrence, except that a measured record
    (exec data present) replaces an EXPLAIN-only one (later duplicates are logged).

    Consistency guard (strict_sql=True, the default): a duplicate (qid, arm) whose two
    records carry different SQL text raises BankCollisionError naming both files and the
    qid. This cannot trigger on a single coherent collection -- it is the two-banks-in-one-
    qid-namespace mistake. strict_sql=False downgrades it to a log.error.

    Provenance: one INFO line per file (records read, qids mentioned, qids first seen here,
    records kept in the merged table). Pass a dict as `sources_out` to get the same numbers
    back programmatically ({path: {"records", "qids", "new_qids", "kept"}}); ReplayTable
    surfaces them as summary()["sources"].
    """
    if paths is None:
        files = shard_paths()
    elif isinstance(paths, str):
        files = [paths]
    else:
        files = list(paths)
    arms: Dict[str, Dict[str, dict]] = {}
    n_dup = 0
    n_rec = 0
    n_conflict = 0
    src_of: Dict[Tuple[str, str], str] = {}     # (qid, arm) -> file of the record kept
    sources: Dict[str, Dict[str, int]] = {}
    for path in files:
        stats = sources.setdefault(path, {"records": 0, "qids": 0, "new_qids": 0, "kept": 0})
        qids_here = set()
        for rec in iter_records(path):
            n_rec += 1
            stats["records"] += 1
            qid, arm = rec["qid"], rec["arm"]
            qids_here.add(qid)
            if qid not in arms:
                stats["new_qids"] += 1
            per_q = arms.setdefault(qid, {})
            if arm in per_q:
                n_dup += 1
                kept_path = src_of.get((qid, arm))
                if not _check_sql_agreement(qid, arm, per_q[arm], rec, kept_path, path, strict_sql):
                    n_conflict += 1
                # A measured record (has exec data) supersedes an EXPLAIN-only one
                # (e.g. the label-free jobd_arms_explain_all.jsonl used for vocabularies);
                # between two records of the same kind the first occurrence wins.
                if _is_measured_rec(rec) and not _is_measured_rec(per_q[arm]):
                    per_q[arm] = rec
                    if kept_path is not None:
                        sources[kept_path]["kept"] -= 1
                    src_of[(qid, arm)] = path
                    stats["kept"] += 1
                continue
            per_q[arm] = rec
            src_of[(qid, arm)] = path
            stats["kept"] += 1
        stats["qids"] = len(qids_here)
    if n_dup:
        log.warning("load_arms: %d duplicate (qid, arm) records ignored", n_dup)
    if n_conflict:
        log.error("load_arms: %d duplicate (qid, arm) records with conflicting SQL "
                  "(strict_sql=False)", n_conflict)
    for path, stats in sources.items():
        log.info("load_arms: source %s -> %d records, %d qids (%d first seen here), %d records kept",
                 os.path.basename(path), stats["records"], stats["qids"], stats["new_qids"],
                 stats["kept"])
    log.info("load_arms: %d records, %d qids from %d files", n_rec, len(arms), len(files))
    if sources_out is not None:
        sources_out.clear()
        sources_out.update(sources)
    return arms


def _qid_key(qid: str) -> int:
    try:
        return int(qid)
    except ValueError:
        return 10 ** 9  # non-numeric ids sort last (never expected for JOB-D)


class ReplayTable:
    """Immutable view over a loaded arm collection with the label/timeout policy applied."""

    def __init__(self, arms: Dict[str, Dict[str, dict]],
                 arm_names: Sequence[str] = None,
                 timeout_ms: float = None,
                 label_field: str = None,
                 sources: Optional[Dict[str, Dict[str, int]]] = None):
        self.arms = arms
        self.arm_names = list(arm_names or config.ARM_NAMES)
        self.timeout_ms = float(config.TIMEOUT_MS if timeout_ms is None else timeout_ms)
        self.label_field = label_field or config.LABEL_FIELD
        # Per-source-file provenance from load_arms(sources_out=...); None when the caller
        # did not capture it (then summary() keeps exactly its historical keys).
        self.sources = sources
        self._complete: Optional[List[str]] = None
        self._labels: Dict[Tuple[str, str], float] = {}

    @classmethod
    def from_files(cls, paths=None, **kw) -> "ReplayTable":
        """Load `paths` and keep the per-file provenance (summary()["sources"])."""
        sources: Dict[str, Dict[str, int]] = {}
        load_kw = {k: kw.pop(k) for k in ("strict_sql",) if k in kw}
        arms = load_arms(paths, sources_out=sources, **load_kw)
        kw.setdefault("sources", sources)
        return cls(arms, **kw)

    # ---- basic access ----------------------------------------------------
    def arms_of(self, qid: str) -> List[str]:
        """The query's candidate arms in arm_names order: all of arm_names (fixed arm set), or with
        config.VARIABLE_ARMS (--arm-set bao49) only the arms recorded for this query -- one per
        distinct plan, so every method scores each distinct plan exactly once."""
        if not config.VARIABLE_ARMS:
            return self.arm_names
        per_q = self.arms.get(qid, {})
        return [a for a in self.arm_names if a in per_q]

    def record(self, qid: str, arm: str) -> dict:
        return self.arms[qid][arm]

    def has(self, qid: str) -> bool:
        return qid in self.arms

    def sql(self, qid: str) -> str:
        per_q = self.arms[qid]
        return next(iter(per_q.values()))["sql"]

    def plan(self, qid: str, arm: str) -> dict:
        """EXPLAIN-only root node (the shared dict object; callers that mutate must copy)."""
        return self.arms[qid][arm]["plan"]

    def fingerprint(self, qid: str, arm: str) -> Optional[str]:
        return self.arms[qid][arm].get("fingerprint")

    # ---- label policy ----------------------------------------------------
    def _executing_record(self, qid: str, arm: str) -> dict:
        """The record that executed this arm's plan (resolved through shared_from)."""
        rec = self.arms[qid][arm]
        src = rec.get("shared_from")
        if src is None:
            return rec
        return self.arms[qid].get(src, rec)

    def timed_out(self, qid: str, arm: str) -> bool:
        ex = self._executing_record(qid, arm)
        return bool(ex.get("timed_out"))

    def errored(self, qid: str, arm: str) -> bool:
        ex = self._executing_record(qid, arm)
        return ex.get("error") is not None

    def is_measured(self, qid: str, arm: str) -> bool:
        return bool(self.arms[qid][arm].get("measured"))

    def _resolve_label(self, qid: str, arm: str) -> Optional[float]:
        """Label in ms, or None when the record cannot yield one (incomplete data)."""
        rec = self.arms[qid][arm]
        if rec.get("plan") is None:
            return None
        ex = self._executing_record(qid, arm)
        if ex.get("timed_out") or ex.get("error") is not None:
            return self.timeout_ms
        val = ex.get(self.label_field)
        if val is None:
            # shared_from arm missing from the file: fall back to the record's own copy
            val = rec.get(self.label_field)
        if val is None:
            return None
        return float(val)

    def label(self, qid: str, arm: str) -> float:
        key = (qid, arm)
        if key not in self._labels:
            val = self._resolve_label(qid, arm)
            if val is None:
                raise KeyError(f"no {self.label_field} label for qid={qid} arm={arm}")
            self._labels[key] = val
        return self._labels[key]

    def labels(self, qid: str) -> Dict[str, float]:
        return {arm: self.label(qid, arm) for arm in self.arms_of(qid)}

    def default_ms(self, qid: str) -> float:
        return self.label(qid, "default")

    def best_arm(self, qid: str) -> str:
        """Arm with the minimum label (ties -> first in config.ARM_NAMES order)."""
        labs = self.labels(qid)
        return min(self.arms_of(qid), key=lambda a: (labs[a], self.arm_names.index(a)))

    def best_ms(self, qid: str) -> float:
        return self.label(qid, self.best_arm(qid))

    def planning_ms(self, qid: str) -> float:
        """Sum over the 6 arms of the collector's EXPLAIN planning time (the cost of
        producing the candidate plans for this query)."""
        total = 0.0
        for arm in self.arms_of(qid):
            v = self.arms[qid][arm].get("planning_ms")
            total += float(v) if v is not None else 0.0
        return total

    # ---- completeness / ordering -------------------------------------------
    def is_complete(self, qid: str) -> bool:
        per_q = self.arms.get(qid)
        if per_q is None:
            return False
        if config.VARIABLE_ARMS and "default" not in per_q:
            return False
        for arm in self.arms_of(qid):
            if arm not in per_q or per_q[arm].get("plan") is None:
                return False
            if self._resolve_label(qid, arm) is None:
                return False
        return True

    def complete_qids(self) -> List[str]:
        """Every qid with all arms present, a plan and a resolvable label; numeric order
        (the shards partition the id range, so this equals file order)."""
        if self._complete is None:
            self._complete = sorted((q for q in self.arms if self.is_complete(q)), key=_qid_key)
        return list(self._complete)

    def is_plan_complete(self, qid: str) -> bool:
        """All arms present with an EXPLAIN-only plan (no label required)."""
        per_q = self.arms.get(qid)
        if per_q is None:
            return False
        if config.VARIABLE_ARMS and "default" not in per_q:
            return False
        return all(arm in per_q and per_q[arm].get("plan") is not None for arm in self.arms_of(qid))

    def plan_complete_qids(self) -> List[str]:
        """Every qid whose six EXPLAIN-only plans exist, label or not (a superset of
        complete_qids): the label-free vocabulary universe."""
        return sorted((q for q in self.arms if self.is_plan_complete(q)), key=_qid_key)

    def incomplete_qids(self) -> List[str]:
        return sorted((q for q in self.arms if not self.is_complete(q)), key=_qid_key)

    def pretrain_qids(self, n: int = None) -> List[str]:
        n = config.N_PRETRAIN_QUERIES if n is None else n
        return self.complete_qids()[:n]

    def stream_qids(self, n_pretrain: int = None) -> List[str]:
        n_pretrain = config.N_PRETRAIN_QUERIES if n_pretrain is None else n_pretrain
        return self.complete_qids()[n_pretrain:]

    def stream_batches(self, size: int = None, n_pretrain: int = None,
                       drop_last: bool = True, max_batches: int = None) -> List[List[str]]:
        """Consecutive batches of `size` qids over the complete qids after the pretrain
        prefix. drop_last=True (default) never emits a partial trailing batch, so a
        still-growing collection is not consumed early."""
        size = config.BATCH_QUERIES if size is None else size
        qids = self.stream_qids(n_pretrain)
        batches = [qids[i:i + size] for i in range(0, len(qids), size)]
        if drop_last and batches and len(batches[-1]) < size:
            batches = batches[:-1]
        if max_batches is not None:
            batches = batches[:max_batches]
        return batches

    # ---- rows ------------------------------------------------------------
    def rows(self, qid: str, with_labels: bool = True) -> List[Row]:
        """One Row per arm (config.ARM_NAMES order) from the EXPLAIN-only plan."""
        sql = self.sql(qid)
        out = []
        for arm in self.arms_of(qid):
            rec = self.arms[qid][arm]
            out.append(Row(qid=qid, arm=arm, sql=sql, plan=rec["plan"],
                           label_ms=self.label(qid, arm) if with_labels else None))
        return out

    def rows_for(self, qids: Iterable[str], with_labels: bool = True) -> List[Row]:
        out: List[Row] = []
        for q in qids:
            out.extend(self.rows(q, with_labels=with_labels))
        return out

    def sql_by_qid(self, qids: Iterable[str] = None) -> Dict[str, str]:
        qids = self.complete_qids() if qids is None else qids
        return {q: self.sql(q) for q in qids}

    def source_summary(self) -> Dict[str, Dict[str, int]]:
        """{basename: {records, qids, new_qids, kept}} when provenance was captured
        (ReplayTable.from_files, or load_arms(sources_out=...) passed to sources=); {} else."""
        return {os.path.basename(p): dict(s) for p, s in (self.sources or {}).items()}

    def summary(self) -> Dict[str, float]:
        comp = self.complete_qids()
        n_to = sum(1 for q in comp for a in self.arms_of(q) if self.timed_out(q, a))
        n_err = sum(1 for q in comp for a in self.arms_of(q) if self.errored(q, a))
        out = {"n_qids": len(self.arms), "n_complete": len(comp),
               "n_timed_out_arms": n_to, "n_errored_arms": n_err,
               "first_complete": comp[0] if comp else None,
               "last_complete": comp[-1] if comp else None}
        if self.sources is not None:      # opt-in: absent unless provenance was captured
            out["sources"] = self.source_summary()
        return out
