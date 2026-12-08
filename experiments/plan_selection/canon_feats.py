"""Canon (PRICE_N) SQL featurization with FIXED global padding for the steering harness.

Why this exists (spec: CANON PADDING DIMS / FEATURE CACHES):
  * sice_lib.generate_price_features caches whole lists, by (db, flags, workload tag,
    len(sql_list), query digest) -> we call it with a UNIQUE tag per call and delete the
    pkl it writes, keeping our own per-qid cache under data/steering/canon_feats/.
  * sice_lib.pad_and_cache_features pads to the maxima of the list it is given, while
    RegressionModel slices its input by construction-time counts -> pad_to_fixed pads
    every query to global maxima fixed once before pretraining (global_maxima).

Item layout is byte-identical to what utilsLLM.LLMPriceDataset receives under the paper
flags (--canon --canon_or): per query
    (price_feat (max_clauses, flat_size) float32,
     pad_mask   (max_clauses, mask_len)  int64,
     njc, nfo, ntb, nfc  (first-clause counts, python ints),
     num_clauses (int))
with flat_size = njc*bin + nfo*fanout_dim + ntb*table_dim + nfc*filter_dim + npi*pw_dim
and mask_len = 1 + njc + nfo + ntb + nfc + npi over the FIXED maxima
(sice_lib.pad_and_cache_features multi-clause path + utilsLLM._pack_multi_clause).
Without --canon_or the item is the flat single-clause layout and num_clauses is None.
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import pickle
import sys
import tempfile
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from . import config

log = logging.getLogger("steering.canon_feats")

PADDING_VALUE = -1e3
TABLE_DIM = 4
PAIRWISE_INTRA_DIM = 0   # same-row comparisons are filter tokens (canon/features_tool.py)
MAXIMA_KEYS = ("n_join_col", "n_fanout", "n_table", "n_filter_col", "n_pairwise_intra", "n_clauses")
DEFAULT_CACHE_DIR = os.path.join(config.STEER_ROOT, "canon_feats")   # the DEFAULT database's


def default_cache_dir(db_name: str = None) -> str:
    """Raw Canon feature cache of `db_name`: DEFAULT_CACHE_DIR for the default database
    (unchanged), <DEFAULT_CACHE_DIR>_<db> for any other."""
    return config.canon_cache_dir(db_name)


class CanonOverflow(ValueError):
    """A query needs more slots than the frozen maxima (cannot be scored by the model)."""


class CanonForeignDatabase(ValueError):
    """A query references tables the LOADED statistics database does not have.

    sice_lib.generate_price_features catches every featurization error and appends a
    ZERO-FILLED placeholder with counts (n_join_col, n_fanout, n_table, n_filter_col,
    n_pairwise_intra) = (1, 2, 1, 1, 0), printing only a warning. Against another
    database's statistics EVERY query fails that way (the table lookup KeyErrors on the
    alias), so a whole run silently scores all-zero features. This is that case turned
    into a hard error."""

    def __init__(self, qid: str, db: str, missing: Sequence[str], tables: Sequence[str] = (),
                 sql: str = None):
        self.qid, self.db = qid, db
        self.missing = list(missing)
        self.tables = list(tables)
        self.sql = sql
        super().__init__(
            f"query {qid}: Canon featurization fell back to the zero placeholder because "
            f"{len(self.missing)} table(s) {self.missing} are absent from the statistics of "
            f"db={db!r} ({statistics_dir(db)}); the query references {self.tables}. "
            f"This is a CROSS-DATABASE featurization: pass --db-name <db> (steering.config.db_name) "
            f"for the database the queries belong to instead of scoring zero-filled features."
            + (f" SQL: {sql[:200]}" if sql else ""))


class CanonDbMismatch(RuntimeError):
    """Refused to overwrite a persisted Canon artefact stamped with a different database."""


# --------------------------------------------------------------------------- statistics vocabulary
_STATS_TABLES: Dict[str, frozenset] = {}


def statistics_dir(db_name: str = None) -> str:
    """The directory Sql2Feature/Sql2FeatureN load their statistics from -- resolved exactly
    as canon/price/setup/features_tool.py does (<canon>/statistics/<database>)."""
    db = db_name or config.db_name()
    config.setup_sys_path()
    from canon.price.setup import features_tool as _ft
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(_ft.__file__)),
                                        "..", "..", "statistics", db))


def statistics_tables(db_name: str = None) -> frozenset:
    """Every table name the statistics of `db_name` know, lowercased: the raw names
    (abbrev keys, e.g. 'movie_info'), the PRICE aliases (abbrev values / size keys,
    e.g. 'imdb_mi') and the self-join spellings ('imdb_mi2'...) are accepted."""
    db = db_name or config.db_name()
    hit = _STATS_TABLES.get(db)
    if hit is not None:
        return hit
    d = statistics_dir(db)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no Canon statistics for db={db!r} at {d}")
    names = set()
    with open(os.path.join(d, "abbrev_col_type.pkl"), "rb") as f:
        abbrev = (pickle.load(f) or {}).get("abbrev", {})
    for raw, alias in abbrev.items():
        names.add(str(raw).lower())
        names.add(str(alias).lower())
    with open(os.path.join(d, "size.pkl"), "rb") as f:
        names.update(str(k).lower() for k in (pickle.load(f) or {}))
    out = frozenset(names)
    _STATS_TABLES[db] = out
    return out


def _sqlglot():
    """sqlglot, imported eagerly enough that a MISSING dependency is an error, never a
    silent 'unknown'.

    sql_tables() returns None for SQL it cannot parse and missing_tables()/check_fallbacks()
    read None as 'not foreign' -- so swallowing the ImportError here would turn the whole
    cross-database guard back into the warning it replaced (a stats run against imdb
    statistics would score zero-filled features and only log). The import is therefore
    deliberately OUTSIDE every try/except in this module."""
    import sqlglot                     # ImportError propagates on purpose (see above)
    import sqlglot.errors              # noqa: F401  (sqlglot.errors for the caller)
    return sqlglot


def sql_tables(sql: str) -> Optional[frozenset]:
    """Base table names a query references (lowercased, CTE names excluded), or None when
    the SQL cannot be PARSED -- None means 'unknown', never 'foreign'.

    Only sqlglot parse/tokenize failures (sqlglot.errors.SqlglotError, and the RecursionError
    a pathologically nested statement can provoke) produce None; a missing sqlglot, or any
    other exception, propagates: the cross-database guard must fail loudly rather than
    degrade to 'unknown' (which every caller treats as 'not foreign')."""
    sqlglot = _sqlglot()
    try:
        ast = sqlglot.parse_one(sql)
    except (sqlglot.errors.SqlglotError, RecursionError):
        return None                     # unparseable SQL: never treated as cross-database
    if ast is None:                     # nothing parsed (empty / comment-only statement)
        return None
    ctes = {c.alias_or_name.lower() for c in ast.find_all(sqlglot.exp.CTE)}
    out = set()
    for t in ast.find_all(sqlglot.exp.Table):
        n = (t.name or "").lower()
        if n and n not in ctes:
            out.add(n)
    return frozenset(out)


def missing_tables(sql: str, db_name: str = None) -> Optional[List[str]]:
    """Tables of `sql` that the statistics of `db_name` do NOT have (None when unparseable).
    A self-join spelling like 'imdb_t2' counts as present when 'imdb_t' is."""
    ts = sql_tables(sql)
    if ts is None:
        return None
    known = statistics_tables(db_name)
    miss = []
    for t in sorted(ts):
        if t in known:
            continue
        base = t.rstrip("0123456789")           # self-join alias: imdb_t2 -> imdb_t
        if base and base != t and base in known:
            continue
        miss.append(t)
    return miss


def assert_workload_db(sql_by_qid: Dict[str, str], db_name: str = None, max_report: int = 5,
                       label: str = "workload") -> Dict[str, List[str]]:
    """Up-front check that a whole workload belongs to `db_name`: raises CanonForeignDatabase on
    the first query referencing tables the statistics do not have. Returns {} when all queries
    are covered (unparseable SQL is skipped -- it cannot be judged).

    This is the LOUD version of the check: it needs one sqlglot parse per query, so it is meant
    to run ONCE, outside any timed featurization bracket (the per-query check in check_fallbacks
    costs nothing and stays on)."""
    db = db_name or config.db_name()
    bad: Dict[str, List[str]] = {}
    first = None
    for qid, sql in sql_by_qid.items():
        miss = missing_tables(sql, db)
        if miss:
            bad[qid] = miss
            if first is None:
                first = (qid, miss, sorted(sql_tables(sql) or ()), sql)
    if first is not None:
        qid, miss, tables, sql = first
        log.error("%s: %d of %d queries reference tables absent from db=%r (e.g. %s)",
                  label, len(bad), len(sql_by_qid), db,
                  {q: bad[q] for q in list(bad)[:max_report]})
        raise CanonForeignDatabase(qid, db, miss, tables, sql)
    return bad


def is_zero_fill(raw: dict, dims: Dict[str, int]) -> bool:
    """True when a raw feature record is generate_price_features' zero placeholder: ONE clause
    with counts (1, 2, 1, 1, 0) whose four tensors have the placeholder shapes AND are all zero.
    Genuine single-table queries produce the same counts under Canon but never all-zero tensors
    (their table token carries the table size), which is what keeps this test specific."""
    if raw.get("n_clauses") != 1 or len(raw.get("clauses", ())) != 1:
        return False
    feats, n_jc, n_fo, n_tb, n_fc, n_pi = raw["clauses"][0]
    if (n_jc, n_fo, n_tb, n_fc, n_pi) != (1, 2, 1, 1, 0):
        return False
    join_hist, fanout, table, filt, pairwise = _as5(feats)
    shapes = (join_hist.numel() == dims["bin_size"] and fanout.numel() == 2 * dims["fanout_dim"]
              and table.numel() == TABLE_DIM and filt.numel() == dims["filter_dim"]
              and pairwise.numel() == 0)
    if not shapes:
        return False
    return all(float(t.abs().sum()) == 0.0 for t in (join_hist, fanout, table, filt))


def check_fallbacks(raws: Sequence[dict], sql_list: Sequence[str], argsP, db_name: str = None,
                    qids: Sequence[str] = None, strict: bool = True) -> List[int]:
    """Classify every zero-filled fallback in `raws` and mark it (raw['canon_fallback']).

    CROSS-DATABASE fallback (the query references tables the loaded statistics do not have)
    -> CanonForeignDatabase when `strict`; SAME-DATABASE fallback (all tables are present, the
    failure is a parse/tree/encoding problem) -> the warning it has always been, so genuinely
    single-table queries and the other legitimate same-database fallbacks keep working.
    Costs one sqlglot parse per FALLEN-BACK query only, so the imdb path pays nothing."""
    db = db_name or config.db_name()
    dims = price_dims(argsP)
    hit: List[int] = []
    for i, raw in enumerate(raws):
        if not is_zero_fill(raw, dims):
            continue
        hit.append(i)
        raw["canon_fallback"] = True
        qid = qids[i] if qids is not None and i < len(qids) else f"#{i}"
        sql = sql_list[i] if i < len(sql_list) else ""
        miss = missing_tables(sql, db)
        if miss:
            raw["canon_fallback_missing_tables"] = list(miss)
            if strict:
                raise CanonForeignDatabase(qid, db, miss, sorted(sql_tables(sql) or ()), sql)
            log.error("qid %s: CROSS-DATABASE Canon fallback against db=%r; tables %s are not in "
                      "these statistics (features are ZERO)", qid, db, miss)
        else:
            log.warning("qid %s: Canon featurization fell back to the zero placeholder against "
                        "db=%r although every table it references (%s) is in these statistics "
                        "-- same-database failure (parse/tree/encoding), features are ZERO",
                        qid, db, sorted(sql_tables(sql) or ()))
    return hit


# --------------------------------------------------------------------------- args
def build_argsP(argv: Sequence[str] = None):
    """utilsTrain.parse_args on config.SICE_TRAIN_ARGV (sys.argv swap like
    sice_pg_steering predictor._build_args). Model-shape flags come from the argv;
    price_max_n_* are set later by apply_maxima_to_args."""
    config.setup_sys_path()
    import utilsTrain
    argv = list(config.SICE_TRAIN_ARGV if argv is None else argv)
    old = sys.argv
    try:
        sys.argv = ["train.py"] + argv
        argsP = utilsTrain.parse_args()
    finally:
        sys.argv = old
    argsP.train_argv = argv
    argsP.max_queries = -1
    argsP.embeddings_exist = False
    argsP.card = False
    return argsP


def price_flags(argsP) -> Dict[str, Any]:
    """Keyword arguments for sice_lib.generate_price_features derived from argsP
    (mirrors utilsLLM.py:4544-4560)."""
    return dict(
        bin_size=getattr(argsP, "price_bin_size", 40),
        price_n_parsing=getattr(argsP, "price_n_parsing", False),
        price_n_filter=getattr(argsP, "price_n_filter", False),
        price_n_fanout=getattr(argsP, "price_n_fanout", False),
        price_n_pairwise=getattr(argsP, "price_n_pairwise", False),
        price_n_or=getattr(argsP, "price_n_or", False),
        price_n_or_max_clauses=getattr(argsP, "price_n_or_max_clauses", 16),
        price_b=getattr(argsP, "price_b", False),
    )


def price_dims(argsP) -> Dict[str, int]:
    """Token widths used by BOTH the padding (pad_and_cache_features kwargs built at
    utilsLLM.py:4608-4620) and the model (sice_lib._price_dims)."""
    flags = price_flags(argsP)
    bin_size = flags["bin_size"]
    use_pn = any(flags[k] for k in ("price_n_parsing", "price_n_filter", "price_n_fanout", "price_n_pairwise"))
    return dict(
        bin_size=bin_size,
        table_dim=TABLE_DIM,
        filter_dim=75 if use_pn else bin_size + 3,
        fanout_dim=42 if use_pn else bin_size,
        pairwise_intra_dim=PAIRWISE_INTRA_DIM,   # pad_and_cache_features default (only used when npi > 0)
    )


# --------------------------------------------------------------------------- raw features
def _as5(feats) -> Tuple[torch.Tensor, ...]:
    """Normalize a 4-tuple (non-N) or 5-tuple (PRICE_N) feature tuple to 5 tensors."""
    if len(feats) == 5:
        return tuple(feats)
    join_hist, fanout, table, filt = feats
    return (join_hist, fanout, table, filt, torch.zeros(0))


def _repo_cache_paths(tag: str, n: int) -> List[str]:
    config.setup_sys_path()
    import sice_lib
    return glob.glob(os.path.join(sice_lib.canon_cache_dir(), f"*_{tag}_n{n}_q*.pkl"))


def featurize_sql(sql_list: Sequence[str], argsP, tag: str = None,
                  keep_repo_cache: bool = False, db_name: str = None,
                  qids: Sequence[str] = None, strict_db: bool = True) -> List[dict]:
    """Raw Canon features for a list of SQL strings, one dict per query:
        {"clauses": [(feats5, n_jc, n_fo, n_tb, n_fc, n_pi), ...],   # >= 1 clause
         "n_join_col", "n_fanout", "n_table", "n_filter_col", "n_pairwise_intra",  # first clause
         "n_clauses"}
    Wraps sice_lib.generate_price_features with a unique workload tag (the repo cache's
    key also carries the queries' digest) and removes the pkl it writes unless
    keep_repo_cache.

    `db_name` selects the statistics database (default: the active one, config.db_name()).
    Every query that fell back to the zero placeholder is classified by check_fallbacks:
    a cross-database fallback raises CanonForeignDatabase (unless strict_db=False)."""
    config.setup_sys_path()
    import sice_lib
    db = db_name or config.db_name()
    sql_list = list(sql_list)
    if not sql_list:
        return []
    tag = tag or f"steer_{uuid.uuid4().hex[:12]}"
    if _repo_cache_paths(tag, len(sql_list)):
        raise RuntimeError(f"repo feature cache already has tag {tag!r}; pick a unique tag")
    flags = price_flags(argsP)
    out = sice_lib.generate_price_features(tag, sql_list, db, flags.pop("bin_size"), **flags)
    if not keep_repo_cache:
        for p in _repo_cache_paths(tag, len(sql_list)):
            try:
                os.remove(p)
            except OSError:
                log.warning("could not remove repo feature cache %s", p)
    if flags["price_n_or"]:
        data, njc, nfo, ntb, nfc, npi = out
        raws = []
        for i, clause_list in enumerate(data):
            clauses = [(_as5(f), int(a), int(b), int(c), int(d), int(e))
                       for (f, a, b, c, d, e) in clause_list]
            raws.append(dict(clauses=clauses, n_join_col=int(njc[i]), n_fanout=int(nfo[i]),
                             n_table=int(ntb[i]), n_filter_col=int(nfc[i]),
                             n_pairwise_intra=int(npi[i]), n_clauses=len(clauses)))
        check_fallbacks(raws, sql_list, argsP, db_name=db, qids=qids, strict=strict_db)
        return raws
    if flags["price_n_pairwise"]:
        data, njc, nfo, ntb, nfc, npi = out
    else:
        data, njc, nfo, ntb, nfc = out
        npi = [0] * len(data)
    raws = []
    for i, f in enumerate(data):
        c = (_as5(f), int(njc[i]), int(nfo[i]), int(ntb[i]), int(nfc[i]), int(npi[i]))
        raws.append(dict(clauses=[c], n_join_col=c[1], n_fanout=c[2], n_table=c[3],
                         n_filter_col=c[4], n_pairwise_intra=c[5], n_clauses=1))
    check_fallbacks(raws, sql_list, argsP, db_name=db, qids=qids, strict=strict_db)
    return raws


def raw_maxima(raws: Iterable[dict]) -> Dict[str, int]:
    """Slot maxima over ALL clauses of the given queries (the padding maxima
    pad_and_cache_features would compute for this list) plus n_clauses."""
    m = {k: 0 for k in MAXIMA_KEYS}
    for r in raws:
        m["n_clauses"] = max(m["n_clauses"], r["n_clauses"])
        for (_, n_jc, n_fo, n_tb, n_fc, n_pi) in r["clauses"]:
            m["n_join_col"] = max(m["n_join_col"], n_jc)
            m["n_fanout"] = max(m["n_fanout"], n_fo)
            m["n_table"] = max(m["n_table"], n_tb)
            m["n_filter_col"] = max(m["n_filter_col"], n_fc)
            m["n_pairwise_intra"] = max(m["n_pairwise_intra"], n_pi)
    return m


def merge_maxima(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    return {k: max(int(a.get(k, 0)), int(b.get(k, 0))) for k in MAXIMA_KEYS}


def layout(maxima: Dict[str, int], dims: Dict[str, int]) -> Tuple[int, int]:
    """(flat_size, mask_len) implied by maxima under the token widths."""
    flat = (maxima["n_join_col"] * dims["bin_size"] + maxima["n_fanout"] * dims["fanout_dim"]
            + maxima["n_table"] * dims["table_dim"] + maxima["n_filter_col"] * dims["filter_dim"]
            + maxima["n_pairwise_intra"] * dims["pairwise_intra_dim"])
    mask = 1 + sum(maxima[k] for k in ("n_join_col", "n_fanout", "n_table", "n_filter_col", "n_pairwise_intra"))
    return flat, mask


def fits(raw: dict, maxima: Dict[str, int]) -> bool:
    if raw["n_clauses"] > maxima["n_clauses"]:
        return False
    for (_, n_jc, n_fo, n_tb, n_fc, n_pi) in raw["clauses"]:
        if (n_jc > maxima["n_join_col"] or n_fo > maxima["n_fanout"] or n_tb > maxima["n_table"]
                or n_fc > maxima["n_filter_col"] or n_pi > maxima["n_pairwise_intra"]):
            return False
    return True


# --------------------------------------------------------------------------- padding
def _pad_single_clause(feats, n_jc, n_fo, n_tb, n_fc, n_pi, mx: Dict[str, int], dims: Dict[str, int]):
    """Verbatim port of sice_lib.pad_and_cache_features._pad_single_clause with the
    maxima passed in instead of computed from the batch."""
    bin_size, table_dim = dims["bin_size"], dims["table_dim"]
    filter_dim, fanout_dim, pw_dim = dims["filter_dim"], dims["fanout_dim"], dims["pairwise_intra_dim"]
    max_n_jc, max_n_fo, max_n_tb = mx["n_join_col"], mx["n_fanout"], mx["n_table"]
    max_n_fc, max_n_pi = mx["n_filter_col"], mx["n_pairwise_intra"]
    if n_jc > max_n_jc or n_fo > max_n_fo or n_tb > max_n_tb or n_fc > max_n_fc or n_pi > max_n_pi:
        raise CanonOverflow(f"counts ({n_jc},{n_fo},{n_tb},{n_fc},{n_pi}) exceed maxima "
                            f"({max_n_jc},{max_n_fo},{max_n_tb},{max_n_fc},{max_n_pi})")
    join_hist, fanout_ext, table_feats, filter_feats, pairwise_feats = _as5(feats)

    if n_jc < max_n_jc:
        pad = torch.full(((max_n_jc - n_jc) * bin_size,), PADDING_VALUE)
        join_hist = torch.cat([join_hist, pad])
    if n_fo < max_n_fo:
        pad = torch.full(((max_n_fo - n_fo) * fanout_dim,), PADDING_VALUE)
        fanout_ext = torch.cat([fanout_ext, pad])
    if n_tb < max_n_tb:
        for _ in range(max_n_tb - n_tb):
            tok = torch.cat([torch.zeros(1), torch.full((table_dim - 1,), PADDING_VALUE)])
            table_feats = torch.cat([table_feats, tok])
    if n_fc < max_n_fc:
        pad = torch.full(((max_n_fc - n_fc) * filter_dim,), PADDING_VALUE)
        if filter_feats is not None and filter_feats.numel() > 0:
            filter_feats = torch.cat([filter_feats, pad])
        else:
            filter_feats = pad
    if n_pi < max_n_pi:
        pad = torch.full(((max_n_pi - n_pi) * pw_dim,), PADDING_VALUE)
        if pairwise_feats is not None and pairwise_feats.numel() > 0:
            pairwise_feats = torch.cat([pairwise_feats, pad])
        else:
            pairwise_feats = pad

    mask = (
        [1]
        + [1] * n_jc + [0] * (max_n_jc - n_jc)
        + [1] * n_fo + [0] * (max_n_fo - n_fo)
        + [1] * n_tb + [0] * (max_n_tb - n_tb)
        + [1] * n_fc + [0] * (max_n_fc - n_fc)
        + [1] * n_pi + [0] * (max_n_pi - n_pi)
    )
    parts = [join_hist, fanout_ext, table_feats]
    if filter_feats is not None and filter_feats.numel() > 0:
        parts.append(filter_feats)
    if pairwise_feats is not None and pairwise_feats.numel() > 0:
        parts.append(pairwise_feats)
    return torch.cat(parts), torch.tensor(mask)


def pad_to_fixed(raw: dict, maxima: Dict[str, int], dims: Dict[str, int], multi_clause: bool = True):
    """Pad one query's raw features to the FIXED maxima.

    multi_clause=True (paper flags, --canon_or): returns
        (price_feat (max_clauses, flat), pad_mask (max_clauses, mask_len), njc, nfo, ntb, nfc, num_clauses)
    exactly as utilsLLM._pack_multi_clause packs pad_and_cache_features' multi-clause output
    (missing clauses are zero rows with an all-zero mask).
    multi_clause=False: single-clause flat layout (flat,), (mask_len,) and num_clauses None.
    Raises CanonOverflow when the query does not fit."""
    clauses = raw["clauses"]
    if not multi_clause:
        feats, n_jc, n_fo, n_tb, n_fc, n_pi = clauses[0]
        flat, mask = _pad_single_clause(feats, n_jc, n_fo, n_tb, n_fc, n_pi, maxima, dims)
        return (flat, mask, raw["n_join_col"], raw["n_fanout"], raw["n_table"], raw["n_filter_col"], None)
    max_clauses = int(maxima["n_clauses"])
    if len(clauses) > max_clauses:
        raise CanonOverflow(f"{len(clauses)} clauses exceed max_clauses={max_clauses}")
    flat_size, mask_size = layout(maxima, dims)
    pf, pm = [], []
    for (feats, n_jc, n_fo, n_tb, n_fc, n_pi) in clauses:
        flat, mask = _pad_single_clause(feats, n_jc, n_fo, n_tb, n_fc, n_pi, maxima, dims)
        assert flat.shape[0] == flat_size and mask.shape[0] == mask_size, \
            f"layout mismatch: got ({flat.shape[0]},{mask.shape[0]}) expected ({flat_size},{mask_size})"
        pf.append(flat)
        pm.append(mask)
    for _ in range(max_clauses - len(clauses)):
        pf.append(torch.zeros(flat_size))
        pm.append(torch.zeros(mask_size, dtype=torch.long))
    price_feat = torch.stack([f if isinstance(f, torch.Tensor) else torch.tensor(f, dtype=torch.float32) for f in pf])
    pad_mask = torch.stack([m if isinstance(m, torch.Tensor) else torch.tensor(m) for m in pm])
    return (price_feat, pad_mask, raw["n_join_col"], raw["n_fanout"], raw["n_table"],
            raw["n_filter_col"], len(clauses))


def broadcast_to_arms(item, n_arms: int = None) -> list:
    """Canon features are SQL-only: the same item object serves all arms of a query."""
    return [item] * (config.N_ARMS if n_arms is None else n_arms)


# --------------------------------------------------------------------------- argsP dims
def apply_maxima_to_args(argsP, maxima: Dict[str, int]) -> Dict[str, int]:
    """Set the padded dims build_price_embedder reads (sice_lib.py:1872-1875 and the
    price_max_n_pairwise_intra used at 1898). Returns what was set."""
    d = {
        "price_max_n_join_col": int(maxima["n_join_col"]),
        "price_max_n_fanout": int(maxima["n_fanout"]),
        "price_max_n_table": int(maxima["n_table"]),
        "price_max_n_filter_col": int(maxima["n_filter_col"]),
        "price_max_n_pairwise_intra": int(maxima["n_pairwise_intra"]),
        "price_max_n_clauses": int(maxima["n_clauses"]),
    }
    for k, v in d.items():
        setattr(argsP, k, v)
    return d


def model_dims_from_args(argsP) -> Dict[str, int]:
    return {"n_join_col": argsP.price_max_n_join_col, "n_fanout": argsP.price_max_n_fanout,
            "n_table": argsP.price_max_n_table, "n_filter_col": argsP.price_max_n_filter_col,
            "n_pairwise_intra": getattr(argsP, "price_max_n_pairwise_intra", 0),
            "n_clauses": getattr(argsP, "price_max_n_clauses", 1)}


def save_maxima(maxima: Dict[str, Any], path: str) -> None:
    """Persist a maxima record. REFUSES to overwrite a file stamped with a different database
    (a stats run must never recompute over -- and poison -- the imdb maxima)."""
    new_db = maxima.get("db")
    if new_db is not None and os.path.exists(path):
        try:
            old_db = load_maxima(path).get("db")
        except (OSError, ValueError):
            old_db = None
        if old_db is not None and old_db != new_db:
            raise CanonDbMismatch(
                f"refusing to overwrite {path}: it holds the Canon maxima of db={old_db!r} and this "
                f"record is db={new_db!r}. Use config.canon_maxima_path({new_db!r}) "
                f"({config.canon_maxima_path(new_db)}) for that database.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(maxima, f, indent=1, sort_keys=True)


def load_maxima(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- workload SQL
def load_workload_sql(workload_dir: str = None) -> Dict[str, str]:
    """{qid: sql} for every .sql file, normalized exactly like the collector's
    load_queries (' '.join(split()) and trailing ';' stripped); qid = 5-digit position
    in sorted file order (what collect_hint_arms.py writes)."""
    workload_dir = workload_dir or config.WORKLOAD_DIR
    if not os.path.isdir(workload_dir):
        return None   # no .sql directory: the maxima are computed over the replay bank itself
    files = sorted(f for f in os.listdir(workload_dir) if f.endswith(".sql"))
    out = {}
    for i, f in enumerate(files):
        with open(os.path.join(workload_dir, f)) as fh:
            out[f"{i:05d}"] = " ".join(fh.read().split()).rstrip(";")
    return out


# --------------------------------------------------------------------------- replay-bank SQL
def bank_sql_by_qid(source) -> Dict[str, str]:
    """{qid: sql} of a REPLAY BANK -- the SQL the harness is actually going to score.

    This is the qid-correct alternative to load_workload_sql(): that one pairs SQL to qids by
    5-digit POSITION in a sorted directory of .sql files, which cannot express a bank collected
    with --ids-file/--qid-offset (qids 100000+, 200000+, 300000+, or a pool index).

    `source` may be
      * a ReplayTable (anything exposing .arms and .sql(qid)),
      * a mapping {qid: {arm: record}} (ReplayTable.arms) or {qid: sql},
      * a bank .jsonl path, a glob matching bank files, or an iterable of those.
    Every record of a qid carries the same 'sql'; the first one seen wins. Records without a
    'qid'/'sql' pair are ignored (a bank line is never partially trusted here)."""
    arms = getattr(source, "arms", None)
    if arms is not None and hasattr(source, "sql"):          # ReplayTable
        return {q: source.sql(q) for q in arms}
    if isinstance(source, dict):
        out: Dict[str, str] = {}
        for q, v in source.items():
            if isinstance(v, str):
                out[str(q)] = v
            elif isinstance(v, dict):                        # {qid: {arm: record}}
                for rec in v.values():
                    s = (rec or {}).get("sql") if isinstance(rec, dict) else None
                    if s:
                        out[str(q)] = s
                        break
        return out
    paths = [source] if isinstance(source, str) else list(source)
    expanded: List[str] = []
    for p in paths:
        if os.path.exists(p):               # a literal path wins over glob interpretation
            expanded.append(p)
            continue
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f"replay bank pattern matched nothing: {p}")
        expanded.extend(hits)
    out = {}
    for p in expanded:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:       # a torn last line of a bank still being collected
                    log.warning("%s: skipping an unparseable line while reading bank SQL", p)
                    continue
                q, s = rec.get("qid"), rec.get("sql")
                if q is None or not s:
                    continue
                out.setdefault(str(q), s)
    if not out:
        raise RuntimeError(f"no {{qid: sql}} found in {expanded}")
    return out


def maxima_workload_kw(sql_by_qid: Dict[str, str], db_name: str = None,
                       sql_source: str = None) -> Dict[str, Any]:
    """WHICH SQL the frozen Canon maxima of a run are computed over -- the workload arguments
    of workload_maxima() for a run that replays `sql_by_qid` (its bank's {qid: sql}).

    LEGACY, unchanged: the DEFAULT database replaying the JOB-D workload DIRECTORY, i.e. every
    qid of the bank is a .sql file of config.WORKLOAD_DIR holding exactly that SQL. The maxima
    are then the directory's 20,000 queries, the bank SQL rides along as extra_sql_by_qid, and
    the file is the published config.CANON_MAXIMA_JSON -- byte-for-byte the call the harness
    has always made (an empty bank also lands here, as before).

    OTHERWISE -- another database, or a bank whose qids are NOT positions in that directory
    (every bank collected with --ids-file/--qid-offset: 100000+, 200000+, 300000+, or a pool
    index) -- the maxima are computed over the BANK ITSELF and persisted in its own file,
    config.canon_maxima_path(db, "bank_<sql digest>"). The directory scheme cannot serve those
    runs at all: on another database it featurizes 20,000 JOB-D queries against that database's
    statistics (CanonForeignDatabase), and on imdb it would write a foreign workload's maxima
    over the published JOB-D file."""
    db = db_name or config.db_name()
    if db == config.DB_NAME:
        # NO fallback here: on the default database an unreadable workload directory is the
        # pre-existing hard error (the published maxima are defined over that directory), and
        # silently substituting the bank would change a legacy run's maxima and its file.
        wl = load_workload_sql()
        if wl is not None and all(wl.get(q) == s for q, s in sql_by_qid.items()):
            log.info("Canon maxima workload: the %s directory (%d .sql files) -- the legacy "
                     "source; all %d bank qids are queries of that directory",
                     config.WORKLOAD_DIR, len(wl), len(sql_by_qid))
            return {"extra_sql_by_qid": dict(sql_by_qid)}
        log.info("Canon maxima workload: the REPLAY BANK (%d qids); its qids are not queries of "
                 "%s, so the directory scheme cannot describe this workload",
                 len(sql_by_qid), config.WORKLOAD_DIR)
    else:
        log.info("Canon maxima workload: the REPLAY BANK (%d qids); db=%s has no .sql workload "
                 "directory (config.WORKLOAD_DIR is the imdb JOB-D one)", len(sql_by_qid), db)
    sql = {str(q): s for q, s in sql_by_qid.items()}
    return {"sql_by_qid": sql, "sql_source": sql_source or "replay bank",
            "workload_tag": f"bank_{sql_digest(sql)}"}


def sql_digest(sql_by_qid: Dict[str, str]) -> str:
    """Content fingerprint of a {qid: sql} workload (order-independent, 16 hex chars).

    Identifies WHICH queries a persisted maxima record was computed over, so a bank's maxima
    file can never be mistaken for another bank's just because both have the same n_queries."""
    h = hashlib.sha1()
    for q in sorted(sql_by_qid):
        h.update(str(q).encode())
        h.update(b"\x00")
        h.update(str(sql_by_qid[q]).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- cache
class CanonFeaturizer:
    """Per-qid cached Canon features padded to fixed maxima.

    raw cache: <cache_dir>/<qid>.pkl (raw clause tuples + counts, maxima-independent),
    validated on every hit against (sql, db, Canon flags) -- qid alone is just a position
    in sorted .sql order; a corrupt pickle is deleted and re-featurized. Writers use a
    per-process temp name + os.replace so concurrent runs never publish a torn file.
    Padded items are memoized in memory per qid for the current maxima; forget() bounds
    the memo (the harness drops a batch's qids after its update).
    """

    def __init__(self, argsP, maxima: Dict[str, int], cache_dir: str = None, mem_cache: bool = True,
                 db_name: str = None, strict_db: bool = True):
        self.argsP = argsP
        self.maxima = {k: int(maxima[k]) for k in MAXIMA_KEYS}
        self.dims = price_dims(argsP)
        self.multi_clause = bool(getattr(argsP, "price_n_or", False))
        # statistics database + its OWN cache directory (raw features of two databases are not
        # interchangeable; the default database keeps the legacy directory)
        self.db_name = db_name or config.db_name()
        self.strict_db = bool(strict_db)
        self.cache_dir = cache_dir or default_cache_dir(self.db_name)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.flat_size, self.mask_len = layout(self.maxima, self.dims)
        self._items: Dict[str, tuple] = {} if mem_cache else None
        self.flags = price_flags(argsP)
        self.n_featurized = 0
        self.n_cache_hits = 0
        self.n_invalidated = 0      # cache entries rejected (sql / db / flags mismatch)
        self.n_corrupt = 0          # unreadable pickles deleted
        self.n_fallback = 0         # zero-placeholder features accepted (same-database failures)
        self.last_featurize_ms = 0.0

    # ---- raw cache ----
    def raw_path(self, qid: str) -> str:
        return os.path.join(self.cache_dir, f"{qid}.pkl")

    def has_raw(self, qid: str) -> bool:
        return os.path.exists(self.raw_path(qid))

    def load_raw(self, qid: str) -> dict:
        with open(self.raw_path(qid), "rb") as f:
            return pickle.load(f)

    def save_raw(self, qid: str, raw: dict) -> None:
        """Atomic publish: unique temp file (pid + random) in cache_dir, then os.replace;
        the last complete writer wins and a reader never sees a partial pickle."""
        final = self.raw_path(qid)
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, prefix=f"{qid}.{os.getpid()}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(raw, f)
            os.replace(tmp, final)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    def _stamp(self, raw: dict, qid: str, sql: str) -> dict:
        raw["qid"] = qid
        raw["sql"] = sql
        raw["db"] = self.db_name
        raw["flags"] = dict(self.flags)
        return raw

    def _valid_raw(self, raw: Any, qid: str, sql: str) -> bool:
        return (isinstance(raw, dict) and raw.get("qid") == qid and raw.get("sql") == sql
                and raw.get("db") == self.db_name and raw.get("flags") == self.flags
                and "clauses" in raw)

    def _read_cached(self, qid: str, sql: str) -> Optional[dict]:
        """A validated cache entry, or None (missing / stale / corrupt -> re-featurize)."""
        path = self.raw_path(qid)
        if not os.path.exists(path):
            return None
        try:
            raw = self.load_raw(qid)
        except (EOFError, pickle.UnpicklingError, AttributeError, ValueError, OSError) as e:
            self.n_corrupt += 1
            log.warning("canon cache %s unreadable (%r); deleting and re-featurizing", path, e)
            try:
                os.remove(path)
            except OSError:
                pass
            return None
        if not self._valid_raw(raw, qid, sql):
            self.n_invalidated += 1
            log.warning("canon cache %s stale (sql/db/flags differ from the request); re-featurizing", path)
            return None
        return raw

    def ensure_raw(self, pairs: Sequence[Tuple[str, str]], tag: str = None,
                   use_cache: bool = True) -> Dict[str, dict]:
        """Raw features for (qid, sql) pairs; the ones not served by the (validated) cache
        are featurized in ONE generate_price_features call. use_cache=False skips the disk
        cache entirely (no read, no write): the caller pays the SQL featurization now."""
        raws: Dict[str, dict] = {}
        missing: List[Tuple[str, str]] = []
        for qid, sql in pairs:
            raw = self._read_cached(qid, sql) if use_cache else None
            if raw is not None:
                raws[qid] = raw
                self.n_cache_hits += 1
            else:
                missing.append((qid, sql))
        self.last_featurize_ms = 0.0
        if missing:
            t0 = time.perf_counter()
            new = featurize_sql([s for _, s in missing], self.argsP, tag=tag,
                                db_name=self.db_name, qids=[q for q, _ in missing],
                                strict_db=self.strict_db)
            self.last_featurize_ms = (time.perf_counter() - t0) * 1000.0
            for (qid, sql), raw in zip(missing, new):
                self._stamp(raw, qid, sql)
                if raw.get("canon_fallback"):
                    self.n_fallback += 1
                raw["featurize_ms"] = self.last_featurize_ms / len(missing)
                if use_cache:
                    self.save_raw(qid, raw)
                raws[qid] = raw
            self.n_featurized += len(missing)
        return raws

    # ---- padded items ----
    def pad(self, raw: dict):
        return pad_to_fixed(raw, self.maxima, self.dims, multi_clause=self.multi_clause)

    def features(self, qid: str, sql: str, use_cache: bool = True):
        """Padded item for one query (see module docstring). Raises CanonOverflow."""
        if self._items is not None and qid in self._items:
            return self._items[qid]
        raw = self.ensure_raw([(qid, sql)], use_cache=use_cache)[qid]
        item = self.pad(raw)
        if self._items is not None:
            self._items[qid] = item
        return item

    def features_many(self, pairs: Sequence[Tuple[str, str]], tag: str = None,
                      use_cache: bool = True) -> Dict[str, tuple]:
        """{qid: item} for a batch (one featurization call for the qids not memoized /
        cached). Queries that overflow the maxima are omitted and listed in
        self.last_overflow. use_cache=False bypasses the disk cache (see ensure_raw)."""
        todo = [(q, s) for q, s in pairs if self._items is None or q not in self._items]
        raws = self.ensure_raw(todo, tag=tag, use_cache=use_cache) if todo else {}
        out: Dict[str, tuple] = {}
        self.last_overflow: List[str] = []
        for qid, _ in pairs:
            if self._items is not None and qid in self._items:
                out[qid] = self._items[qid]
                continue
            try:
                item = self.pad(raws[qid])
            except CanonOverflow as e:
                log.warning("qid %s overflows the Canon maxima: %s", qid, e)
                self.last_overflow.append(qid)
                continue
            if self._items is not None:
                self._items[qid] = item
            out[qid] = item
        return out

    def forget(self, qids: Iterable[str] = None) -> int:
        """Drop memoized padded items (all when qids is None). Returns the count dropped."""
        if self._items is None:
            return 0
        if qids is None:
            n = len(self._items)
            self._items.clear()
            return n
        n = 0
        for q in qids:
            if self._items.pop(q, None) is not None:
                n += 1
        return n

    def n_memoized(self) -> int:
        return 0 if self._items is None else len(self._items)

    def check_item(self, item) -> None:
        pf, pm = item[0], item[1]
        if self.multi_clause:
            assert pf.shape == (self.maxima["n_clauses"], self.flat_size), pf.shape
            assert pm.shape == (self.maxima["n_clauses"], self.mask_len), pm.shape
        else:
            assert pf.shape == (self.flat_size,) and pm.shape == (self.mask_len,)

    def manifest(self) -> Dict[str, Any]:
        return {"maxima": dict(self.maxima), "dims": dict(self.dims), "flat_size": self.flat_size,
                "mask_len": self.mask_len, "multi_clause": self.multi_clause, "cache_dir": self.cache_dir,
                "flags": dict(self.flags), "db": self.db_name,
                "statistics_dir": statistics_dir(self.db_name), "strict_db": self.strict_db,
                "n_featurized": self.n_featurized, "n_cache_hits": self.n_cache_hits,
                "n_invalidated": self.n_invalidated, "n_corrupt": self.n_corrupt,
                "n_fallback": self.n_fallback}


# --------------------------------------------------------------------------- global maxima
def global_maxima(sql_by_qid: Dict[str, str], argsP=None, cache_dir: str = None,
                  chunk_size: int = 500, progress=None, db_name: str = None,
                  strict_db: bool = True) -> Dict[str, Any]:
    """Slot maxima over ALL clauses of every query in sql_by_qid (label-free).

    Featurizes in chunks (unique tag each); when cache_dir is given the raw features
    are written there per qid, so this pass doubles as the pre-featurization of the
    whole workload. Returns the maxima (MAXIMA_KEYS) plus dims/flat_size/mask_len/
    n_queries/flags for the manifest."""
    argsP = build_argsP() if argsP is None else argsP
    db = db_name or config.db_name()
    dims = price_dims(argsP)
    qids = sorted(sql_by_qid, key=lambda q: int(q) if q.isdigit() else q)
    maxima = {k: 0 for k in MAXIMA_KEYS}
    feat = (CanonFeaturizer(argsP, maxima, cache_dir=cache_dir, db_name=db, strict_db=strict_db)
            if cache_dir else None)
    n_done = 0
    for i in range(0, len(qids), chunk_size):
        chunk = [(q, sql_by_qid[q]) for q in qids[i:i + chunk_size]]
        if feat is not None:
            raws = list(feat.ensure_raw(chunk).values())
        else:
            raws = featurize_sql([s for _, s in chunk], argsP, db_name=db,
                                 qids=[q for q, _ in chunk], strict_db=strict_db)
        maxima = merge_maxima(maxima, raw_maxima(raws))
        n_done += len(chunk)
        if progress:
            progress(n_done, len(qids), dict(maxima))
    flat, mask = layout(maxima, dims)
    out: Dict[str, Any] = dict(maxima)
    out.update({"dims": dims, "flat_size": flat, "mask_len": mask, "n_queries": len(qids),
                "flags": price_flags(argsP), "db": db})
    return out


# --------------------------------------------------------------------------- frozen workload maxima
def maxima_only(m: Dict[str, Any]) -> Dict[str, int]:
    return {k: int(m[k]) for k in MAXIMA_KEYS}


def maxima_compatible(stored: Dict[str, Any], argsP, n_queries: int = None,
                      db_name: str = None, digest: str = None) -> Optional[str]:
    """None when a persisted maxima record was produced under the current db / Canon flags
    (and workload size, when given); else the reason it cannot be reused.

    `digest` (sql_digest of the workload) is checked only when the caller supplies one -- the
    directory workload never does, so records written before this field existed stay reusable
    byte-for-byte; a bank always does, and a record without the field is then NOT reused."""
    db = db_name or config.db_name()
    if any(k not in stored for k in MAXIMA_KEYS):
        return "missing maxima keys"
    if stored.get("db") != db:
        return f"db {stored.get('db')!r} != {db!r}"
    if stored.get("flags") != price_flags(argsP):
        return f"flags {stored.get('flags')} != {price_flags(argsP)}"
    if n_queries is not None and stored.get("n_queries") != n_queries:
        return f"n_queries {stored.get('n_queries')} != {n_queries}"
    if digest is not None and stored.get("sql_digest") != digest:
        return f"sql_digest {stored.get('sql_digest')!r} != {digest!r}"
    return None


def workload_maxima(argsP=None, path: str = None, workload_dir: str = None,
                    extra_sql_by_qid: Dict[str, str] = None, force: bool = False,
                    chunk_size: int = 500, progress=None, db_name: str = None,
                    strict_db: bool = True, sql_by_qid: Dict[str, str] = None,
                    sql_source: str = None, workload_tag: str = None) -> Dict[str, Any]:
    """The FROZEN Canon slot maxima of the whole workload, persisted at `path`
    and loaded from there on every later call (after checking db / flags / workload size).

    The workload SQL comes from ONE of two sources:
      * `sql_by_qid` -- an explicit {qid: sql}, e.g. canon_feats.bank_sql_by_qid(table) for
        the REPLAY BANK the harness is running on. This is the only source that works for a
        bank whose qids are not 5-digit positions in a .sql directory (--ids-file /
        --qid-offset) or for a database other than the JOB-D imdb one. The record is stamped
        with sql_digest() and, from then on, only reused for the same query set.
      * the DIRECTORY `workload_dir` (default config.WORKLOAD_DIR) -- every .sql file, paired
        to qids by sorted position (canon_feats.load_workload_sql). Unchanged legacy path:
        same default `path` (config.canon_maxima_path(db): the legacy CANON_MAXIMA_JSON for
        the DEFAULT database), same reuse test, same record fields.
    Passing both is an error.

    `extra_sql_by_qid` (e.g. the collector's SQL of the vocab rows) is merged in: only entries
    whose qid is absent from the workload or whose SQL differs are featurized additionally.
    Nothing is written to the raw feature cache (the stream pays its SQL featurization at
    first use).

    `path` defaults to config.canon_maxima_path(db, workload_tag) -- pass `workload_tag` with
    `sql_by_qid` so a bank gets its OWN file instead of writing over the directory workload's.

    A file stamped with a DIFFERENT database is never recomputed over: that raises
    CanonDbMismatch (it would poison the other database's runs)."""
    argsP = build_argsP() if argsP is None else argsP
    db = db_name or config.db_name()
    if sql_by_qid is not None and workload_dir is not None:
        raise ValueError("workload_maxima: pass EITHER sql_by_qid (an explicit workload, e.g. a "
                         "replay bank) OR workload_dir (a directory of .sql files), not both")
    path = path or config.canon_maxima_path(db, workload_tag)
    digest = None
    if sql_by_qid is not None:
        sql = {str(q): s for q, s in sql_by_qid.items()}
        if not sql:
            raise ValueError("workload_maxima: sql_by_qid is empty")
        digest = sql_digest(sql)
    else:
        sql = load_workload_sql(workload_dir)
        n_sql = config.n_workload_queries(workload_dir)
        if len(sql) != n_sql:
            raise RuntimeError(f"workload SQL count {len(sql)} != .sql files {n_sql}")
    extra = {q: s for q, s in (extra_sql_by_qid or {}).items() if sql.get(q) != s}
    if os.path.exists(path):
        stored_db = None
        try:
            stored_db = load_maxima(path).get("db")
        except (OSError, ValueError):
            stored_db = None
        if stored_db is not None and stored_db != db:
            raise CanonDbMismatch(
                f"{path} holds the Canon maxima of db={stored_db!r}, this run is db={db!r}; "
                f"recomputing would overwrite them. Use {config.canon_maxima_path(db)} "
                f"(the default path of db={db!r}) instead.")
    if not force and os.path.exists(path):
        stored = load_maxima(path)
        why = maxima_compatible(stored, argsP, n_queries=len(sql), db_name=db, digest=digest)
        if why is None:
            if extra:
                more = global_maxima(extra, argsP, cache_dir=None, chunk_size=chunk_size,
                                     progress=progress, db_name=db, strict_db=strict_db)
                merged = merge_maxima(maxima_only(stored), maxima_only(more))
                if merged != maxima_only(stored):
                    raise RuntimeError(f"{path}: {len(extra)} extra SQL exceed the frozen maxima "
                                       f"{maxima_only(stored)} -> {merged}; delete the file to recompute")
            stored["source"] = "loaded"
            stored["path"] = path
            return stored
        log.warning("%s not reusable (%s); recomputing", path, why)
    t0 = time.perf_counter()
    out = global_maxima(sql, argsP, cache_dir=None, chunk_size=chunk_size, progress=progress,
                        db_name=db, strict_db=strict_db)
    if extra:
        more = global_maxima(extra, argsP, cache_dir=None, chunk_size=chunk_size, progress=progress,
                             db_name=db, strict_db=strict_db)
        out.update(merge_maxima(maxima_only(out), maxima_only(more)))
        out["flat_size"], out["mask_len"] = layout(maxima_only(out), out["dims"])
        out["n_extra_sql"] = len(extra)
    if digest is None:
        # unchanged legacy record: exactly the fields the persisted imdb JOB-D file has
        out["workload_dir"] = os.path.abspath(workload_dir or config.WORKLOAD_DIR)
    else:
        out["sql_digest"] = digest
        out["sql_source"] = sql_source or "sql_by_qid"
        if workload_tag:
            out["workload_tag"] = workload_tag
    out["compute_s"] = time.perf_counter() - t0
    out["created_at"] = time.time()
    save_maxima(out, path)
    out["source"] = "computed"
    out["path"] = path
    log.info("workload maxima over %d SQL -> %s (%.0f s): %s", len(sql), path, out["compute_s"], maxima_only(out))
    return out


def _cli(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Compute/persist the frozen Canon maxima of the whole workload")
    p.add_argument("--db-name", default=config.DB_NAME,
                   help="Canon statistics database (default %(default)s); also selects the default "
                        "maxima path (<stem>_<db>.json for a non-default database)")
    p.add_argument("--path", default=None,
                   help="maxima file (default: config.canon_maxima_path(--db-name))")
    p.add_argument("--workload-dir", default=None,
                   help="directory of .sql files (qid = 5-digit sorted position); mutually "
                        "exclusive with --bank")
    p.add_argument("--bank", action="append", default=None,
                   help="replay bank .jsonl (or glob), repeatable: take the workload SQL from the "
                        "bank's own {qid: sql} instead of a .sql directory -- the only source that "
                        "works for banks collected with --ids-file/--qid-offset")
    p.add_argument("--workload-tag", default=None,
                   help="suffix of the default maxima file (<stem>[_<db>][_<tag>].json); with "
                        "--bank it defaults to bank_<sql digest>")
    p.add_argument("--force", action="store_true", help="recompute even when the file exists")
    p.add_argument("--chunk-size", type=int, default=500)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config.set_db_name(a.db_name)

    def prog(n, total, mx):
        print(f"[maxima] {n}/{total} {mx}", flush=True)

    kw: Dict[str, Any] = {}
    if a.bank:
        kw["sql_by_qid"] = bank_sql_by_qid(a.bank)
        kw["sql_source"] = ",".join(a.bank)
        kw["workload_tag"] = a.workload_tag or f"bank_{sql_digest(kw['sql_by_qid'])}"
    else:
        kw["workload_dir"] = a.workload_dir
        if a.workload_tag:
            kw["workload_tag"] = a.workload_tag
    out = workload_maxima(path=a.path, force=a.force,
                          chunk_size=a.chunk_size, progress=prog, db_name=config.db_name(), **kw)
    print(json.dumps({k: out[k] for k in (*MAXIMA_KEYS, "flat_size", "mask_len", "n_queries", "source", "path")}))
    return out


if __name__ == "__main__":
    _cli()
