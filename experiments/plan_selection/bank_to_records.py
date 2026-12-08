"""Expand a plan bank into the per-plan records the harness replays (--arms-glob).

Input  data/plan_selection/<workload>.jsonl.gz, one line per query:
         qid, file, sql, hints {hint_set: plan fingerprint | None},
         plans {fingerprint: {hint_set, plan, planning_ms, exec_ms, total_ms, timed_out}}
       Every plan is a DISTINCT plan of Bao's 49 hint sets, executed on PostgreSQL with a flat 120 s cap
       (timed_out = True, total_ms = None beyond it); plans that hit the 1 GB temp-file limit are already removed.
Output data/plan_selection/<workload>_arms49.jsonl, one line per distinct plan; arm = the first hint set
       that produced the plan.

Usage: python -m plan_selection.bank_to_records [jobd stack]   (run from experiments/)
"""
import gzip
import json
import os
import sys

from . import config


def expand(workload: str) -> str:
    src = os.path.join(config.STEER_ROOT, f"{workload}.jsonl.gz")
    dst = os.path.join(config.STEER_ROOT, f"{workload}_arms49.jsonl")
    n_q = n_p = 0
    with gzip.open(src, "rt") as fin, open(dst + ".tmp", "w") as fout:
        for line in fin:
            r = json.loads(line)
            n_q += 1
            for fp, p in r["plans"].items():
                fout.write(json.dumps({"qid": r["qid"], "arm": p["hint_set"], "sql": r["sql"], "plan": p["plan"],
                                       "planning_ms": p["planning_ms"], "exec_ms": p["exec_ms"],
                                       "total_ms": p["total_ms"], "timed_out": p["timed_out"], "error": None,
                                       "measured": True, "fingerprint": fp}) + "\n")
                n_p += 1
    os.replace(dst + ".tmp", dst)
    print(f"{workload}: {n_q} queries, {n_p} distinct plans -> {dst}")
    return dst


if __name__ == "__main__":
    for w in sys.argv[1:] or ["jobd", "stack"]:
        expand(w)
