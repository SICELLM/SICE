"""Table 7 (end-to-end plan selection) from data/plan_selection/results/, averaged over the available seeds.

Per (workload, method, seed) run <workload>_<method>_s<seed>/batches.csv and its re-timed scoring run
<workload>_<method>_s<seed>_retime/timing.csv:
  Exec.          sum over test queries of the measured runtime of the selected plan (s)
  Exec.+sel.     Exec. + the forward passes over all candidate plans (scoring run, featurization excluded)
  10xExec.+sel.  the test workload executed ten times after one selection
  Q-error 95th   95th percentile over all scored candidates of max(pred/actual, actual/pred)
PG default / Oracle: the PostgreSQL default plan / the fastest candidate of every test query.

Usage: python experiments/plan_selection/make_table.py [results_dir]
"""
import csv
import glob
import os
import re
import sys

import numpy as np

RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "plan_selection", "results")
METHODS = [("sice_bert2", "SICE (BERT-2)"), ("sice_sentbert", "SICE (SentBERT)"), ("sice_bert4", "SICE (BERT-4)"),
           ("bao", "Bao"), ("qf", "QueryFormer"), ("aimai", "AI-meets-AI"), ("e2e", "E2E-Cost")]
WORKLOADS = [("jobd", "JOB-D"), ("stack", "Stack")]


def cell(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "batches.csv"))))
    chosen = [r for r in rows if r["chosen"] == "True"]
    ex = sum(float(r["replayed_ms"]) for r in chosen) / 1000
    fwd = sum(float(r["score_ms"]) for r in csv.DictReader(open(os.path.join(run_dir + "_retime", "timing.csv")))) / 1000
    q = []
    for r in rows:
        try:
            p, a = float(r["pred_ms"]), float(r["arm_ms"])
        except ValueError:
            continue
        if p > 0 and a > 0:
            q.append(max(p / a, a / p))
    return dict(exec=ex, sel=ex + fwd, x10=10 * ex + fwd, q95=float(np.percentile(q, 95)),
                default=sum(float(r["default_ms"]) for r in chosen) / 1000,
                oracle=sum(float(r["best_ms"]) for r in chosen) / 1000)


def main():
    for w, wname in WORKLOADS:
        print(f"\n{wname}")
        print(f"  {'Method':18s} {'seeds':>5s} {'Exec.':>10s} {'Exec.+sel.':>11s} {'10xExec.+sel.':>14s} {'Q-err 95th':>10s}")
        ref = None
        for m, name in METHODS:
            runs = [d for d in glob.glob(os.path.join(RESULTS, f"{w}_{m}_s*"))
                    if re.fullmatch(rf"{w}_{m}_s\d+", os.path.basename(d))
                    and os.path.exists(os.path.join(d + "_retime", "timing.csv"))]
            if not runs:
                print(f"  {name:18s} {'-':>5s}")
                continue
            cs = [cell(d) for d in sorted(runs)]
            avg = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
            ref = ref or avg
            print(f"  {name:18s} {len(cs):5d} {avg['exec']:10,.1f} {avg['sel']:11,.1f} {avg['x10']:14,.0f} {avg['q95']:10.2f}")
        if ref:
            print(f"  {'PG default':18s} {'':5s} {ref['default']:10,.1f} {'---':>11s} {10 * ref['default']:14,.0f}")
            print(f"  {'Oracle':18s} {'':5s} {ref['oracle']:10,.1f} {'---':>11s} {10 * ref['oracle']:14,.0f}")


if __name__ == "__main__":
    main()
