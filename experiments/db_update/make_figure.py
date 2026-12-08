"""Figure 6 (database updates) from data/db_update/results/.

For each test set and system: the 50th/90th/95th-percentile Q-error of every state divided by that of state 1
(before the update), then the mean over the systems that have all five states. One panel per test set.

Usage: python experiments/db_update/make_figure.py [results_dir] [backbone] [seed]
Output: data/db_update/figure6_<set>.pdf and the ratios printed to stdout.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "db_update", "results")
BACKBONE = sys.argv[2] if len(sys.argv) > 2 else "bert4"
SEED = sys.argv[3] if len(sys.argv) > 3 else "42"
SYSTEMS = ["postgres", "duckdb", "spark"]
SETS = [("imdb", "syn", "Synthetic"), ("imdb", "job", "JOB-light"), ("imdb", "job_full", "JOB"), ("stats", "sceb", "STATS")]
QUANTILES = [50, 90, 95]
STATES = [1, 2, 3, 4, 5]


def quantiles(path):
    q = pd.read_csv(path).q_error.to_numpy()
    return np.array([np.percentile(q, k) for k in QUANTILES])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ds, s, name in SETS:
        per_system = []
        for sysn in SYSTEMS:
            paths = [os.path.join(RESULTS, f"{sysn}_{ds}_{BACKBONE}_s{SEED}_S{k}_{s}_perquery.csv") for k in STATES]
            if all(os.path.exists(p) for p in paths):
                v = np.array([quantiles(p) for p in paths])
                per_system.append(v / v[0])
        if not per_system:
            print(f"{name}: no complete system")
            continue
        m = np.mean(per_system, axis=0)
        print(f"{name} ({len(per_system)} systems): " +
              "  ".join(f"state {k}: " + "/".join(f"{x:.2f}" for x in m[i]) for i, k in enumerate(STATES)))
        fig, ax = plt.subplots(figsize=(1.72, 1.35))
        x, w = np.arange(len(STATES)), 0.27
        for i, k in enumerate(QUANTILES):
            ax.bar(x + (i - 1) * w, m[:, i], w, label=f"{k}th")
        ax.axhline(1.0, color="k", lw=0.6, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in STATES], fontsize=6.5)
        ax.set_xlabel("State", fontsize=6.5)
        ax.set_ylabel("Q-error / state 1", fontsize=6.5)
        ax.set_title(name, fontsize=8)
        ax.tick_params(axis="y", labelsize=6)
        ax.legend(ncol=3, fontsize=5, frameon=False)
        fig.tight_layout(pad=0.25)
        fig.savefig(os.path.join(RESULTS, "..", f"figure6_{s}.pdf"))
        plt.close(fig)


if __name__ == "__main__":
    main()
