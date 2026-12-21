"""Recompute the paired tests reported with Table 19 (preprocessing ablation).

Reads the four frozen-SVM prediction arrays in predictions/ablation/ and the
test labels in producers/tables/y_test.npy, and prints, for each preprocessing
variant against raw text, b, c, the McNemar chi-square with continuity
correction, its p value, and the Holm-adjusted p over the three comparisons.

The Holm correction is applied to the chi-square p values, which is the same
basis Table 18 uses, so the two tables are one statistic.

Run from the repository root:  python producers/tables/mcnemar_table19.py
"""

import os
import sys

import numpy as np
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARMS = [("normalised", "frozen_svm_norm.npy"),
        ("stop-word removal", "frozen_svm_nostop.npy"),
        ("ISRI stemming", "frozen_svm_stem.npy")]


def load(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        sys.exit(f"missing {path}; run from the repository root")
    return np.load(full)


def main():
    y = load(os.path.join("producers", "tables", "y_test.npy"))
    raw = load(os.path.join("predictions", "ablation", "frozen_svm_raw.npy"))
    if len(raw) != len(y):
        sys.exit(f"length mismatch: raw {len(raw)}, y_test {len(y)}")
    raw_ok = raw == y

    rows = []
    for name, filename in ARMS:
        arm = load(os.path.join("predictions", "ablation", filename))
        if len(arm) != len(y):
            sys.exit(f"length mismatch: {filename} {len(arm)}, y_test {len(y)}")
        arm_ok = arm == y
        only_arm = int(np.sum(~raw_ok & arm_ok))   # b
        only_raw = int(np.sum(raw_ok & ~arm_ok))   # c
        stat = (abs(only_arm - only_raw) - 1) ** 2 / (only_arm + only_raw)
        rows.append((name, only_arm, only_raw, stat, chi2.sf(stat, 1)))

    order = sorted(range(len(rows)), key=lambda i: rows[i][4])
    holm = [None] * len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i][4]))
        holm[i] = running

    print(f"n = {len(y)} documents; comparisons against raw text\n")
    print(f"{'variant':20s} {'b':>5s} {'c':>5s} {'chi2':>9s} {'p':>11s} {'Holm p':>11s}")
    for (name, only_arm, only_raw, stat, p), adj in zip(rows, holm):
        print(f"{name:20s} {only_arm:5d} {only_raw:5d} {stat:9.2f} {p:11.3e} {adj:11.3e}")


if __name__ == "__main__":
    main()
