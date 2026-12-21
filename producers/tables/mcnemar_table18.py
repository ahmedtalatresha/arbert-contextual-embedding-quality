"""Recompute Table 18 (paired comparisons on the retained per-document predictions).

Reads the published prediction arrays in predictions/ and the test labels in
producers/tables/y_test.npy, and prints b, c, the McNemar chi-square with
continuity correction, its p value, and the Holm-adjusted p over the three
comparisons -- the same statistic and the same correction the paper reports.

Run from the repository root:  python producers/tables/mcnemar_table18.py
"""

import os
import sys

import numpy as np
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PAIRS = [
    ("TF-IDF SVM", "frozen ARBERT SVM", "tfidf_SVM.npy", "frozen_SVM.npy"),
    ("TF-IDF SVM", "fine-tuned ARBERT SVM", "tfidf_SVM.npy", "finetuned_svm_seed42.npy"),
    ("frozen ARBERT SVM", "fine-tuned ARBERT SVM", "frozen_SVM.npy", "finetuned_svm_seed42.npy"),
]


def load(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        sys.exit(f"missing {path}; run from the repository root")
    return np.load(full)


def main():
    y = load(os.path.join("producers", "tables", "y_test.npy"))
    rows = []
    for name_a, name_b, file_a, file_b in PAIRS:
        a, b = load(os.path.join("predictions", file_a)), load(os.path.join("predictions", file_b))
        if not (len(a) == len(b) == len(y)):
            sys.exit(f"length mismatch: {file_a} {len(a)}, {file_b} {len(b)}, y_test {len(y)}")
        correct_a, correct_b = a == y, b == y
        only_a = int(np.sum(correct_a & ~correct_b))   # b
        only_b = int(np.sum(~correct_a & correct_b))   # c
        stat = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
        rows.append((name_a, name_b, only_a, only_b, stat, chi2.sf(stat, 1)))

    # Holm over the three comparisons.
    order = sorted(range(len(rows)), key=lambda i: rows[i][5])
    holm = [None] * len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        adjusted = min(1.0, (len(rows) - rank) * rows[i][5])
        running = max(running, adjusted)
        holm[i] = running

    print(f"n = {len(y)} documents\n")
    print(f"{'comparison':52s} {'b':>5s} {'c':>5s} {'chi2':>9s} {'p':>11s} {'Holm p':>11s}")
    for (name_a, name_b, only_a, only_b, stat, p), adj in zip(rows, holm):
        label = f"{name_a} vs {name_b}"
        print(f"{label:52s} {only_a:5d} {only_b:5d} {stat:9.2f} {p:11.3e} {adj:11.3e}")


if __name__ == "__main__":
    main()
