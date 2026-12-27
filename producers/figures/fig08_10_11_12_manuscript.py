"""Producers for Figures 8, 10, 11 and 12 (manuscript layout).
Usage: python figs_r2.py <data.json> <outdir>
data.json: {"tfidf": {model: [acc, f1]}, "frozen": {...}, "finetuned": {...}}  accuracies in per cent.
Ties in accuracy keep the order of the table rows (the order of the dicts in data.json)."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open(sys.argv[1])); OUT = sys.argv[2]
C = {"tfidf": "#7fb3d5", "frozen": "#f5b041", "finetuned": "#2e9e8f"}
NAME = {"tfidf": "TF-IDF", "frozen": "Frozen ARBERT", "finetuned": "Fine-tuned ARBERT"}
EDGE, BEST, WEAK, GREY = "#1f3763", "#1f6f45", "#b03a2e", "#b7b7b7"
ARMS = ["tfidf", "frozen", "finetuned"]
SHORT = {"HistGradientBoosting": "HistGB"}
DPI = 1200
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS if (FS:=float(sys.argv[3]) if len(sys.argv)>3 else 6.5) else 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
def ranked(arm):
    items = list(D[arm].items())
    # ascending with a stable sort, then reversed: ties appear in reverse table order, as in the manuscript
    return sorted(items, key=lambda kv: kv[1][0])[::-1]
def save(fig, name, size):
    fig.set_size_inches(size[0] / DPI, size[1] / DPI)
    fig.savefig(f"{OUT}/{name}.png", dpi=DPI); plt.close(fig)

# ---------------- Figure 8 ----------------
fig, axs = plt.subplots(1, 3, figsize=(7583 / DPI, 4569 / DPI))
for ax, arm in zip(axs, ARMS):
    rows = ranked(arm); names = [SHORT.get(k, k) for k, _ in rows]; acc = np.array([v[0] for _, v in rows])
    y = np.arange(len(rows))[::-1]; mean = np.mean([v[0] for v in D[arm].values()])
    lo = 84
    for yi, a in zip(y, acc):
        ax.plot([lo, max(a, lo)], [yi, yi], color=GREY, lw=0.9, zorder=1)
        if a >= lo: ax.plot(a, yi, "o", color=C[arm], ms=4.2, zorder=3)
        else:
            ax.annotate("", xy=(lo, yi), xytext=(lo + 0.6, yi), arrowprops=dict(arrowstyle="-|>", color=WEAK, lw=0.6, mutation_scale=4))
            ax.text(lo + 0.5, yi, f"{a:.2f}, off scale", color=WEAK, va="center", fontsize=plt.rcParams["font.size"] * 0.95)
    ax.axvline(mean, color="#333333", ls="--", lw=0.8, zorder=2)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(lo, 99.3); ax.set_xticks([85, 90, 95])
    ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_title(NAME[arm], fontsize=plt.rcParams["font.size"] * 1.1)
    ax.set_xlabel("Test accuracy (%)")
fig.subplots_adjust(left=0.145, right=0.985, top=0.93, bottom=0.115, wspace=0.85)
save(fig, "Figure08", (7583, 4569))

# ---------------- Figure 10 ----------------
fig, ax = plt.subplots(figsize=(7833 / DPI, 3558 / DPI))
for i, arm in enumerate(ARMS):
    acc = [v[0] for v in D[arm].values()]; best, mean, weak = max(acc), np.mean(acc), min(acc)
    base = i
    for off, val, mk, col, ms in [(+0.22, weak, "s", WEAK, 4.2), (0.0, best, "D", BEST, 4.0), (-0.22, mean, "o", C[arm], 4.2)]:
        yy = base + off
        ax.plot([84, max(val, 84)], [yy, yy], color="#cccccc", lw=0.8, zorder=1)
        if val >= 84:
            ax.plot(val, yy, mk, color=col, ms=ms, zorder=3)
            ax.text(val + 0.16, yy, f"{val:.2f}", va="center", fontsize=plt.rcParams["font.size"] * 0.95)
        else:
            ax.annotate("", xy=(84, yy), xytext=(84.65, yy), arrowprops=dict(arrowstyle="-|>", color=WEAK, lw=0.6, mutation_scale=4))
            ax.text(84.75, yy, f"{val:.2f}", va="center", color=WEAK, fontsize=plt.rcParams["font.size"] * 0.95)
ax.set_yticks(range(3)); ax.set_yticklabels([NAME[a] for a in ARMS]); ax.set_xlim(84, 98.5); ax.set_xticks(range(84, 99, 2))
ax.set_ylim(-0.6, 2.5); ax.set_xlabel("Test accuracy (%)")
h = [plt.Line2D([], [], marker="o", ls="", color="#555555", ms=5), plt.Line2D([], [], marker="D", ls="", color=BEST, ms=5),
     plt.Line2D([], [], marker="s", ls="", color=WEAK, ms=5)]
fig.legend(h, ["mean over the sixteen classifiers", "best", "weakest"], loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.52, 0.035), columnspacing=2.0, handletextpad=1.2, fontsize=plt.rcParams["font.size"] * 0.95)
fig.subplots_adjust(left=0.185, right=0.985, top=0.97, bottom=0.255)
save(fig, "Figure10", (7833, 3558))

# ---------------- Figure 11 ----------------
EIGHT = ["DecisionTree", "ExtraTrees", "HistGradientBoosting", "KNN", "LightGBM", "RandomForest", "SVM", "XGBoost"]
fig, ax = plt.subplots(figsize=(8533 / DPI, 3782 / DPI))
w = 0.26; x = np.arange(len(EIGHT))
for j, arm in enumerate(ARMS):
    vals = [D[arm][m][0] for m in EIGHT]
    ax.bar(x + (j - 1) * w, vals, w, color=C[arm], edgecolor=EDGE, lw=0.5, label=NAME[arm])
lo = 84.0; ax.set_ylim(lo, 97.4); ax.set_xticks(x); ax.set_xticklabels([SHORT.get(m, m) for m in EIGHT])
ax.set_ylabel("Test accuracy (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, handlelength=2.2, columnspacing=2.4)
fig.text(0.085, 0.045, f"axis starts at {lo:.1f}, not at 0", color="#444444", fontsize=plt.rcParams["font.size"] * 0.95)
fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.22)
save(fig, "Figure11", (8533, 3782))

# ---------------- Figure 12 ----------------
fig, ax = plt.subplots(figsize=(8533 / DPI, 4610 / DPI))
data = [[v[0] for v in D[a].values()] for a in ARMS]
bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.42, patch_artist=True, whis=1.5, showfliers=True,
                medianprops=dict(color=EDGE, lw=0.9), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                flierprops=dict(marker="o", ms=3.2, mfc="white", mec="#333333", mew=0.6))
for patch, arm in zip(bp["boxes"], ARMS): patch.set_facecolor(C[arm]); patch.set_edgecolor(EDGE); patch.set_linewidth(0.7)
for i, arm in enumerate(ARMS, 1):
    vals = np.array([v[0] for v in D[arm].values()]); names = list(D[arm].keys())
    q1, q3 = np.percentile(vals, [25, 75]); iqr = q3 - q1
    ax.text(i, 97.55, f"IQR {iqr:.2f}", ha="center", color="#444444", fontsize=plt.rcParams["font.size"] * 0.95)
    for n, v in zip(names, vals):
        if v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr:
            ax.text(i + (0.27 if i < 3 else -0.27), v, f"{SHORT.get(n, n)} {v:.2f}", va="center", ha="left" if i < 3 else "right", color="#333333", fontsize=plt.rcParams["font.size"] * 0.85)
lo = 84.0; ax.set_ylim(lo, 98.2); ax.set_yticks([85, 90, 95]); ax.set_xticks([1, 2, 3]); ax.set_xticklabels([NAME[a] for a in ARMS])
ax.set_ylabel("Accuracy across the sixteen classifiers (%)")
fig.text(0.07, 0.03, f"axis starts at {lo:.1f}, not at 0", color="#444444", fontsize=plt.rcParams["font.size"] * 0.95)
fig.subplots_adjust(left=0.07, right=0.985, top=0.97, bottom=0.18)
save(fig, "Figure12", (8533, 4610))
print("done")
