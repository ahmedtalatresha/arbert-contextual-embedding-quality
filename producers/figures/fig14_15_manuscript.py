"""Producer for manuscript Figures 14 and 15 (bootstrap intervals).
Usage: python fig14_15_manuscript.py <bootstrap.csv> <outdir> <submitted|revised>
The CSV has columns key, accuracy, ci_low, ci_high (proportions), keys as in bootstrap_available_configs.csv.
'submitted' draws the v73 selection (Euclidean KNN, fine-tuned elastic-net regression);
'revised' draws the cosine KNN and the fine-tuned elastic-net logistic regression."""
import sys, csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = {r["key"]: r for r in csv.DictReader(open(sys.argv[1]))}
OUT, MODE = sys.argv[2], sys.argv[3]
C = {"tfidf": "#7fb3d5", "frozen": "#f5b041", "finetuned": "#2e9e8f"}
NAME = {"tfidf": "TF-IDF", "frozen": "Frozen ARBERT", "finetuned": "Fine-tuned ARBERT"}
DOT, RED, DPI = "#1f3763", "#b03a2e", 1200
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
KNN = "KNN_euclidean_standardised" if MODE == "submitted" else "KNN_cosine_l2"
KNN_LABEL = "KNN (euclidean)" if MODE == "submitted" else "KNN (cosine)"
CLASSICAL = [("SVM", "SVM"), ("ElasticNet_logistic", "ElasticNet (logistic)"), ("LGBM", "LightGBM"),
             ("HistGradientBoosting", "HistGradientBoosting"), ("XGB", "XGB"), ("ExtraTrees", "ExtraTrees"),
             ("RandomForest", "RandomForest"), ("DecisionTree", "DecisionTree"), (KNN, KNN_LABEL)]
def get(k):
    r = rows[k]; return 100 * float(r["accuracy"]), 100 * float(r["ci_low"]), 100 * float(r["ci_high"])
groups = []
for arm, pref in [("tfidf", "tfidf|"), ("frozen", "frozen|masked|")]:
    g = [(lab,) + get(pref + k) for k, lab in CLASSICAL]
    groups.append((arm, sorted(g, key=lambda t: -t[1])))
en = "ElasticNet" if MODE == "submitted" else "ElasticNet_logistic"
ft = []
for fam, lab in [("SVM", "SVM"), (en, "ElasticNet")]:
    fam_rows = [(f"{lab}, seed {s}",) + get(f"finetuned|{fam}|seed{s}") for s in ("42", "7", "2024")]
    ft += sorted(fam_rows, key=lambda t: -t[1])
if MODE != "submitted":
    # the revised manuscript reports the cosine KNN in all three arms, so the fine-tuned panel carries
    # its three seeds beside the SVM and the elastic-net logistic member (27 configurations in all)
    ft += sorted([(f"KNN (cosine), seed {s}",) + get(f"finetuned|KNN_cosine_l2|seed{s}")
                  for s in ("42", "7", "2024")], key=lambda t: -t[1])
groups.append(("finetuned", ft))

def draw(name, size, xlim, xticks, label_ci):
    fig, ax = plt.subplots(figsize=(size[0] / DPI, size[1] / DPI))
    y = 0; ticks = []; labs = []
    for arm, g in groups:
        ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]) * 0.1, -y + 0.55, NAME[arm], fontweight="bold", color="#333333",
                va="bottom", ha="left", transform=ax.transData)
        for lab, a, lo, hi in g:
            yy = -y
            if a >= xlim[0]:
                ax.plot([max(lo, xlim[0]), hi], [yy, yy], color=C[arm], lw=2.0, solid_capstyle="butt", zorder=2)
                ax.plot(a, yy, "o", color=DOT, ms=4.0, zorder=3)
                txt = f"{a:.2f} [{lo:.2f}, {hi:.2f}]" if label_ci else f"{a:.2f}"
                ax.text(hi + 0.012 * (xlim[1] - xlim[0]), yy, txt, va="center")
            else:
                ax.annotate("", xy=(xlim[0], yy), xytext=(xlim[0] + 0.012 * (xlim[1] - xlim[0]), yy),
                            arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.6, mutation_scale=4))
                txt = f"{a:.2f} [{lo:.2f}, {hi:.2f}]" + (", off scale" if label_ci else "")
                ax.text(xlim[0] + 0.018 * (xlim[1] - xlim[0]), yy, txt, va="center", color=RED)
            ticks.append(yy); labs.append(lab); y += 1
        y += 1.2
    ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_xlim(*xlim); ax.set_xticks(xticks)
    ax.set_ylim(-y + 1.6, 1.25)
    ax.set_xlabel("Test accuracy (%) with the 95 per cent bootstrap interval")
    fig.subplots_adjust(left=0.18, right=0.985, top=0.985, bottom=0.07)
    fig.set_size_inches(size[0] / DPI, size[1] / DPI); fig.savefig(f"{OUT}/{name}.png", dpi=DPI); plt.close(fig)

draw("Figure14", (8533, 7032), (92, 97.6), [92, 93, 94, 95, 96, 97], False)
draw("Figure15", (8533, 6829), (84, 99.8), [84, 86, 88, 90, 92, 94, 96, 98], True)
print("done")
