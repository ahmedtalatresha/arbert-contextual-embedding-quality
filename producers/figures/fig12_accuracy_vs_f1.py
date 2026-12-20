import csv, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
                     'axes.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
COL = {'tfidf': '#56B4E9', 'frozen': '#E69F00', 'finetuned': '#0072B2'}
LBL = {'tfidf': 'TF-IDF', 'frozen': 'frozen ARBERT', 'finetuned': 'fine-tuned ARBERT'}
OUT = '/downloads/figures_final/'

rows = list(csv.DictReader(open(OUT + 'all_results_full_corpus.csv')))
for r in rows:
    r['accuracy'] = float(r['accuracy']); r['macro_f1'] = float(r['macro_f1'])
    r['sd'] = float(r['sd']); r['seeds'] = int(r['seeds'])


def save(fig, name):
    fig.savefig(OUT + name + '.png', dpi=1200, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT + name + '.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', name)


def pretty(r):
    return LBL[r['representation']] + ' + ' + r['classifier']


# ---- Figure 12: the accuracy to macro-F1 gap, one row per configuration ---------------------------
srt = sorted(rows, key=lambda r: r['accuracy'] - r['macro_f1'])
fig, ax = plt.subplots(figsize=(6.6, 9.6))
ys = np.arange(len(srt))
gaps = [(r['accuracy'] - r['macro_f1']) * 100 for r in srt]
ax.barh(ys, gaps, color=[COL[r['representation']] for r in srt], edgecolor='black', linewidth=0.4, height=0.72)
for y, g, r in zip(ys, gaps, srt):
    ax.text(g + 0.12, y, '%.2f' % g, va='center', fontsize=5.4)
ax.set_yticks(ys)
ax.set_yticklabels([pretty(r) for r in srt], fontsize=6.0, fontweight='bold')
ax.set_xlabel('Accuracy minus macro-F1 (percentage points)')
ax.set_xlim(0, max(gaps) * 1.18)
ax.grid(axis='x', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, facecolor=COL[k], edgecolor='black', linewidth=0.4) for k in ('tfidf', 'frozen', 'finetuned')]
ax.legend(h, [LBL[k] for k in ('tfidf', 'frozen', 'finetuned')], frameon=False, fontsize=7,
          loc='lower right', title='Embedding source', title_fontsize=7)
save(fig, 'figure12_accuracy_vs_f1')

# ---- Figure 13: distribution per representation, broken axis, outliers kept and named --------------
fig, (ax_hi, ax_lo) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True,
                                   gridspec_kw=dict(height_ratios=[3.0, 1.0], hspace=0.08))
REPS = [('tfidf', 'TF-IDF'), ('frozen', 'frozen ARBERT'), ('finetuned', 'fine-tuned ARBERT')]
data = [[r['accuracy'] * 100 for r in rows if r['representation'] == rep] for rep, _ in REPS]
OUTLIERS = [(1, 'TF-IDF + ElasticNet', 18.74), (1, 'TF-IDF + KNN', 33.46), (2, 'frozen ARBERT + ElasticNet', 69.27),
            (2, 'frozen ARBERT + DecisionTree', 84.74), (1, 'TF-IDF + DecisionTree', 87.43),
            (3, 'fine-tuned ARBERT + ElasticNet', 94.12)]
for ax, ylim, label in ((ax_hi, (93.9, 97.6), 'high'), (ax_lo, (10.0, 90.0), 'low')):
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color='black', linewidth=0.9),
                    whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6))
    for patch, (rep, _) in zip(bp['boxes'], REPS):
        patch.set_facecolor(COL[rep]); patch.set_alpha(0.8); patch.set_edgecolor('black'); patch.set_linewidth(0.6)
    ax.set_ylim(*ylim)
    ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
for x, name, val in OUTLIERS:
    ax = ax_hi if val >= 94.0 else ax_lo
    ax.scatter(x, val, s=22, color='0.35', zorder=3, edgecolor='black', linewidth=0.4)
    ax.annotate('%.2f' % val, (x, val), textcoords='offset points', xytext=(6, 0),
                fontsize=6.5, va='center')
ax_lo.annotate('axis broken', xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0.5, 0.02), textcoords='axes fraction', ha='center', va='bottom', fontsize=6.5)
# break marks on the shared spine
for axx, ypos in ((ax_hi, 0.0), (ax_lo, 1.0)):
    axx.plot((-0.015, 0.015), (ypos - 0.012, ypos + 0.012), transform=axx.transAxes, color='black', clip_on=False, linewidth=0.9)
    axx.plot((0.985, 1.015), (ypos - 0.012, ypos + 0.012), transform=axx.transAxes, color='black', clip_on=False, linewidth=0.9)
ax_lo.set_xticks(range(1, 4)); ax_lo.set_xticklabels([lbl for _, lbl in REPS], fontweight='bold', fontsize=8)
fig.supylabel('Test accuracy (%)', fontsize=9, x=0.02)
for ax in (ax_hi, ax_lo):
    ax.spines['bottom'].set_linewidth(0.8)
ax_hi.spines['bottom'].set_visible(False)
ax_hi.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
ax_lo.spines['top'].set_visible(True)
save(fig, 'figure13_accuracy_distribution')
print('done')
