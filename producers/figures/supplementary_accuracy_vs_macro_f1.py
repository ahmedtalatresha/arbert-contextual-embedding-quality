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
SUPP = OUT + 'supplementary/'
import os
os.makedirs(SUPP, exist_ok=True)

rows = list(csv.DictReader(open(OUT + 'all_results_full_corpus.csv')))
for r in rows:
    r['accuracy'] = float(r['accuracy']); r['macro_f1'] = float(r['macro_f1'])
    r['sd'] = float(r['sd']); r['seeds'] = int(r['seeds'])


def save(fig, name):
    fig.savefig(SUPP + name + '.png', dpi=1200, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(SUPP + name + '.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', name)


def pretty(r):
    return LBL[r['representation']] + ' + ' + r['classifier']


# Unnumbered supplementary plot: accuracy versus macro-F1 ---------------------------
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
save(fig, 'accuracy_vs_macro_f1')
