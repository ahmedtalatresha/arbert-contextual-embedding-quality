import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
OUT = '/downloads/figures_final/'
COL = {'tfidf': '#56B4E9', 'frozen': '#E69F00', 'finetuned': '#0072B2'}
NAME = {'tfidf': 'TF-IDF', 'frozen': 'frozen ARBERT', 'finetuned': 'fine-tuned ARBERT'}
rows = list(csv.DictReader(open(OUT + 'all_results_full_corpus.csv')))
for r in rows:
    r['accuracy'] = float(r['accuracy']); r['macro_f1'] = float(r['macro_f1'])


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT + name + '.' + ext, dpi=1200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


# ---------------- Figure 8: ranked accuracy, all 48, with legend
srt = sorted(rows, key=lambda r: r['accuracy'])
fig, ax = plt.subplots(figsize=(7.0, 12.6))
ys = np.arange(len(srt))
ax.barh(ys, [r['accuracy'] * 100 for r in srt], color=[COL[r['representation']] for r in srt],
        edgecolor='black', linewidth=0.4, height=0.72)
for y, r in zip(ys, srt):
    ax.text(r['accuracy'] * 100 + 0.25, y, '%.2f' % (r['accuracy'] * 100), va='center', fontsize=5.6)
ax.set_yticks(ys)
ax.set_yticklabels([NAME[r['representation']] + ' + ' + r['classifier'] for r in srt], fontsize=5.8)
ax.set_xlabel('Test accuracy (%)')
ax.set_xlim(0, 104)
ax.legend(handles=[Patch(facecolor=COL[k], edgecolor='black', label=NAME[k]) for k in ('tfidf', 'frozen', 'finetuned')],
          frameon=False, fontsize=8, loc='lower right')
ax.grid(axis='x', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure08_ranked_accuracy')

# ---------------- Figure 11: top five per representation, names on the axis
fig, ax = plt.subplots(figsize=(7.4, 3.6))
width = 0.26
labels = []
for j, rep in enumerate(('tfidf', 'frozen', 'finetuned')):
    top = sorted([r for r in rows if r['representation'] == rep], key=lambda r: -r['accuracy'])[:5]
    xs = np.arange(len(top)) + (j - 1) * width
    ax.bar(xs, [r['accuracy'] * 100 for r in top], width, color=COL[rep], edgecolor='black',
           linewidth=0.4, label=NAME[rep])
    for x, r in zip(xs, top):
        ax.annotate('%.2f' % (r['accuracy'] * 100), (x, r['accuracy'] * 100), textcoords='offset points',
                    xytext=(0, 1.5), ha='center', va='bottom', fontsize=5.4, rotation=90)
    for k, r in enumerate(top):
        labels.append((np.arange(len(top))[k] + (j - 1) * width, r['classifier']))
ax.set_xticks([p for p, _ in labels])
ax.set_xticklabels([n for _, n in labels], rotation=90, fontsize=6, fontweight='bold')
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(0, 112)
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=8)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure11_top5_by_representation')
