import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
COL = {'tfidf': '#56B4E9', 'frozen': '#E69F00', 'finetuned': '#0072B2'}
LBL = {'tfidf': 'TF-IDF', 'frozen': 'frozen ARBERT', 'finetuned': 'fine-tuned ARBERT'}
OUT = '/downloads/figures_final/'
rows = list(csv.DictReader(open(OUT + 'all_results_full_corpus.csv')))
for r in rows: r['accuracy'] = float(r['accuracy'])
srt = sorted(rows, key=lambda r: r['accuracy'], reverse=True)
fig, ax = plt.subplots(figsize=(float(__import__('os').environ.get('FIGW','5.46')), 7.0))
ys = np.arange(len(srt))
vals = [r['accuracy'] * 100 for r in srt]
ax.barh(ys, vals, color=[COL[r['representation']] for r in srt], edgecolor='black', linewidth=0.4, height=0.72)
for y, v in zip(ys, vals):
    ax.text(v + 0.6, y, '%.2f' % v, va='center', fontsize=5.8)
ax.set_yticks(ys)
SHORT = {'tfidf': 'TF-IDF', 'frozen': 'frozen', 'finetuned': 'fine-tuned'}
ax.set_yticklabels([SHORT[r['representation']] + ' + ' + r['classifier'] for r in srt], fontsize=6.0, fontweight='bold')
ax.invert_yaxis()
ax.set_xlabel('Test accuracy (%)', fontsize=7)
ax.set_xlim(0, 108)
ax.tick_params(axis='x', labelsize=7)
ax.grid(axis='x', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, facecolor=COL[k], edgecolor='black', linewidth=0.4) for k in ('tfidf', 'frozen', 'finetuned')]
ax.legend(h, [LBL[k] for k in ('tfidf', 'frozen', 'finetuned')], frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=3, title='Embedding source', title_fontsize=7)
fig.savefig(__import__('os').environ.get('OUTPNG', OUT + 'figure08_ranked_accuracy.png'), dpi=1200, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT + 'figure08_ranked_accuracy.pdf', bbox_inches='tight', pad_inches=0.02)
plt.close(fig)
print('rows plotted:', len(srt))
for r in srt[:3] + srt[-3:]:
    print('  %-45s %.4f' % (LBL[r['representation']] + ' + ' + r['classifier'], r['accuracy']*100))
