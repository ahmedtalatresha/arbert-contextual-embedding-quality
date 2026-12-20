import csv, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
                     'axes.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
OKABE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9']
REPS = [('tfidf', 'TF-IDF'), ('frozen', 'frozen ARBERT'), ('finetuned', 'fine-tuned ARBERT')]
COL = {'tfidf': '#56B4E9', 'frozen': '#E69F00', 'finetuned': '#0072B2'}
OUT = '/downloads/figures_final/'

rows = list(csv.DictReader(open(OUT + 'all_results_full_corpus.csv')))
for r in rows:
    r['accuracy'] = float(r['accuracy']); r['sd'] = float(r['sd'])
    r['macro_f1'] = float(r['macro_f1']); r['sd_f1'] = float(r['sd_f1'])
    r['seeds'] = int(r['seeds'])


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT + name + '.' + ext, dpi=1200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def pretty(rep, clf):
    label = {'tfidf': 'TF-IDF', 'frozen': 'frozen ARBERT', 'finetuned': 'fine-tuned ARBERT'}[rep]
    return label + ' + ' + clf


# Figure 8: ranked accuracy, all 47 combinations
srt = sorted(rows, key=lambda r: r['accuracy'])
fig, ax = plt.subplots(figsize=(7.0, 12.6))
ys = np.arange(len(srt))
ax.barh(ys, [r['accuracy'] * 100 for r in srt], color=[COL[r['representation']] for r in srt],
        edgecolor='black', linewidth=0.4, height=0.72)
for y, r in zip(ys, srt):
    ax.text(r['accuracy'] * 100 + 0.25, y, '%.2f' % (r['accuracy'] * 100), va='center', fontsize=5.6)
ax.set_yticks(ys)
ax.set_yticklabels([pretty(r['representation'], r['classifier']) for r in srt], fontsize=6.2, fontweight='bold')
ax.set_xlabel('Test accuracy (%)')
ax.set_xlim(0, 102)
ax.grid(axis='x', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure08_ranked_accuracy')

# Figure 9: mean of the metrics per representation (accuracy and macro-F1 available here)
fig, ax = plt.subplots(figsize=(6.0, 3.2))
metrics = [('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1')]
w = 0.36
xs = np.arange(len(REPS))
for j, (key, label) in enumerate(metrics):
    means = [statistics.mean([r[key] for r in rows if r['representation'] == rep and r['family'] == 'neural']) * 100 for rep, _ in REPS]
    sds = [statistics.pstdev([r[key] for r in rows if r['representation'] == rep and r['family'] == 'neural']) * 100 for rep, _ in REPS]
    ax.bar(xs + (j - 0.5) * w, means, w, yerr=sds, capsize=3, label=label,
           color=['#0072B2', '#E69F00'][j], edgecolor='black', linewidth=0.5,
           error_kw=dict(linewidth=0.6, capthick=0.6))
    for x, m in zip(xs, means):
        ax.text(x + (j - 0.5) * w, m + sds[x] + 1.2, '%.2f' % m, ha='center', fontsize=6.5)
ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in REPS], fontweight='bold')
ax.set_ylabel('Mean over the seven neural classifiers (%)'); ax.set_ylim(0, 108)
ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.14))
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure09_mean_metrics')

# Figure 10: best, neural mean and worst accuracy per representation
fig, ax = plt.subplots(figsize=(6.4, 3.2))
width = 0.25
kinds = [('best', 'Best classifier', 1.0), ('nn_mean', 'Mean of the seven neural classifiers', 0.62),
         ('worst', 'Weakest classifier', 0.34)]
xs = np.arange(len(REPS))
for j, (kind, label, alpha) in enumerate(kinds):
    vals = []
    for rep, _ in REPS:
        sub = [r['accuracy'] for r in rows if r['representation'] == rep]
        nn = [r['accuracy'] for r in rows if r['representation'] == rep and r['family'] == 'neural']
        vals.append((max(sub) if kind == 'best' else min(sub) if kind == 'worst' else statistics.mean(nn)) * 100)
    ax.bar(xs + (j - 1) * width, vals, width, label=label, color=['#0072B2', '#E69F00', '#56B4E9'][j],
           edgecolor='black', linewidth=0.4)
    for x, v in zip(xs, vals):
        ax.text(x + (j - 1) * width, v + 0.6, '%.2f' % v, ha='center', fontsize=6)
ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in REPS], fontweight='bold')
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15))
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
save(fig, 'figure10_mean_accuracy')

# Figure 11: top five per representation
fig, ax = plt.subplots(figsize=(7.4, 3.0))
width = 0.26
for j, (rep, label) in enumerate(REPS):
    top = sorted([r for r in rows if r['representation'] == rep], key=lambda r: -r['accuracy'])[:5]
    xs = np.arange(len(top)) + (j - 1) * width
    ax.bar(xs, [r['accuracy'] * 100 for r in top], width, color=COL[rep], edgecolor='black',
           linewidth=0.4, label=label)
    for x, r in zip(xs, top):
        ax.text(x, 1.0, r['classifier'], rotation=90, ha='center', va='bottom', fontsize=5.6,
                color='white', fontweight='bold')
        ax.annotate('%.2f' % (r['accuracy'] * 100), (x, r['accuracy'] * 100), textcoords='offset points',
                    xytext=(0, 1.5), ha='center', va='bottom', fontsize=5)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(['1st', '2nd', '3rd', '4th', '5th'], fontweight='bold')
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(0, 108)
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.30), fontsize=7)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure11_top5_by_representation')

# Figure 12: accuracy versus macro-F1
fig, ax = plt.subplots(figsize=(4.6, 4.0))
for rep, label in REPS:
    sub = [r for r in rows if r['representation'] == rep]
    ax.scatter([r['accuracy'] * 100 for r in sub], [r['macro_f1'] * 100 for r in sub], s=18,
               color=COL[rep], edgecolor='black', linewidth=0.3, label=label)
ax.set_xlabel('Test accuracy (%)'); ax.set_ylabel('Macro-F1 (%)')
ax.legend(frameon=False, fontsize=7)
ax.grid(linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure12_accuracy_vs_f1')

# Figure 13: accuracy distribution by representation
fig, ax = plt.subplots(figsize=(5.6, 3.2))
data = [[r['accuracy'] * 100 for r in rows if r['representation'] == rep] for rep, _ in REPS]
bp = ax.boxplot(data, labels=[lbl for _, lbl in REPS], patch_artist=True, widths=0.5,
                flierprops=dict(marker='o', markersize=3, markerfacecolor='0.4', markeredgewidth=0))
for patch, (rep, _) in zip(bp['boxes'], REPS):
    patch.set_facecolor(COL[rep]); patch.set_alpha(0.75); patch.set_edgecolor('black'); patch.set_linewidth(0.6)
for med in bp['medians']:
    med.set_color('black'); med.set_linewidth(0.9)
ax.set_ylabel('Test accuracy (%)')
ax.tick_params(axis='x', labelsize=7.5)
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure13_accuracy_distribution')

# Figure 14: metric profile of the best classifier overall
best = max(rows, key=lambda r: r['accuracy'])
fig, ax = plt.subplots(figsize=(4.4, 3.0))
vals = [best['accuracy'] * 100, best['macro_f1'] * 100]
ax.bar(['Accuracy', 'Macro-F1'], vals, 0.5, color=['#0072B2', '#E69F00'], edgecolor='black', linewidth=0.5)
for x, v in enumerate(vals):
    ax.text(x, v + 0.3, '%.2f' % v, ha='center', fontsize=8)
ax.set_ylim(0, 108); ax.set_ylabel('Score (%)')
ax.set_title(pretty(best['representation'], best['classifier']), fontweight='bold')
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
save(fig, 'figure14_best_classifier_profile')
print('done')
