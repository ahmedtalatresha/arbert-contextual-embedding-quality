#!/usr/bin/env python3
"""Draw paper Figure 11 from the eight shared classical-classifier rows in Table 14."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results' / 'tables' / 'table14_accuracy_across_representations.csv'
OUT = ROOT / 'figures'
COLORS = ['#56B4E9', '#E69F00', '#0072B2']
FIELDS = [('TF-IDF', 'TF-IDF'), ('Frozen ARBERT', 'Frozen ARBERT'),
          ('Fine-tuned ARBERT', 'Fine-tuned ARBERT')]
with SOURCE.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
if len(rows) != 8:
    raise ValueError('Figure 11 requires the eight common classifiers from Table 14; got %d rows' % len(rows))
labels = [r['Model'] for r in rows]
values = np.array([[float(r[key]) * 100 for key, _ in FIELDS] for r in rows])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(9.2, 4.6))
x = np.arange(len(labels)); width = 0.24
for j, ((key, label), color) in enumerate(zip(FIELDS, COLORS)):
    bars=ax.bar(x + (j-1)*width, values[:, j], width, label=label,
                color=color, edgecolor='black', linewidth=0.45)
ax.set_ylabel('Test accuracy (%)')
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha='right', fontsize=7.4)
ax.set_ylim(0, 105)
ax.grid(axis='y', linewidth=0.4, alpha=0.4); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=8)
for spine in ('top','right'): ax.spines[spine].set_visible(False)
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(OUT / ('figure11_common_classifiers.' + ext), dpi=1200 if ext=='png' else None,
                bbox_inches='tight')
plt.close(fig)
print('wrote Figure 11 from Table 14')
