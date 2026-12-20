import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
OUT = '/downloads/figures_final/'
BLUE, ORANGE, GREEN, GREY = '#0072B2', '#E69F00', '#009E73', '#4D4D4D'


def box(ax, x, y, w, h, text, fc='white', ec='black', fs=9, bold=False, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', wrap=True)


def arrow(ax, x1, y1, x2, y2, color=GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11,
                                 linewidth=1.0, color=color, shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(OUT + name + '.png', dpi=1200, bbox_inches='tight', pad_inches=0.03)
    fig.savefig(OUT + name + '.pdf', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('wrote', name)


# ---------------- Figure 6: stratified partitioning ----------------
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

box(ax, 0.24, 0.80, 0.52, 0.14, 'Deduplicated corpus\n105,526 documents, five classes', fc='#EAF1F8', fs=9.5, bold=True)
for x in (0.44, 0.50, 0.56):
    arrow(ax, 0.50, 0.80, x, 0.62)

box(ax, 0.02, 0.40, 0.30, 0.22, 'Training split\n70 per cent\n73,868 documents', fc='white', fs=9)
box(ax, 0.35, 0.40, 0.30, 0.22, 'Validation split\n15 per cent\n15,829 documents', fc=ORANGE + '33', fs=9)
box(ax, 0.68, 0.40, 0.30, 0.22, 'Test split\n15 per cent\n15,829 documents', fc='white', fs=9)

box(ax, 0.02, 0.08, 0.30, 0.18, 'all fitting of\nclassifiers and encoders', fc='white', ec=GREY, fs=8.5)
box(ax, 0.35, 0.08, 0.30, 0.18, 'validation-based\ncheckpoint selection', fc='white', ec=ORANGE, fs=8.5, bold=True)
box(ax, 0.68, 0.08, 0.30, 0.18, 'one evaluation per\nconfiguration', fc='white', ec=GREY, fs=8.5)

for x in (0.17, 0.50, 0.83):
    arrow(ax, x, 0.40, x, 0.26)
ax.set_ylim(0, 1.06)
ax.text(0.5, 1.02, 'Stratified partitioning of the corpus', ha='center', fontsize=10, fontweight='bold')
save(fig, 'figure06_stratified_partitioning')

# ---------------- Figure 7: the three feature-extraction pipelines ----------------
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.set_xlim(0, 1); ax.set_ylim(0, 1.07); ax.axis('off')

COLS = [(0.01, 'TF-IDF', BLUE), (0.345, 'frozen ARBERT', ORANGE), (0.68, 'fine-tuned ARBERT', GREEN)]
W = 0.31
for x0, title, colour in COLS:
    box(ax, x0, 0.885, W, 0.085, title, fc=colour, ec='black', fs=10, bold=True)
    ax.texts[-1].set_color('white')

steps = [
    ('raw text', 'raw text', 'raw text'),
    ('TF-IDF vectoriser fitted\non the training split', 'ARBERT encoder,\nweights held frozen',
     'ARBERT encoder fine-tuned\non the training split'),
    ('sparse TF-IDF vector', 'pooled contextual vector', 'pooled contextual vector'),
    ('classifier', 'classifier', 'classifier'),
]
heights = [0.10, 0.155, 0.115, 0.10]
tops = [0.72, 0.50, 0.32, 0.14]
for i, texts in enumerate(steps):
    for (x0, title, colour), text in zip(COLS, texts):
        fc = 'white'
        if i == 1 and title.startswith('frozen'):
            fc = '#FDF2DE'
        if i == 1 and title.startswith('fine-tuned'):
            fc = '#E4F3EC'
        if i == 1 and title.startswith('TF-IDF'):
            fc = '#E8F2FA'
        box(ax, x0 + 0.02, tops[i], W - 0.04, heights[i], text, fc=fc, fs=8.5)
        if i > 0:
            arrow(ax, x0 + W / 2, tops[i - 1], x0 + W / 2, tops[i] + heights[i])

ax.text(0.5, 0.02, 'all three pipelines feed the same sixteen classifiers; they differ in the representation the classifier receives',
        ha='center', fontsize=7.5, color='0.25')
ax.text(0.5, 1.03, 'The three feature-extraction pipelines', ha='center', fontsize=10, fontweight='bold')
save(fig, 'figure07_three_pipelines')
print('done')
