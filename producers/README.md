# Producers for every figure and table in the manuscript

The scripts that draw the figures and build the tables, and the inputs that exist nowhere else.
Everything here was run on 20 December 2026 against the files in `tables/` and reproduces the numbers
printed in the paper.

- `figures/` one script per figure, or one script per group of figures that share a drawing function.
- `tables/build_tables.py` builds Tables 5 to 11. It reads `results/all_results_full_corpus.csv` from
  the repository and the inputs beside it: `word2vec_table.csv` (the two Word2Vec representations),
  `bootstrap_available_configs.csv` (the variant rows behind the better-variant column) and the three
  `fit_*.npz` files, which hold the stored per-document predictions of the winning configuration of
  each representation and are what Table 11 is derived from.
- Run it as `python3 tables/build_tables.py out/`. The output is byte-identical to the committed CSVs
  in `results/tables/`.

Each figure script writes to `/downloads/figures_final/` or `/downloads/figures_17_18/`; change the
`OUT` constant at the top to write elsewhere.

## Figures

| Figure | Script here | Notes |
| --- | --- | --- |
| 1 Architecture | `figures/fig01_architecture.py` | schematic, drawn directly |
| 2 Documents per class | none needed | already in the repo: `corpus-deduplicated-105526/eda/eda-on-the-deduplicated-corpus.ipynb`, cell 3, `save(fig, "figure02_documents_per_class")` |
| 3, 4 Length figures | none needed | same notebook, cells 4 and 5 |
| 5 Preprocessing illustration | **no producer** | see Gaps |
| 6, 7 Schematics | `figures/fig06_fig07_schematics.py` | |
| 8 Ranked accuracy, 48 bars | `figures/fig08_ranked_accuracy.py` | this is today's horizontal redraw, 24 short labels, 6 pt effective |
| 9, 10, 14 Mean metrics, best/mean/weakest, profile | `figures/fig09_10_14_mean_and_profile.py` | verified: regenerating gives byte-identical dimensions to the committed PNGs |
| 11 Top five per representation | `figures/fig11_top5_by_representation.py` | verified the same way |
| 12 Accuracy minus macro-F1 | `figures/fig12_accuracy_vs_f1.py` | |
| 13 Accuracy distribution | `figures/fig13_accuracy_distribution.py` | includes the removal of the stray "axis broken" annotation |
| 15, 16 Intervals and forest plot | `figures/fig15_16_intervals.py` | twenty-four estimates: 9 + 9 classical, 6 fine-tuned (three seeds each) |
| 17, 18 Confusion matrices and ROC | `figures/fig17_18_confusion_and_roc.py` | |
| 19 Projection | none needed | already in the repo: `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 writes `figure_projection_2d`, committed as `figures/figure19.png`; cells 6 and 7 compute the probe accuracies and the silhouette and Davies-Bouldin values. It cannot be re-run from the published data until the truncated frozen embedding file is re-uploaded; `figures/README.md` says so |

Two cautions. `fig09_10_14_mean_and_profile.py` also contains the notebook-era versions of figures 8,
12 and 13, which are superseded: do not let it overwrite those three. `fig11_top5_by_representation.py`
likewise still writes an old figure 8 at the end; the figure 8 to ship is the one from
`fig08_ranked_accuracy.py`.

## Tables

`tables/build_tables.py` builds Tables 5 to 11 from `all_results_full_corpus.csv`,
`word2vec_table.csv`, `bootstrap_available_configs.csv` and the three `fit_*.npz` prediction files,
all of which are copied in beside it except the first, which is read from `results/`.

Run: `python3 build_tables.py out/`

Verification against the manuscript, cell for cell:

| Table | Rows built | Rows in the paper | Differences |
| --- | --- | --- | --- |
| 5 TF-IDF, sixteen classifiers | 16 | 16 | none in any value; three rows with equal accuracy print in a different order |
| 6 Frozen, sixteen | 16 | 16 | none |
| 7 Fine-tuned, sixteen | 16 | 16 | none |
| 8 Representation summary | 6 | 6 | none |
| 9 Accuracy across representations | 8 | 8 | none |
| 10 Frozen against fine-tuned with gains | 16 | 16 | none |
| 11 Per-class precision, recall, F1, support, macro AUC | 15 | 15 | none |

Table 11 is derived here for the first time: per-class precision, recall and F1 come from the stored
per-document predictions in `fit_*.npz` through `sklearn.metrics.precision_recall_fscore_support`, and
the macro AUC from the stored class probabilities. All forty-five metric cells, the five supports and
the three macro AUCs match the paper.

## Differences between the earlier table files and the paper

These are the corrections made in the commit that added this directory:

- `results/tables/table05_tfidf_classical.csv` had nine rows and no neural ones. It now holds the
  paper's sixteen rows in the paper's order. The file keeps its name, so the pointer in `results/`
  stays valid; the name is historical, the content is the whole table.
- `results/tables/table07_finetuned_sixteen.csv` had no header row. It has one.
- `results/tables/table08_representation_summary.csv` was missing the two Word2Vec rows and the
  "Mean Acc. (better variant)" column, and its header said "Mea macro-F1".
- `results/tables/table09_accuracy_across_representations.csv` had nine rows including ElasticNet;
  the paper's Table 9 prints eight and leaves ElasticNet out.
- `results/tables/table10_frozen_vs_finetuned.csv` had sixteen classifier rows including ElasticNet;
  the paper's Table 10 prints fifteen and leaves ElasticNet out, while its Mean (16) row still includes it.
- `results/tables/table06_frozen_sixteen.csv` printed GRU before BiLSTM on their tie at 0.9618 and
  0.9513. It now prints BiLSTM first, as the manuscript does; `TIE_ORDER` in the script keeps it that way.
- `results/tables/table11_per_class.csv` is new; it had no file before.

## Gaps

- Figure 5, the before-and-after preprocessing illustration, has no producer anywhere: not in the
  repository, not in the Kaggle package, not in the working directory the other figures came from. It is
  an image, not a plot. It has no producer and will not get one: it is an illustration assembled from
  preprocessing output rather than a plot of data, so there is no script to regenerate it.
