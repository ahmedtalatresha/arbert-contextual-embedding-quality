# Producers for the current manuscript

This file maps the producer scripts and committed result files to the v61 figure and table numbers. `build_tables.py` generates Tables 8–10 and 13–17. Table 11 is the AraBERT v2 CSV in `arabert-v2-arm/`; Table 12 is explicitly partial; Table 18 is the committed McNemar CSV.

Run the table producer with `python3 producers/tables/build_tables.py OUT_DIR`. It reads the source results and saved predictions in the repository. It requires NumPy and scikit-learn. The TF-IDF and frozen ElasticNet cells use the committed logistic-variant metrics; the fine-tuned bank uses its three-seed regression result. Table 16 is calculated from all 48 selected rows and sorted by the displayed accuracy-minus-macro-F1 gap.

## Figures

| Figure | Producer or source | Notes |
| --- | --- | --- |
| 1 | `figures/fig01_architecture.py` | Architecture schematic. |
| 2–4 | `corpus-deduplicated-105526/eda/eda-on-the-deduplicated-corpus.ipynb` | Corpus counts and document-length distributions. |
| 5 | None | Preprocessing illustration; no plot producer. |
| 6–7 | `figures/fig06_fig07_schematics.py` | Corpus partition and feature-extraction schematics. |
| 8 | `figures/fig08_ranked_accuracy.py` | 48 configurations ranked by accuracy. |
| 9–10, 13 | `figures/fig09_10_13_mean_and_profile.py` | Neural metric means, best/mean/weakest accuracy, and best-configuration profile. |
| 11 | `figures/fig11_common_classifiers.py` | Built from the eight rows in paper Table 14. |
| 12 | `figures/fig12_accuracy_distribution.py` | Broken-axis distribution with named outliers; no stale duplicate implementation remains. |
| 14–15 | `figures/fig14_15_intervals.py` | Per-configuration accuracy intervals and forest plot for 24 configurations, from the committed bootstrap CSV. |
| 16–17 | `figures/fig16_17_confusion_and_roc.py` and `statistical-analysis/` | Confusion matrices and one-versus-rest ROC curves from the committed prediction arrays. |
| 18 | `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 | Projection saved as `figures/manuscript/Figure18.png`. The source notebook needs the full frozen embedding file to rerun. |

The former top-five-by-representation chart and accuracy-versus-macro-F1 scatter have no matching figure in the current paper. Their renders were removed from `figures/`; their scripts still write to `/downloads/figures_final/supplementary/`. The duplicate old renderers for Figures 8, 12 and 13 were removed from the grouped scripts.

## Tables

| Paper table | Producer or source | Output |
| --- | --- | --- |
| 8–10 | `tables/build_tables.py` | Sixteen-row banks for TF-IDF, frozen ARBERT and fine-tuned ARBERT. |
| 11 | `arabert-v2-arm/table_frozen_arabertv02_sixteen.csv` | Sixteen-row frozen AraBERT v2 table. |
| 12 | `results/metrics_classical_full.csv` | TF-IDF and frozen cosine-KNN rows are reproducible; fine-tuned cosine-KNN metrics/predictions are not committed. |
| 13 | `tables/build_tables.py` | Descriptive statistics, including the AraBERT v2 CSV. |
| 14 | `tables/build_tables.py` | The eight common classical classifiers; also the input for Figure 11. |
| 15 | `tables/build_tables.py` | Paired frozen/fine-tuned results, sorted by gain. |
| 16 | `tables/build_tables.py` | All 48 rows, sorted descending by accuracy minus macro-F1. |
| 17 | `tables/build_tables.py` | Per-class measures derived from the saved prediction arrays in `tables/fit_*.npz`. |
| 18 | `results/tables/table18_mcnemar_svm_fixed.csv` | Fixed-SVM paired tests with Holm correction. |

Tables 1–7 have no generated result-table artifact in this repository. Table 12 is partial; Table 16 is complete from committed source rows. The exact availability notes and values are in [`../results/README.md`](../results/README.md).

## Test labels

`tables/y_test.npy` is the test-set label vector, `int64` of length 15,829, and `tables/y_test.csv` holds the same values under a `label` header, one integer per line. Both are in the same document order as the `y_test` and `pred` arrays stored in `tables/fit_*.npz`, so a stored accuracy can be recomputed as `mean(y_test == pred)` without opening the archives for the labels. Computed that way the archives give the re-run figures, 95.57, 96.23 and 96.76 per cent for TF-IDF, frozen and fine-tuned ARBERT; the published accuracies in Tables 8 to 10 come from the original stored runs, whose per-document predictions are not in this tree. Class counts: 0 = 2009 (Culture), 1 = 2395 (Diverse), 2 = 2054 (Economy), 3 = 2967 (Politics), 4 = 6404 (Sports).
