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

`tables/y_test.npy` is the test-set label vector, `int64` of length 15,829, and `tables/y_test.csv` holds the same values under a `label` header, one integer per line. Both are in the same document order as the `y_test` and `pred` arrays stored in `tables/fit_*.npz`, so a stored accuracy can be recomputed as `mean(y_test == pred)` without opening the archives for the labels. The published runs themselves are in this directory too: `tables/predictions.json`, `tables/predictions_svm.json` and `tables/predictions_enet.json` hold the per-document predictions behind Tables 8 to 10 and Table 18, and `mean(y_test == pred)` against `y_test.npy` reproduces every stored accuracy. The `fit_*.npz` archives hold a separate re-run whose `pred` arrays give 95.57, 96.23 and 96.76 per cent rather than the published 95.63, 96.18 and 96.85. Class counts: 0 = 2009 (Culture), 1 = 2395 (Diverse), 2 = 2054 (Economy), 3 = 2967 (Politics), 4 = 6404 (Sports).

## Prediction files

`tables/predictions.json` holds the published per-document predictions for the 22 classical configurations, each with `pred` (15,829 integers), `acc`, `f1` and `secs`. Its keys are `tfidf|<classifier>` and `frozen|masked|<classifier>` for the two baseline representations, and `<seed>|masked|<classifier>` for the fine-tuned ones; those fine-tuned entries record validation and test metrics only, without predictions, because their per-document predictions are in the two files below.

`tables/predictions_svm.json` and `tables/predictions_enet.json` hold the three fine-tuned seeds, keyed `seed42`, `seed7` and `seed2024`, for SVM and for ElasticNet. Each entry carries `val_pred` and `test_pred` (15,829 integers each), `val_acc`, `val_f1`, `acc`, `f1`, `fit_seconds`, `n_train` 73,868, `smoke` false and `test_fingerprint` `abf0ba482bcefdc4d71a116d68101b7f`; the ElasticNet entries add `precision_macro`, `recall_macro`, `precision_weighted` and `recall_weighted`.

Against `tables/y_test.npy` these files let a reader recompute all 22 classical accuracies exactly, the six fine-tuned accuracies, and the discordant counts of the Table 18 McNemar tests: 280 and 372 for TF-IDF against frozen, 365 and 196 for TF-IDF against fine-tuned, and 451 and 190 for frozen against fine-tuned. All three files carry the same test fingerprint and the same test order as `y_test.npy`.

`../predictions/` holds the same predictions one file per configuration, for the 28 configurations behind Table 18 and the bootstrap intervals of Figures 14 and 15: `tfidf_<classifier>.npy`, `frozen_<classifier>.npy`, `finetuned_svm_seed<seed>.npy` and `finetuned_enet_seed<seed>.npy`, each an int8 array of class labels aligned to `tables/y_test.npy`.
