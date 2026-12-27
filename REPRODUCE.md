# Reproduce every table and figure

One row per table and figure in the manuscript: the file the numbers are in, the script that builds
it, and the notebook that produced the run. Paths are relative to the repository root. Kaggle links
are the runs whose outputs the repository holds.

## Tables

| Paper table | Result file | Producer | Notebook |
| --- | --- | --- | --- |
| 1 Earlier studies | none | Written from the literature | none |
| 2 Published accuracies on the same corpus | none | Written from the literature | none |
| 3 Preprocessing steps | none | Described in the method | none |
| 4 Worked pipeline example | none | Described in the method | none |
| 5 The three representations | none | Described in the method | none |
| 6 The three fine-tuning runs | `3-finetuned-full-corpus/results/per_seed/train_seed42.json`, `train_seed7.json`, `train_seed2024.json` | no producer: the three reports are the table | [train fine-tuned ARBERT full corpus three seeds](https://www.kaggle.com/code/ahmedresha/train-fine-tuned-arbert-full-corpus-three-seeds) (v1) |
| 7 Runs and repeatability | `producers/tables/bootstrap_available_configs.csv` (the seed rows) | no producer: the run counts are read off the seed rows | the seed notebooks listed under Table 11 |
| 8 Runtime and hardware | compute accounting file, 113 rows | `producers/tables/compute_totals.py` | every notebook below contributes its own stage timings |
| 9 TF-IDF bank | `results/tables/table09_tfidf_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) (v1); [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus) (v2); `evaluation-dl-tfidf-neural-predictions` (v1, Private) is an earlier copy and not the source of these rows |
| 10 Frozen ARBERT bank | `results/tables/table10_frozen_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation DL frozen neural predictions](https://www.kaggle.com/code/ahmedresha/evaluation-dl-frozen-neural-predictions) (v2); [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) (v1) |
| 11 Fine-tuned ARBERT bank | `results/tables/table11_finetuned_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds) (v3); [evaluation classical ML SVM CPU check](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-svm-cpu-check) (v3); [evaluation elasticnet logistic finetuned seed42](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed42) (v1), [seed7](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed7) (v1), [seed2024](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed2024) (v1) |
| 12 Frozen AraBERT v2 bank | `arabert-v2-arm/table12_frozen_arabertv02_sixteen.csv`; the notebook writes this table as `arabertv2_sixteen.csv`, committed as `arabertv2_run_output.csv` because it holds eighteen rows | the notebook writes the 18-row `arabertv2_run_output.csv`; Table 12 is its sixteen rows with the cosine KNN and the logistic elastic net | [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen) (v1) |
| 13 Euclidean-KNN reference | `results/tables/table13_knn_euclidean_reference.csv` | hand-assembled from `results/metrics_classical_full.csv` and the submitted version's fine-tuned row | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) (v1) |
| 14 Representation summary | `results/tables/table14_representation_summary.csv` | `producers/tables/build_tables.py` | the banks above plus [ARBERT Word2Vec arm full corpus](https://www.kaggle.com/code/ahmedresha/arbert-word2vec-arm-full-corpus) (v2); `evaluation-classical-ml-word2vec` (v3, Private) is an earlier copy and not the source of the Word2Vec numbers |
| 15 The eight common classifiers | `results/tables/table15_accuracy_across_representations.csv` | `producers/tables/build_tables.py` | the three banks above |
| 16 Frozen against fine-tuned | `results/tables/table16_frozen_vs_finetuned.csv` | `producers/tables/build_tables.py` | the three banks above |
| 17 Accuracy minus macro-F1 | `results/tables/table17_accuracy_macro_f1.csv` | `producers/tables/build_tables.py` | the three banks above |
| 18 Per-class measures | `results/tables/table18_per_class.csv` | `producers/tables/build_tables.py` from `producers/tables/fit_*.npz` | [figures confusion matrices and ROC](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) (v6; v6 stopped at the final print line after every output was written, and the repository copy fixes that line) |
| 19 McNemar, fixed SVM | `results/tables/table19_mcnemar_svm_fixed.csv` | `producers/tables/mcnemar_table19.py` from `predictions/` and `producers/tables/y_test.npy` | no notebook needed; the inputs are committed |
| 20 Preprocessing ablation | `results/tables/table20_ablation_matrix.csv` | `producers/tables/mcnemar_table20.py` for the paired tests | [ablation preprocessing variants](https://www.kaggle.com/code/ahmedresha/ablation-preprocessing-variants) (v2); refits in `ablation/frozen-svm-refit-raw-norm-nostop.ipynb` and `ablation/frozen-svm-refit-stem.ipynb` |

The bootstrap intervals behind Figures 14 and 15 come from
`producers/tables/bootstrap_available_configs.csv`, which the export notebook
[evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs)
writes from the saved per-document predictions: percentile bootstrap, 10,000 resamples, seed 42, the
test document as the resampling unit.

## Figures

| Paper figure | File | Producer | Notebook |
| --- | --- | --- | --- |
| 1 | `figures/manuscript/Figure01.png` | `producers/figures/fig01_architecture.py` | none |
| 2–4 | `figures/manuscript/Figure02.png`–`Figure04.png` | corpus EDA figures | [EDA on the deduplicated corpus](https://www.kaggle.com/code/ahmedresha/eda-on-the-deduplicated-corpus) (v1) |
| 5 | `figures/manuscript/Figure05.png` | illustration, no producer | none |
| 6–7 | `figures/manuscript/Figure06.png`, `Figure07.png` | `producers/figures/fig06_fig07_schematics.py` | none |
| 8 | `figures/manuscript/Figure08.png` | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json` | the three banks above |
| 9 | `figures/manuscript/Figure09.png` | `producers/figures/fig09_10_13_mean_and_profile.py` | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds) (v3) |
| 10 | `figures/manuscript/Figure10.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 11 | `figures/manuscript/Figure11.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 12 | `figures/manuscript/Figure12.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 13 | `figures/manuscript/Figure13.png` | `producers/figures/fig09_10_13_mean_and_profile.py` | the three banks above |
| 14–15 | `figures/manuscript/Figure14.png`, `Figure15.png` | `producers/figures/fig14_15_manuscript.py` with `producers/tables/bootstrap_available_configs.csv` | [evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs) (v1) |
| 16–17 | `figures/manuscript/Figure16.png`, `Figure17.png` | `producers/figures/fig16_17_confusion_and_roc.py` | [figures confusion matrices and ROC](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) (v6; v6 stopped at the final print line after every output was written, and the repository copy fixes that line) |
| 18 | `figures/manuscript/Figure18.png` | `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 | [analysis probe separability alpha](https://www.kaggle.com/code/ahmedresha/analysis-probe-separability-alpha) (v1); the projection companion is `arbert-figure19-projection-output` (v3, Private), this notebook holds the coordinates |

## Analyses outside the numbered tables and figures

| Analysis | Result file | Producer | Notebook |
| --- | --- | --- | --- |
| External check on SANAD | `external-check-sanad/` | `external-check-sanad/evaluation-external-sanad-check.ipynb` | [evaluation SANAD check predictions McNemar](https://www.kaggle.com/code/ahmedresha/evaluation-sanad-check-predictions-mcnemar) (v2); [evaluation external SANAD check](https://www.kaggle.com/code/ahmedresha/evaluation-external-sanad-check) (v5 and v7, private; v5 is the run behind the SANAD numbers in the submitted version) is an earlier copy and not the source of these numbers. The rerun (Kaggle version 5 of evaluation-sanad-check-predictions-mcnemar) is in progress; its predictions, metrics and McNemar test will be committed here when it finishes. |
| Truncation and subword counts | `corpus-deduplicated-105526/truncation/truncation_token_counts.json` | `corpus-deduplicated-105526/truncation/truncation_token_counts.py` | [ARBERT truncation subword recount](https://www.kaggle.com/code/ahmedresha/arbert-truncation-subword-recount) (v2) |
| Duplicate, near-duplicate and label audits | `corpus-deduplicated-105526/duplicates_removed.csv`, `rows_dropped_no_text.csv` | audit notebooks | [audit duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-duplicate-documents) (v2); [audit near duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-near-duplicate-documents) (v1); [audit labels](https://www.kaggle.com/code/ahmedresha/audit-labels) (v1) |
| Corpus and split | `corpus-deduplicated-105526/split.json`, `split_indices.csv`, `test_fingerprint.json` | `corpus-deduplicated-105526/build_split.py` | [build deduplicated corpus with splits](https://www.kaggle.com/code/ahmedresha/build-deduplicated-corpus-with-splits) (v1) |

## Kaggle versions

Versions of the notebooks the tables and figures come from, as the Kaggle inventory records them.
A stage can carry more than one notebook. The inventory's paper group holds fifty notebooks; the
thirty-five listed here are the ones that produce a table, a figure or an analysis the paper reports.
The rest are working notebooks: probes, drafts and superseded copies.

| Paper stage | Kaggle notebook | Kaggle version | Visibility | Last run |
| --- | --- | --- | --- | --- |
| Corpus and split | [build deduplicated corpus with splits](https://www.kaggle.com/code/ahmedresha/build-deduplicated-corpus-with-splits) | 1 | Public | 2026-12-19 |
| Corpus description, Figures 2–4 | [EDA on the deduplicated corpus](https://www.kaggle.com/code/ahmedresha/eda-on-the-deduplicated-corpus) | 1 | Public | 2026-12-19 |
| Figure 4 histogram variants | [EDA figure04 two variants](https://www.kaggle.com/code/ahmedresha/eda-figure04-two-variants) | 1 | Public | 2026-12-19 |
| Figure 4 histogram variants | [EDA histograms full range](https://www.kaggle.com/code/ahmedresha/eda-histograms-full-range) | 1 | Public | 2026-12-19 |
| Figure 4 histogram variants | [EDA figures two row histograms](https://www.kaggle.com/code/ahmedresha/eda-figures-two-row-histograms) | 1 | Public | 2026-12-19 |
| Figure 4 histogram variants | [EDA figures with class names](https://www.kaggle.com/code/ahmedresha/eda-figures-with-class-names) | 2 | Public | 2026-12-19 |
| Figure 4 histogram variants | [figure04 axis extremes](https://www.kaggle.com/code/ahmedresha/figure04-axis-extremes) | 1 | Public | 2026-12-19 |
| Figure 4 histogram variants | [figure04 bin counts](https://www.kaggle.com/code/ahmedresha/figure04-bin-counts) | 1 | Public | 2026-12-19 |
| Duplicate and label audits | [audit duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-duplicate-documents) | 2 | Public | 2026-12-19 |
| Duplicate and label audits | [audit near duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-near-duplicate-documents) | 1 | Public | 2026-12-19 |
| Duplicate and label audits | [audit labels](https://www.kaggle.com/code/ahmedresha/audit-labels) | 1 | Public | 2026-12-19 |
| TF-IDF vectorizer | [build tfidf vectorizer artifact](https://www.kaggle.com/code/ahmedresha/build-tfidf-vectorizer-artifact) | 1 | Public | 2026-12-19 |
| TF-IDF and frozen classical bank | [evaluation classical ML and DL TF-IDF first run](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-tf-idf-first-run) | 1 | Public | 2026-12-19 |
| TF-IDF and frozen classical bank | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) | 1 | Public | 2026-12-19 |
| TF-IDF neural bank | [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus) | 2 | Public | 2026-12-19 |
| Frozen neural bank | [evaluation DL frozen neural predictions](https://www.kaggle.com/code/ahmedresha/evaluation-dl-frozen-neural-predictions) | 2 | Public | 2026-12-19 |
| Pooling comparison | [evaluation pooling comparison](https://www.kaggle.com/code/ahmedresha/evaluation-pooling-comparison) | 5 | Public | 2026-12-18 |
| Pooling comparison | [arbert pooling full corpus cpu](https://www.kaggle.com/code/ahmedresha/arbert-pooling-full-corpus-cpu) | 3 | Public | 2026-12-20 |
| Fine-tuning, three seeds | [train fine-tuned ARBERT full corpus three seeds](https://www.kaggle.com/code/ahmedresha/train-fine-tuned-arbert-full-corpus-three-seeds) | 1 | Public | 2026-12-19 |
| Fine-tuned classical bank | [evaluation classical ML SVM CPU check](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-svm-cpu-check) | 3 | Public | 2026-12-19 |
| Fine-tuned classical bank | [evaluation elasticnet logistic finetuned seed42](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed42) | 1 | Private | 2026-12-27 |
| Fine-tuned classical bank | [evaluation elasticnet logistic finetuned seed7](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed7) | 1 | Private | 2026-12-27 |
| Fine-tuned classical bank | [evaluation elasticnet logistic finetuned seed2024](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed2024) | 1 | Private | 2026-12-27 |
| Fine-tuned neural bank | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds) | 3 | Public | 2026-12-19 |
| Frozen AraBERT v2 arm | [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen) | 1 | Public | 2026-12-27 |
| Bootstrap intervals | [evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs) | 1 | Private | 2026-12-27 |
| Preprocessing ablation | [ablation preprocessing variants](https://www.kaggle.com/code/ahmedresha/ablation-preprocessing-variants) | 2 | Public | 2026-12-19 |
| Confusion matrices and ROC | [figures confusion matrices and roc](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) | 6 | Public | 2026-12-19 |
| External SANAD check | [evaluation SANAD check predictions McNemar](https://www.kaggle.com/code/ahmedresha/evaluation-sanad-check-predictions-mcnemar) | 2 | Private | 2026-12-27 |
| Word2Vec arm | [arbert word2vec arm full corpus](https://www.kaggle.com/code/ahmedresha/arbert-word2vec-arm-full-corpus) | 2 | Public | 2026-12-19 |
| Alpha analysis and Figure 18 | [analysis probe separability alpha](https://www.kaggle.com/code/ahmedresha/analysis-probe-separability-alpha) | 1 | Public | 2026-12-19 |
| Alpha analysis and Figure 18 | [ARBERT Figure 18 PCA t-SNE Coordinates](https://www.kaggle.com/code/ahmedresha/arbert-figure-18-pca-t-sne-coordinates) | 2 | Public | 2026-12-20 |
| Truncation analysis | [truncation share full corpus](https://www.kaggle.com/code/ahmedresha/truncation-share-full-corpus) | 1 | Public | 2026-12-19 |
| Truncation analysis | [arbert truncation subword recount](https://www.kaggle.com/code/ahmedresha/arbert-truncation-subword-recount) | 2 | Public | 2026-12-20 |
| Embeddings dataset | [dataset ARBERT embeddings four sources](https://www.kaggle.com/code/ahmedresha/dataset-arbert-embeddings-four-sources) | 1 | Private | 2026-12-19 |

## Running the producers

```
python3 producers/tables/build_tables.py /tmp/tables     # Tables 9-11 and 14-18
python3 producers/tables/mcnemar_table19.py              # Table 19
python3 producers/tables/mcnemar_table20.py              # Table 20
python3 producers/tables/compute_totals.py               # Table 8
python3 producers/figures/fig08_10_11_12_manuscript.py producers/figures/data_revised.json /tmp/figs 7.4
python3 producers/figures/fig14_15_manuscript.py producers/tables/bootstrap_available_configs.csv /tmp/figs revised
```

`build_tables.py` reproduces the eight committed CSVs byte for byte; `requirements.txt` lists what the
scripts need.
