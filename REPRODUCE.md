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
| 6 The three fine-tuning runs | `3-finetuned-full-corpus/results/per_seed/train_seed42.json`, `train_seed7.json`, `train_seed2024.json` | no producer: the three reports are the table | [train fine-tuned ARBERT full corpus three seeds](https://www.kaggle.com/code/ahmedresha/train-fine-tuned-arbert-full-corpus-three-seeds) |
| 7 Runs and repeatability | `producers/tables/bootstrap_available_configs.csv` (the seed rows) | no producer: the run counts are read off the seed rows | the seed notebooks listed under Table 11 |
| 8 Runtime and hardware | compute accounting file, 113 rows | `producers/tables/compute_totals.py` | every notebook below contributes its own stage timings |
| 9 TF-IDF bank | `results/tables/table09_tfidf_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf); [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus) |
| 10 Frozen ARBERT bank | `results/tables/table10_frozen_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation DL frozen neural predictions](https://www.kaggle.com/code/ahmedresha/evaluation-dl-frozen-neural-predictions); [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) |
| 11 Fine-tuned ARBERT bank | `results/tables/table11_finetuned_sixteen.csv` | `producers/tables/build_tables.py` | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds); [evaluation classical ML SVM CPU check](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-svm-cpu-check); [evaluation elasticnet logistic finetuned seed42](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed42), [seed7](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed7), [seed2024](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed2024) |
| 12 Frozen AraBERT v2 bank | `arabert-v2-arm/table12_frozen_arabertv02_sixteen.csv` | the notebook writes the CSV directly | [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen) |
| 13 Euclidean-KNN reference | `results/tables/table13_knn_euclidean_reference.csv` | hand-assembled from `results/metrics_classical_full.csv` and the submitted version's fine-tuned row | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf) |
| 14 Representation summary | `results/tables/table14_representation_summary.csv` | `producers/tables/build_tables.py` | the banks above plus [ARBERT Word2Vec arm full corpus](https://www.kaggle.com/code/ahmedresha/arbert-word2vec-arm-full-corpus) |
| 15 The eight common classifiers | `results/tables/table15_accuracy_across_representations.csv` | `producers/tables/build_tables.py` | the three banks above |
| 16 Frozen against fine-tuned | `results/tables/table16_frozen_vs_finetuned.csv` | `producers/tables/build_tables.py` | the three banks above |
| 17 Accuracy minus macro-F1 | `results/tables/table17_accuracy_macro_f1.csv` | `producers/tables/build_tables.py` | the three banks above |
| 18 Per-class measures | `results/tables/table18_per_class.csv` | `producers/tables/build_tables.py` from `producers/tables/fit_*.npz` | [figures confusion matrices and ROC](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) |
| 19 McNemar, fixed SVM | `results/tables/table19_mcnemar_svm_fixed.csv` | `producers/tables/mcnemar_table20.py` from `predictions/` and `producers/tables/y_test.npy` | no notebook needed; the inputs are committed |
| 20 Preprocessing ablation | `results/tables/table20_ablation_matrix.csv` | `producers/tables/mcnemar_table20.py` for the paired tests | [ablation preprocessing variants](https://www.kaggle.com/code/ahmedresha/ablation-preprocessing-variants); refits in `ablation/frozen-svm-refit-raw-norm-nostop.ipynb` and `ablation/frozen-svm-refit-stem.ipynb` |

The bootstrap intervals behind Figures 14 and 15 come from
`producers/tables/bootstrap_available_configs.csv`, which the export notebook
[evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs)
writes from the saved per-document predictions: percentile bootstrap, 10,000 resamples, seed 42, the
test document as the resampling unit.

## Figures

| Paper figure | File | Producer | Notebook |
| --- | --- | --- | --- |
| 1 | `figures/manuscript/Figure01.png` | `producers/figures/fig01_architecture.py` | none |
| 2–4 | `figures/manuscript/Figure02.png`–`Figure04.png` | corpus EDA figures | [EDA on the deduplicated corpus](https://www.kaggle.com/code/ahmedresha/eda-on-the-deduplicated-corpus) |
| 5 | `figures/manuscript/Figure05.png` | illustration, no producer | none |
| 6–7 | `figures/manuscript/Figure06.png`, `Figure07.png` | `producers/figures/fig06_fig07_schematics.py` | none |
| 8 | `figures/manuscript/Figure08.png` | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json` | the three banks above |
| 9 | `figures/manuscript/Figure09.png` | `producers/figures/fig09_10_13_mean_and_profile.py` | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds) |
| 10 | `figures/manuscript/Figure10.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 11 | `figures/manuscript/Figure11.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 12 | `figures/manuscript/Figure12.png` | `producers/figures/fig08_10_11_12_manuscript.py` | the three banks above |
| 13 | `figures/manuscript/Figure13.png` | `producers/figures/fig09_10_13_mean_and_profile.py` | the three banks above |
| 14–15 | `figures/manuscript/Figure14.png`, `Figure15.png` | `producers/figures/fig14_15_manuscript.py` with `producers/tables/bootstrap_available_configs.csv` | [evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs) |
| 16–17 | `figures/manuscript/Figure16.png`, `Figure17.png` | `producers/figures/fig16_17_confusion_and_roc.py` | [figures confusion matrices and ROC](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) |
| 18 | `figures/manuscript/Figure18.png` | `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 | [analysis probe separability alpha](https://www.kaggle.com/code/ahmedresha/analysis-probe-separability-alpha) |

## Analyses outside the numbered tables and figures

| Analysis | Result file | Producer | Notebook |
| --- | --- | --- | --- |
| External check on SANAD | `external-check-sanad/` | `external-check-sanad/evaluation-external-sanad-check.ipynb` | [evaluation SANAD check predictions McNemar](https://www.kaggle.com/code/ahmedresha/evaluation-sanad-check-predictions-mcnemar) |
| Truncation and subword counts | `corpus-deduplicated-105526/truncation/truncation_token_counts.json` | `corpus-deduplicated-105526/truncation/truncation_token_counts.py` | [ARBERT truncation subword recount](https://www.kaggle.com/code/ahmedresha/arbert-truncation-subword-recount) |
| Duplicate, near-duplicate and label audits | `corpus-deduplicated-105526/duplicates_removed.csv`, `rows_dropped_no_text.csv` | audit notebooks | [audit duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-duplicate-documents); [audit near duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-near-duplicate-documents); [audit labels](https://www.kaggle.com/code/ahmedresha/audit-labels) |
| Corpus and split | `corpus-deduplicated-105526/split.json`, `split_indices.csv`, `test_fingerprint.json` | `corpus-deduplicated-105526/build_split.py` | [build deduplicated corpus with splits](https://www.kaggle.com/code/ahmedresha/build-deduplicated-corpus-with-splits) |

## Running the producers

```
python3 producers/tables/build_tables.py /tmp/tables     # Tables 9-11 and 14-18
python3 producers/tables/mcnemar_table20.py              # Table 19
python3 producers/tables/compute_totals.py               # Table 8
python3 producers/figures/fig08_10_11_12_manuscript.py producers/figures/data_revised.json /tmp/figs 7.4
python3 producers/figures/fig14_15_manuscript.py producers/tables/bootstrap_available_configs.csv /tmp/figs revised
```

`build_tables.py` reproduces the eight committed CSVs byte for byte; `requirements.txt` lists what the
scripts need.
