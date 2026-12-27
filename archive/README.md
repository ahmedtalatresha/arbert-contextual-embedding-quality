# Archive

Paper: none. This material is what the revised manuscript no longer reports.

Material that the revised manuscript no longer reports, kept so the earlier version can be read and
redrawn. Nothing here is the source of a number in the current tables or figures.

## `figures_v73/`

The figures as the version submitted on 26 December 2026 printed them: `Figure08`, `Figure10`,
`Figure11`, `Figure12`, `Figure14` and `Figure15`, at the manuscript's pixel sizes.

`figures_v73/producers/` holds the scripts that drew them: `fig08_ranked_accuracy.py`,
`fig11_common_classifiers.py`, `fig12_accuracy_distribution.py` and `fig14_15_intervals.py`. They read
the submitted version's data (`producers/figures/data_submitted_v73.json`) and the bootstrap CSV, and
they draw the Euclidean KNN and the fine-tuned elastic-net regression where the revised manuscript
draws the cosine KNN and the fine-tuned logistic elastic-net.

`producers/figures/fig09_10_13_mean_and_profile.py` did not move here: it still draws Figures 9 and 13
of the revised manuscript.

## `all_results_full_corpus_v73.csv`

The 48-row result file as the submitted version had it: the Euclidean KNN in the TF-IDF and frozen
arms, the fine-tuned elastic-net regression, and the submitted version's KNN row for the fine-tuned
arm. The current file is `results/all_results_full_corpus.csv`.

## `pooling_comparison/`

The three-pooling comparison on a fast subset of the bank, for the frozen and the fine-tuned encoder,
with its 8 × 2 McNemar table (eight classifiers, two encoders, masked against unmasked). The revised
manuscript reports the masked mean as the setting the arms use and does not print this table.

## `tfidf_neural_failed/`

The TF-IDF neural export whose run failed twice, first on an indentation error and then on a CUDA
device with the GPU switched off. It is not re-run: the seven neural rows of Table 9 come from version 2
of the Kaggle notebook [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus),
and this export is kept because its failure is part of the run history.

## `elasticnet_regression/`

The notebook that fitted the elastic-net *regression* on the fine-tuned embeddings, which the submitted
version reported as its fine-tuned ElasticNet row. The revised manuscript reports the logistic member
of the same family instead. The regression's per-document predictions stay where they are, in
`producers/tables/predictions_enet.json` and `producers/tables/bootstrap_available_configs.csv`, because
they are the source of the reference rows those files carry.

## `manuscript_tables_v73.xlsx`

The workbook the submitted version carried: eleven sheets, old table numbers, the Euclidean KNN and the
fine-tuned elastic-net regression. The current workbook is `results/tables/manuscript_tables.xlsx`,
built by `producers/tables/build_workbook.py` from the committed CSVs.
