# Results

The result files every table and figure in the paper is drawn from.

| File | What it is |
| --- | --- |
| `all_results_full_corpus.csv` | The forty-eight rows: representation, classifier, family, accuracy, standard deviation, macro-F1, standard deviation, number of seeds. Sixteen configurations per representation. Every table and figure is drawn from this file. |
| `metrics_classical_full.csv` | Accuracy, macro-F1, weighted-F1, macro precision and macro recall for the classical configurations, recomputed from stored predicted test labels. |
| `classical_precision_recall.csv` | Macro precision and recall for the forty-four classical configurations, with every accuracy reproduced from the stored predictions to better than 1e-9. Per-class scores are in `tables/table11_per_class.csv`. |
| `tables/table05_tfidf_classical.csv` ... `tables/table10_frozen_vs_finetuned.csv` | Tables 5 to 10 as CSV, one file each, matching the manuscript cell for cell. |
| `tables/table11_per_class.csv` | Table 11: per-class precision, recall, F1 and support for the winning configuration of each representation, with the macro AUC. Derived from the stored per-document predictions by [`../producers/tables/build_tables.py`](../producers/tables/build_tables.py). |
| `tables/manuscript_tables.xlsx` | Tables 5 to 11 as one workbook, one sheet each, built from the seven CSVs above so the workbook and the CSVs agree cell for cell. |

The per-seed training reports sit with the arm they belong to:
[`../3-finetuned-full-corpus/results/per_seed/`](../3-finetuned-full-corpus/results/per_seed/).

## The numbers to check against

Best configuration in the study: fine-tuned ARBERT with LSTM, accuracy 96.85 per cent, macro-F1 95.98
per cent. Best frozen: LSTM, 96.34 and 95.33. Best TF-IDF: BiLSTM, 95.63 and 94.43. Means over the
sixteen configurations of each representation: TF-IDF 86.18, frozen 93.32, fine-tuned 96.55. The
fine-tuning gain over frozen is 3.23 points.

All of it on the 105,526-document deduplicated corpus, split 73,868 / 15,829 / 15,829, seed 42, test
fingerprint `abf0ba482bcefdc4d71a116d68101b7f`.
