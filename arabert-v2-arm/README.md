# Frozen AraBERT v2 arm

Paper: Table 12, and the AraBERT v2 row of Table 14.

The arm uses `aubmindlab/bert-base-arabertv02` as a frozen encoder, without fine-tuning.

## Notebooks

| Notebook | Role |
| --- | --- |
| [`evaluation-arabert-v2-sixteen-classifiers-frozen.ipynb`](evaluation-arabert-v2-sixteen-classifiers-frozen.ipynb) | source for `arabertv2_run_output.csv`, the eighteen-row run output Table 12 is drawn from |

The notebook in this folder is the code of the arm. The notebook writes this table as `arabertv2_sixteen.csv`; it is committed as `arabertv2_run_output.csv` because it holds eighteen rows.

## Kaggle

| Notebook | Version | Link |
| --- | --- | --- |
| evaluation AraBERT v2 sixteen classifiers frozen | version 1 of 1, Public, 2 h 40 min on one T4 | https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen |

[`table12_frozen_arabertv02_sixteen.csv`](table12_frozen_arabertv02_sixteen.csv) is the sixteen-row
results table for this arm, behind paper Table 12.

## Results

Over the sixteen classifiers of the bank, mean accuracy is 95.32% with a standard deviation of 2.52
(minimum 85.77% for the decision tree, maximum 96.58% for BiGRU) and mean macro-F1 is 94.09% with a
standard deviation of 3.06.

`results.json` holds the same run as the notebook writes it: accuracy, macro-F1, wall clock and the
estimator settings for every configuration.

The run's log is committed as [`run_log.txt`](run_log.txt), which records `TOTAL minutes 159.7`, with the BASE64 payload lines stripped; [`run_log_full.txt`](run_log_full.txt) is the original as downloaded.

The run's per-document predictions are committed in [`../predictions/`](../predictions/), one
`arabertv2_<classifier>.npy` per classifier, verified against `y_test.npy`.
