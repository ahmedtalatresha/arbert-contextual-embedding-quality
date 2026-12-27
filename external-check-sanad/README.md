# External check on SANAD

Paper: Section 4.8 (the external check).

A limited external check of the paper's central comparison on a different Arabic corpus: one seed,
three arms (TF-IDF, frozen ARBERT, fine-tuned ARBERT), one downstream architecture, the same protocol.

The source is version 5 of the Kaggle notebook
[evaluation SANAD check predictions McNemar](https://www.kaggle.com/code/ahmedresha/evaluation-sanad-check-predictions-mcnemar).
The Kaggle run (version 5) is private; its outputs are committed in this folder.

## Corpus

SANAD, public on Kaggle; [`../datasets.md`](../datasets.md) carries the link. It is not redistributed
here. The run reads 45,500 text files, keeps 45,499 documents, and splits them 40,949 training and
4,550 test with seed 42: seven classes, 6,500 documents each except Sports at 6,499.

## Results

The run took 8,823.7 s on Kaggle (one T4); the notebook's own timer, which stops at the last fit,
reads 146.6 minutes.

| Arm | Accuracy (%) | Macro-F1 (%) | Fit (s) | Representation (s) |
| --- | --- | --- | --- | --- |
| TF-IDF | 97.19 | 97.19 | 104.8 | 72.3 |
| Frozen ARBERT | 97.89 | 97.89 | 65.4 | 698.9 |
| Fine-tuned ARBERT | 98.42 | 98.42 | 65.0 | 6517.3 |

| Comparison | b | c | Chi-square | p | Holm p |
| --- | --- | --- | --- | --- | --- |
| TF-IDF vs frozen | 88 | 56 | 6.6736 | 0.009785 | 0.009785 |
| TF-IDF vs fine-tuned | 95 | 39 | 22.5746 | 2.021e-06 | 6.064e-06 |
| Frozen vs fine-tuned | 45 | 21 | 8.0152 | 0.004639 | 0.009278 |

All three comparisons stay significant after the Holm correction.

## Files

| File | What it is |
| --- | --- |
| `evaluation-sanad-check-predictions-mcnemar_v5.ipynb` | The code of version 5, as it ran. |
| `evaluation-external-sanad-check.ipynb` | The earlier notebook of the same check, which the rerun replaces. |
| `results.json` | Accuracy, macro-F1, fit seconds and the row counts for the three arms. |
| `external_check.csv` | The same three arms as one CSV row each, with the representation time of every arm. |
| `mcnemar.json` | The three paired tests: b, c, chi-square, p and Holm p. |
| `split_info.json` | The corpus size, the split, the seed and the per-class counts. |
| `pred_tfidf.npy`, `pred_frozen.npy`, `pred_finetuned.npy` | One int8 class label per test document, 4,550 each. |
| `y_test.npy` | The test labels, 4,550 int8 values. |
| `run_log.txt` | The run's own log, including its `TOTAL minutes 146.6` line. |
| `SHA256SUMS` | The checksum of the nine result files above; the two notebooks are not checksummed here. |

`representation_seconds` for the fine-tuned arm (6517.3 s) is in `external_check.csv`; `results.json`
omits it.

Every accuracy and every McNemar count recomputes from the arrays: 0.971868, 0.978901 and 0.984176
against `y_test.npy`, and b/c of 88/56, 95/39 and 45/21.
