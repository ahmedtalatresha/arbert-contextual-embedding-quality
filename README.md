# Optimizing Contextual Embedding Quality — implementation, configurations and partition

Material released with the manuscript *Optimizing Contextual Embedding Quality* (MDPI *Computers*), a
comparison of TF-IDF, frozen ARBERT and fine-tuned ARBERT representations across a bank of classical
and neural classifiers for 5-class Modern Standard Arabic news classification.

This repository contains three of the four things the review asked us to release: the implementation,
the experimental configurations, and the exact dataset partition. The fine-tuned checkpoint is too
large for a git repository and is published separately.

## Contents

| Path | What it is |
| --- | --- |
| `code/arbert-finetuned-last-v3.ipynb` | Kaggle notebook: classifier bank evaluated on TF-IDF, frozen ARBERT and fine-tuned ARBERT representations. |
| `code/fine-tuning-colab.ipynb` | Colab notebook: ARBERT fine-tuning, plus the earlier classifier comparisons. |
| `configs/finetuning.json` | Fine-tuning hyperparameters, exactly as coded. |
| `configs/classifier_bank.json` | The classifier bank, its preprocessing, and the neural training settings. |
| `data/build_split.py` | Rebuilds the partition and every file under `data/` from the corpus CSV. |
| `data/split_indices.csv` | One row per document: partition membership. |
| `data/train_row_ids.txt`, `data/val_row_ids.txt`, `data/test_row_ids.txt` | Row ids of each split, one per line. |
| `data/duplicates_removed.csv` | The 3,263 repeated documents dropped before splitting, with the row that was kept. |
| `data/rows_dropped_no_text.csv` | The 2,939 rows that carry no text and are dropped before deduplication. |
| `data/test_fingerprint.json` | Fingerprint of the ordered test documents and how it is computed. |

Notebook outputs have been cleared: the numbers they carried belong to the earlier version of the
study, and the paper is the record of the final results. The code is unchanged.

## Corpus and partition

The corpus as released holds 111,728 Arabic news documents in five classes. 2,939 rows carry no
text; 108,789 usable rows remain. After normalising the text (Unicode NFKC, diacritics and tatweel
removed, punctuation to spaces, whitespace collapsed, lower-cased) and hashing it, 3,263 rows are
exact repeats of an earlier row and are dropped, keeping the first occurrence. 105,526 distinct
documents remain, and every experiment in the paper was run on that set.

| Class | Documents |
| --- | --- |
| Culture | 13,394 |
| Diverse | 15,965 |
| Economy | 13,694 |
| Politics | 19,779 |
| Sports | 42,694 |
| **Total** | **105,526** |

The partition is stratified 70/15/15 on the label, drawn with `sklearn.model_selection.train_test_split`
(`test_size=0.30`, then `0.50`, `random_state=42`): 73,868 training, 15,829 validation, 15,829 test.
The validation split selects the checkpoint; the test split is scored once. No document appears in
more than one split.

`data/split_indices.csv` has one row per document with:

- `row_id` — 0-based position in the deduplicated corpus, which is the order every notebook uses;
- `source_row` — 0-based data row in the distributed CSV, so a row can be found in the original file;
- `label` — the numeric label (0–4) and `class_name` — its class;
- `split` — `train`, `val` or `test`.

The test fingerprint is the MD5 of the ordered test documents joined by U+0001, followed by
`|<n_test>`: `abf0ba482bcefdc4d71a116d68101b7f`. Every run in the study asserted it, so a set of
predictions can be matched to the partition that produced it.

### Reproducing the partition

```
python3 data/build_split.py arabic_dataset_classifiction.csv data/
```

The script asserts the three split sizes and the test fingerprint before writing anything. It needs
pandas, numpy and scikit-learn. We do not redistribute the corpus in this repository.

## Configurations

### Fine-tuning

| Setting | Value |
| --- | --- |
| Base model | `UBC-NLP/ARBERT` |
| Max sequence length | 256 |
| Optimizer | AdamW (transformers default) |
| Learning rate | 2e-5 |
| Batch size (train / eval) | 8 / 8 |
| Epochs | 10 |
| Weight decay | 0.01 |
| Warmup | none (0 steps) |
| Checkpoint selection | lowest validation loss |

The three-seed full-corpus runs of the revision use the same settings except 3 epochs and checkpoint
selection on validation accuracy, with seeds 42, 7 and 2024, on a Kaggle GPU session (T4 x2); the split is identical across seeds and
only initialisation, dropout and batch order change. Both configurations are recorded in
`configs/finetuning.json`.

### Classifier bank

TF-IDF: `max_features=5000`, `ngram_range=(1, 2)`, fitted on the training split only.

Classical models: KNN (cosine, L2-normalised) and KNN (Euclidean, standardised), Decision Tree,
Extra Trees, Random Forest, Histogram Gradient Boosting, LightGBM, XGBoost, linear SVM
(standardised), ElasticNet regression with rounded predictions (standardised), and ElasticNet-penalised
logistic regression (standardised).

Neural models: MLP, CNN, LSTM, BiLSTM, GRU, BiGRU and a Transformer encoder, each trained for 30
epochs with Adam at 1e-3, batch size 32 and cross-entropy loss, on the representation under test.
ARBERT representations are taken with three poolings — unmasked mean, masked mean and the CLS token —
with masked mean reported as the main setting.

## Fine-tuned checkpoint

The fine-tuned ARBERT weights are about 650 MB, so they are not stored in git. They are published as a
separate download, and the link is added here when that release is finalised.

## Citation

If you use this code, please cite the paper.
