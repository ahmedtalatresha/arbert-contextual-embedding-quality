# Corpus and partition: 105,526 documents

Paper: Section 3 (corpus and partition) and Figures 2 to 4.

The corpus, the partition used in every experiment, and the scripts and audits behind both. No
document text is stored here.

## The corpus file

`arabic_dataset_classifiction.csv`, the raw upload the notebooks read: 111,728 rows, two columns, `text` and `targe` (the label, 0-4), 310.11 MB. It is a copy of the Mendeley record (CC BY 4.0), public on Kaggle at https://www.kaggle.com/datasets/ahmedresha/arabic-dataset-classifiction.

The deduplicated copy with the split is a separate dataset, `arabic-news-corpus-deduplicated-105526`, which the page states as "Version 1 (302.46 MB)" and lists as three files: `README.md`, `corpus_deduplicated_with_splits.csv` and `split.json`.

**The file is not in this repository.** It is over GitHub's 100 MB limit and does not belong in git.
It is published on Kaggle; [`../datasets.md`](../datasets.md) carries the link. Any path in this tree
that names `arabic_dataset_classifiction.csv` means the Kaggle copy.

The corpus is a copy of the Mendeley record: "DataSet for Arabic Classification", Mendeley Data, V2,
doi:10.17632/v524p5dhpj.2, CC BY 4.0. `arabic_dataset_classifiction` is the raw copy the notebooks
read; `arabic-news-corpus-deduplicated-105526` on Kaggle is the deduplicated copy with the split
assignment.

## What was done to it

1. 111,728 rows as distributed.
2. 2,939 rows carry no text and are dropped, leaving 108,789 usable rows - the number every notebook
   logs when it loads the file.
3. The text is normalised (Unicode NFKC, diacritics and tatweel removed, punctuation to spaces,
   whitespace collapsed, lower-cased) and hashed with MD5. 3,263 rows are exact repeats of an earlier
   row and are dropped, keeping the first occurrence.
4. 105,526 distinct documents remain.
5. The partition is stratified 70/15/15 on the label with `random_state=42`: 73,868 training, 15,829
   validation, 15,829 test. Validation selects the checkpoint; the test split is scored once. No
   document appears in more than one split.

The test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`: the MD5 of the ordered test documents
joined by U+0001, followed by `|<n_test>`. Every run asserted it.

| Class | Documents |
| --- | --- |
| Culture | 13,394 |
| Diverse | 15,965 |
| Economy | 13,694 |
| Politics | 19,779 |
| Sports | 42,694 |
| **Total** | **105,526** |

## Files here

| File | Contents |
| --- | --- |
| `split.json` | The whole partition in one record: counts, method, fingerprint, class counts, label map. |
| `split_indices.csv` | One row per document: `row_id` (0-based position in the deduplicated corpus, the order the notebooks use), `source_row` (0-based data row in the distributed CSV), `label`, `class_name`, `split`. |
| `train_row_ids.txt`, `val_row_ids.txt`, `test_row_ids.txt` | The row ids of each split, one per line. |
| `duplicates_removed.csv` | For each dropped duplicate, its source row and the row kept in its place. |
| `rows_dropped_no_text.csv` | Source rows dropped for having no text. |
| `test_fingerprint.json` | The fingerprint and how it is computed. |
| `build_split.py` | Rebuilds all of the above from the corpus CSV and asserts the sizes and the fingerprint. |
| `audit/` | The three corpus audits: exact duplicates, near duplicates, label distribution. |
| `eda/` | The notebook behind the descriptive statistics and figures 2 to 4. |
| `build/` | The notebook that builds the deduplicated corpus and the split. |
| `truncation/` | The token-counting script and its committed output, `truncation_token_counts.json`. |
| `eda_stats.json` | Those statistics: corpus totals, per-class counts and length statistics. |

## Rebuilding it

```
python3 corpus-deduplicated-105526/build_split.py arabic_dataset_classifiction.csv corpus-deduplicated-105526/
```

Needs pandas, numpy and scikit-learn.
