# Corpus and partition

This folder holds the exact partition of the corpus used in the paper, and the script that rebuilds
it. It holds no document text.

## The corpus file

`arabic_dataset_classifiction.csv`, 302 MB, two columns: `text` and `targe` (the label, 0-4).

**This file is not in this repository.** GitHub refuses files over 100 MB, and a 302 MB data file
does not belong in git. It lives on Kaggle; the link is in [`../datasets.md`](../datasets.md). Any
path in this tree that names `arabic_dataset_classifiction.csv` means the Kaggle copy, not a file
in the repository.

## What was done to it

1. 111,728 rows as distributed.
2. 2,939 rows carry no text and are dropped, leaving 108,789 usable rows - the number every notebook
   logs when it loads the file.
3. The text is normalised (Unicode NFKC, diacritics and tatweel removed, punctuation to spaces,
   whitespace collapsed, lower-cased) and hashed with MD5. 3,263 rows are exact repeats of an earlier
   row and are dropped, keeping the first occurrence.
4. 105,526 distinct documents remain: Culture 13,394, Diverse 15,965, Economy 13,694, Politics 19,779,
   Sports 42,694.
5. The partition is stratified 70/15/15 on the label with `random_state=42`: 73,868 training, 15,829
   validation, 15,829 test. Validation selects the checkpoint; the test split is scored once. No
   document appears in more than one split.

The test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`: the MD5 of the ordered test documents
joined by U+0001, followed by `|<n_test>`. Every run in the study asserted it.

## Files here

| File | Contents |
| --- | --- |
| `split.json` | The whole partition in one machine-readable record: counts, method, fingerprint, class counts, label map. |
| `split_indices.csv` | One row per document: `row_id` (0-based position in the deduplicated corpus, the order the notebooks use), `source_row` (0-based data row in the distributed CSV), `label`, `class_name`, `split`. |
| `train_row_ids.txt`, `val_row_ids.txt`, `test_row_ids.txt` | The row ids of each split, one per line. |
| `duplicates_removed.csv` | For each dropped duplicate, its source row and the row kept in its place. |
| `rows_dropped_no_text.csv` | Source rows dropped for having no text. |
| `build_split.py` | Rebuilds all of the above from the corpus CSV. |

## Rebuilding it

```
python3 corpus/build_split.py arabic_dataset_classifiction.csv corpus/
```

The script asserts the three split sizes and the test fingerprint before writing anything. It needs
pandas, numpy and scikit-learn.
