# Optimizing Contextual Embedding Quality

Material released with the manuscript *Optimizing Contextual Embedding Quality* (MDPI *Computers*,
manuscript computers-4793413): a controlled comparison of TF-IDF, frozen ARBERT and fine-tuned ARBERT
representations across a bank of sixteen classical and neural classifiers for 5-class Modern Standard
Arabic news classification.

The repository is organised one folder per representation, plus the corpus and the cross-cutting
material. Each folder carries its own artifact or link, its own notebooks, its own results and its own
README, so it can be read on its own.

## Index

| Folder | What is in it |
| --- | --- |
| [`corpus-deduplicated-105526/`](corpus-deduplicated-105526/) | The corpus and its exact partition: `split.json`, the split indices, the duplicate lists, `build_split.py`, the audit notebooks and the EDA. |
| [`1-tfidf/`](1-tfidf/) | The TF-IDF representation: the fitted vectorizer and its config, the classical and neural notebooks, the results. |
| [`2-frozen-arbert/`](2-frozen-arbert/) | The frozen ARBERT representation: the reference encoder, the embedding link, the classical and neural notebooks, the pooling comparison. |
| [`3-finetuned-full-corpus/`](3-finetuned-full-corpus/) | ARBERT fine-tuned on the full training split with three seeds: the training notebook, the checkpoints link, the classical and neural notebooks. This is the arm behind the paper's numbers. |
| [`4-finetuned-20-percent-pilot/`](4-finetuned-20-percent-pilot/) | The 20 per cent pilot: the original fine-tuning and evaluation notebooks and the pilot checkpoint. Feeds no number in the paper. |
| [`figures-17-18-confusion-matrices-and-statistical-comparison/`](figures-17-18-confusion-matrices-and-statistical-comparison/) | The confusion matrices and the statistical comparison figures. |
| [`pipeline/`](pipeline/) | The end-to-end notebook: every stage in run order, the entry point if you want to read one file. |
| [`external-check-sanad/`](external-check-sanad/) | The external check of the central comparison on a second Arabic corpus. |
| [`word2vec-arm/`](word2vec-arm/) | The Word2Vec ablation arm. |
| [`figures/`](figures/) | Figures 1 to 14 as PNG and vector PDF, at their manuscript numbers. |
| [`results/`](results/) | The forty-eight-row result table, the per-configuration metrics, the per-class derivation and Tables 5 to 10 as CSV and XLSX. |
| [`datasets.md`](datasets.md) | Every dataset and model file, with its size and its link. |

## The four representations in one line each

- **TF-IDF**: 5,000 features, 1-2 grams, fitted on the training partition only.
- **Frozen ARBERT**: `UBC-NLP/ARBERT` used as a fixed encoder, with three poolings (unmasked mean,
  masked mean, CLS).
- **Fine-tuned ARBERT, full corpus**: the same encoder fine-tuned on the 73,868 training rows, three
  seeds (42, 7, 2024), best checkpoint by validation accuracy.
- **Fine-tuned ARBERT, 20 per cent pilot**: an earlier run on a fifth of the corpus, kept for the
  record. Nothing in the paper rests on it.

## What is not in the repository

GitHub refuses files over 100 MB. The corpus CSV (302 MB) and the fine-tuned checkpoints (about
1.3 GB) are therefore on Kaggle, and the document embeddings (several GB) are regenerated rather than
shipped. [`datasets.md`](datasets.md) names each one, its size and where it lives; where a file is
too large, the folder README links to it instead of listing a path that does not exist.

## Corpus at a glance

111,728 rows as distributed; 2,939 carry no text, leaving 108,789 usable rows; 3,263 exact duplicates
removed leaves 105,526 documents (Culture 13,394, Diverse 15,965, Economy 13,694, Politics 19,779,
Sports 42,694); stratified 70/15/15 with `random_state=42` gives 73,868 training, 15,829 validation
and 15,829 test; the test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`. The full account is in
[`corpus-deduplicated-105526/README.md`](corpus-deduplicated-105526/README.md).

## Citation

If you use this code, please cite the paper.
