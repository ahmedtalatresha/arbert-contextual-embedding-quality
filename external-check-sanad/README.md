# External check on SANAD

Paper: Section 4.8 (the external check).

A limited external check of the paper's central comparison on a different Arabic corpus: one seed,
three arms (TF-IDF, frozen ARBERT, fine-tuned ARBERT), one downstream architecture, the same protocol.

`evaluation-external-sanad-check.ipynb` is the whole run.

## Corpus

SANAD, public on Kaggle; [`../datasets.md`](../datasets.md) carries the link. It is not redistributed
here.

## Status

The rerun (Kaggle version 5 of evaluation-sanad-check-predictions-mcnemar) is in progress; its predictions, metrics and McNemar test will be committed here when it finishes.
