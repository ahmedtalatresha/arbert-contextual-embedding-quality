# Optimizing Contextual Embedding Quality

Material released with the manuscript *Optimizing Contextual Embedding Quality* (MDPI *Computers*,
manuscript computers-4793413): a controlled comparison of TF-IDF, frozen ARBERT and fine-tuned ARBERT
representations across sixteen classical and neural classifiers for 5-class Modern Standard Arabic
news classification.

## Start here

[`pipeline/pipeline-arbert-end-to-end.ipynb`](pipeline/pipeline-arbert-end-to-end.ipynb) is an overview
of the whole path in one file: corpus and split, the three representations, the classifier bank, the
metrics, every stage in run order.

It is an overview, not the source of the results. **The numbers reported in the paper come from the
per-representation notebooks listed below, not from this notebook.** Read it to see the shape of the
study; run the notebooks in `1-tfidf/`, `2-frozen-arbert/` and `3-finetuned-full-corpus/` to reproduce
the tables.

## Index

| Directory | What it produces |
| --- | --- |
| [`corpus-deduplicated-105526/`](corpus-deduplicated-105526/) | The deduplicated corpus and its partition: `build/build-deduplicated-corpus-with-splits.ipynb` builds the corpus and the split; `build_split.py` verifies it. Also `split.json` and the indices, the three audits in `audit/`, the statistics in `eda_stats.json` and the notebook in `eda/` behind figures 2 to 4, and the truncation counts in `truncation/`. |
| [`1-tfidf/`](1-tfidf/) | The TF-IDF representation. `build/build-tfidf-vectorizer-artifact.ipynb` fits the vectorizer in `tfidf_vectorizer.pkl`; `classical/evaluation-classical-ml-and-dl-tf-idf-first-run.ipynb` contributes the nine classical rows of Table 5, and the frozen classical rows in the same pass; `deep/evaluation-dl-tfidf-neural-predictions.ipynb` contributes the seven neural rows of Table 5 and the predicted labels used in the paired tests. The sixteen rows are assembled into `table05_tfidf_classical.csv`, whose name is historical and whose content is the whole table. |
| [`2-frozen-arbert/`](2-frozen-arbert/) | The frozen-ARBERT representation. `deep/evaluation-dl-frozen-neural-predictions.ipynb` contributes the seven neural rows of Table 6 (`table06_frozen_sixteen.csv`) and the prediction dump; the nine classical rows of Table 6 come from the classical notebook in `1-tfidf/classical/`, which builds both representations in one pass; `pooling/evaluation-pooling-comparison.ipynb` produces the three-pooling comparison. |
| [`3-finetuned-full-corpus/`](3-finetuned-full-corpus/) | The fine-tuned representation behind the paper's numbers. `training/train-fine-tuned-arbert-full-corpus-three-seeds.ipynb` trains the three seeds and writes the checkpoints and embeddings; `classical/` contributes the classical rows of Table 7 (`table07_finetuned_sixteen.csv`), that is the bank, the SVM and the elastic-net pair on the three seed sources; `deep/evaluation-dl-fine-tuned-arbert-three-seeds.ipynb` contributes the seven neural rows of Table 7, with the seed means and standard deviations. |
| [`4-finetuned-20-percent-pilot/`](4-finetuned-20-percent-pilot/) | The 20 per cent pilot: its original fine-tuning and evaluation notebooks. |
| [`figures/`](figures/) | Figures 1 to 14 and 19 at their manuscript numbers, as PNG and vector PDF, except Figures 5 and 19, which are PNG only. Figures 15 to 18 live with the statistics notebook. |
| [`figures-17-18-confusion-matrices-and-statistical-comparison/`](figures-17-18-confusion-matrices-and-statistical-comparison/) | `figures-confusion-matrices-and-roc.ipynb`, which produces the confusion matrices and the ROC comparison; the rendered files land here when the statistics run finishes. |
| [`results/`](results/) | The forty-eight-row result table, the per-configuration metrics, and Tables 5 to 11 as CSV (Tables 5 to 10 also as XLSX), built by [`producers/tables/build_tables.py`](producers/tables/build_tables.py); `read-results-tables.ipynb` reads them back. |
| [`producers/`](producers/) | The scripts that draw every figure and build every table, with [`producers/README.md`](producers/README.md) mapping each figure to its script and its input. |
| [`ablation/`](ablation/) | The preprocessing ablation. |
| [`analysis/`](analysis/) | The separability and alpha-sensitivity probe, which also draws Figure 19 and computes the silhouette, Davies-Bouldin and linear-probe values quoted with it. |
| [`datasets/`](datasets/) | The build of the published embeddings dataset. |
| [`pipeline/`](pipeline/) | The end-to-end overview named at the top. |
| [`external-check-sanad/`](external-check-sanad/) | The external check of the central comparison on a second Arabic corpus. |
| [`word2vec-arm/`](word2vec-arm/) | The Word2Vec ablation arm on the paper split. |
| [`datasets.md`](datasets.md) | Every dataset, model file and large artifact, with its size and its link. |

## Producers: the code behind every table and figure

[`producers/`](producers/) holds the scripts that draw the figures and build the tables, and
[`producers/README.md`](producers/README.md) maps every figure to its script and its input.
`producers/tables/build_tables.py` builds Tables 5 to 11 from the result files in `results/` and the
stored per-document predictions, and its output is byte-identical to the committed CSVs.

The manuscript is the reference, and the CSVs follow it. Where a committed table and the paper
disagreed, the table was corrected to the paper: five of them in the commit that added this directory,
and Table 11, the per-class precision, recall and F1 of the winning configuration of each
representation, was derived for the first time.

Figure 5 is the one artefact with no producer, and it will not get one: it is an illustration assembled
from preprocessing output, not a plot of data, so there is no script that regenerates it.

Anyone re-running the figure scripts should know that `fig09_10_14_mean_and_profile.py` still contains
the notebook-era versions of figures 8, 12 and 13, and that `fig11_top5_by_representation.py` writes an
old figure 8 at its end. Neither may be run to regenerate those figures; the figure 8 to ship is the
one from `fig08_ranked_accuracy.py`.

## The corpus build: which artefact is authoritative

`corpus-deduplicated-105526/build/build-deduplicated-corpus-with-splits.ipynb` is the builder: it reads
the raw corpus file inside Kaggle, drops the rows with no text, removes the exact duplicates, writes
the deduplicated corpus and draws the stratified 70/15/15 split.

`corpus-deduplicated-105526/build_split.py` is the verification step, not an alternative builder: it
rebuilds the indices from the distributed CSV, asserts the three split sizes and the test fingerprint,
and writes the index files committed here. If the two ever disagree, the assertion fails.

## The 20 per cent pilot

`4-finetuned-20-percent-pilot/` belongs to the separate pilot study that preceded this paper. It feeds
nothing in this paper: no reported table or figure depends on it.

## What is not in the repository

GitHub refuses files over 100 MB. The corpus (288 MB), the three-seed checkpoints (1.8 GB) and the
document embeddings (several GB) are therefore not stored here: the corpus and the checkpoints are on
Kaggle and the embeddings are regenerated by the notebooks. [`datasets.md`](datasets.md) is the single
place where those links live.

## Corpus at a glance

111,728 rows as distributed; 2,939 carry no text, leaving 108,789 usable rows; 3,263 exact duplicates
removed leaves 105,526 documents; stratified 70/15/15 with `random_state=42` gives 73,868 training,
15,829 validation and 15,829 test; the test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`. The
full account is in [`corpus-deduplicated-105526/README.md`](corpus-deduplicated-105526/README.md).

## Citation

If you use this code, please cite the paper.
