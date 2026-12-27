# A Controlled Comparison of TF-IDF, Frozen ARBERT and Fine-Tuned ARBERT Representations for Modern Standard Arabic Text Classification

Material released with the manuscript *A Controlled Comparison of TF-IDF, Frozen ARBERT and Fine-Tuned ARBERT Representations for Modern Standard Arabic Text Classification*. The study compares TF-IDF, frozen ARBERT, fine-tuned ARBERT and a frozen AraBERT v2 arm for five-class Modern Standard Arabic news classification.

## Start here

[`pipeline/pipeline-arbert-end-to-end.ipynb`](pipeline/pipeline-arbert-end-to-end.ipynb) gives an overview of the corpus, the split, the classifier bank and the metrics. The AraBERT v2 arm's code is the Kaggle notebook linked from [`arabert-v2-arm/README.md`](arabert-v2-arm/README.md); its sixteen-row table is in this repository.

[`REPRODUCE.md`](REPRODUCE.md) maps every table and figure to its result file, its producer and the Kaggle run behind it.

## Index

| Directory | What it contains |
| --- | --- |
| [`corpus-deduplicated-105526/`](corpus-deduplicated-105526/) | The deduplicated corpus and its split, build and verification notebooks/scripts, audits, summary statistics and length analyses. |
| [`1-tfidf/`](1-tfidf/) | TF-IDF vectorization and classifier notebooks behind paper Table 9, plus stored results and predictions. |
| [`2-frozen-arbert/`](2-frozen-arbert/) | Frozen ARBERT evaluation notebooks behind paper Table 10 and the pooling comparison. |
| [`3-finetuned-full-corpus/`](3-finetuned-full-corpus/) | Three-seed fine-tuning and evaluation notebooks behind paper Table 11, plus per-seed training reports. |
| [`arabert-v2-arm/`](arabert-v2-arm/) | The sixteen-row frozen AraBERT v2 table for paper Table 12, and the Kaggle notebook that writes it. |
| [`4-finetuned-20-percent-pilot/`](4-finetuned-20-percent-pilot/) | The earlier 20 per cent pilot, which is separate from this paper's full-corpus results. |
| [`figures/`](figures/) | The manuscript figures, in paper order under `figures/manuscript/`. The caption-to-file map is in [`figures/README.md`](figures/README.md). |
| [`statistical-analysis/`](statistical-analysis/) | The re-fit notebook for the best-configuration confusion matrices, ROC curves, bootstrap intervals and paired tests. |
| [`results/`](results/) | Result files and the table outputs, mapped to Tables 8 to 20 in [`results/README.md`](results/README.md). |
| [`predictions/`](predictions/) | Per-document predictions: the 28 per-document arrays behind Figures 14 and 15, one int8 array per configuration, aligned to `producers/tables/y_test.npy`; the three SVM arrays among them also feed Table 19. |
| [`producers/`](producers/) | Figure and table producer scripts, their inputs and the map to the manuscript's numbering. |
| [`ablation/`](ablation/) | The preprocessing ablation behind Table 20. |
| [`analysis/`](analysis/) | The separability and alpha-sensitivity analysis behind Figure 18. |
| [`datasets/`](datasets/) | The published embeddings dataset build. |
| [`external-check-sanad/`](external-check-sanad/) | The external check on a second Arabic corpus. |
| [`word2vec-arm/`](word2vec-arm/) | The Word2Vec arm on the paper split. |
| [`archive/`](archive/) | What the submitted version reported and the revised manuscript no longer does. |
| [`datasets.md`](datasets.md) | Links, sizes and notes for datasets, model files and large artifacts. |

## Results provenance

`producers/tables/build_tables.py` generates Tables 9–11 and 14–18 from the committed result files and the saved predictions. Table 12 is the AraBERT v2 CSV in `arabert-v2-arm/`, Table 13 the Euclidean-KNN reference row, Table 19 the committed McNemar CSV, and Table 20 the ablation matrix. [`REPRODUCE.md`](REPRODUCE.md) carries the full map, including the two McNemar producers and the bootstrap notebook behind Figures 14 and 15.

Figure 5 is an illustration assembled from preprocessing output; it has no data-plot producer.

## Kaggle notebooks behind the paper results

| Paper stage / local paper outputs | What it produces | Kaggle notebook URL(s) | Local repository notebook(s) |
|---|---|---|---|
| Deduplicated corpus and split | The 105,526-document corpus and the fixed train/validation/test split. | [build-deduplicated-corpus-with-splits](https://www.kaggle.com/code/ahmedresha/build-deduplicated-corpus-with-splits) | `corpus-deduplicated-105526/build/build-deduplicated-corpus-with-splits.ipynb` |
| Corpus description, Figures 2–4 | Class counts, document lengths and the descriptive corpus figures. | [EDA on the deduplicated corpus](https://www.kaggle.com/code/ahmedresha/eda-on-the-deduplicated-corpus) | `corpus-deduplicated-105526/eda/eda-on-the-deduplicated-corpus.ipynb` |
| Figure 4 histogram variants | The Figure 4 histogram layouts explored while settling the final version. | [EDA figure04 two variants](https://www.kaggle.com/code/ahmedresha/eda-figure04-two-variants); [EDA histograms full range](https://www.kaggle.com/code/ahmedresha/eda-histograms-full-range); [EDA figures two-row histograms](https://www.kaggle.com/code/ahmedresha/eda-figures-two-row-histograms); [EDA figures with class names](https://www.kaggle.com/code/ahmedresha/eda-figures-with-class-names); [figure04 axis extremes](https://www.kaggle.com/code/ahmedresha/figure04-axis-extremes); [figure04 bin counts](https://www.kaggle.com/code/ahmedresha/figure04-bin-counts) | `corpus-deduplicated-105526/eda/eda-on-the-deduplicated-corpus.ipynb` |
| Duplicate, near-duplicate and label audits | Duplicate groups, near-duplicate checks and label/split diagnostics. | [audit duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-duplicate-documents); [audit near duplicate documents](https://www.kaggle.com/code/ahmedresha/audit-near-duplicate-documents); [audit labels](https://www.kaggle.com/code/ahmedresha/audit-labels) | `corpus-deduplicated-105526/audit/audit-duplicate-documents.ipynb`; `corpus-deduplicated-105526/audit/audit-near-duplicate-documents.ipynb`; `corpus-deduplicated-105526/audit/audit-labels.ipynb` |
| TF-IDF vectorizer artifact | The fitted vectorizer and its configuration used by the TF-IDF arm. | [build TF-IDF vectorizer artifact](https://www.kaggle.com/code/ahmedresha/build-tfidf-vectorizer-artifact) | `1-tfidf/build/build-tfidf-vectorizer-artifact.ipynb` |
| Main TF-IDF and frozen classical evaluation, Tables 9–13 inputs | The classical metrics and the KNN rows. This notebook builds no vectorizer and retrains nothing: it consumes the `predictions.json` written by the TF-IDF and frozen full-corpus notebook. Its test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`. | [evaluation classical ML and DL frozen and TF-IDF](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-frozen-and-tf-idf); source of the TF-IDF and frozen classical predictions: [evaluation classical ML and DL TF-IDF first run](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-and-dl-tf-idf-first-run) | `1-tfidf/classical/evaluation-classical-ml-and-dl-tf-idf-first-run.ipynb`; `2-frozen-arbert/deep/evaluation-dl-frozen-neural-predictions.ipynb`; `3-finetuned-full-corpus/classical/evaluation-classical-ml-and-dl-frozen-and-tf-idf.ipynb`; `1-tfidf/classical/arbert-tfidf-frozen-fullcorpus.ipynb`, the producing notebook's stored source with its outputs |
| TF-IDF neural bank | Seven neural architectures on the TF-IDF representation. | [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus) | version 2 of this notebook is the source of the seven neural rows; [`archive/tfidf_neural_failed/`](archive/tfidf_neural_failed/) holds the export whose run failed |
| Frozen ARBERT neural bank and prediction export | The frozen neural classifier grid and its per-document predictions. | [evaluation DL frozen neural predictions](https://www.kaggle.com/code/ahmedresha/evaluation-dl-frozen-neural-predictions) | `2-frozen-arbert/deep/evaluation-dl-frozen-neural-predictions.ipynb` |
| Pooling comparison | CLS, unmasked mean and masked mean, with the paired comparison. | [evaluation pooling comparison](https://www.kaggle.com/code/ahmedresha/evaluation-pooling-comparison); [ARBERT pooling full corpus CPU](https://www.kaggle.com/code/ahmedresha/arbert-pooling-full-corpus-cpu) | [`archive/pooling_comparison/`](archive/pooling_comparison/) |
| Full-corpus fine-tuning and embedding extraction, three seeds | Trains the three fine-tuned ARBERT seeds and writes the embeddings. | [train fine-tuned ARBERT full corpus three seeds](https://www.kaggle.com/code/ahmedresha/train-fine-tuned-arbert-full-corpus-three-seeds) | `3-finetuned-full-corpus/training/train-fine-tuned-arbert-full-corpus-three-seeds.ipynb` |
| Fine-tuned classical results, Tables 11 and 13 and the saved predictions | The fine-tuned SVM, the elastic-net logistic member and the cosine KNN across the three seeds. | [evaluation classical ML SVM CPU check](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-svm-cpu-check); [evaluation elasticnet logistic finetuned seed42](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed42), [seed7](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed7), [seed2024](https://www.kaggle.com/code/ahmedresha/evaluation-elasticnet-logistic-finetuned-seed2024); the submitted version's regression fit: [evaluation classical ML ElasticNet finetuned CPU](https://www.kaggle.com/code/ahmedresha/evaluation-classical-ml-elasticnet-finetuned-cpu) | `3-finetuned-full-corpus/classical/evaluation-classical-ml-svm-cpu-check.ipynb`; the submitted version's regression fit is in [`archive/elasticnet_regression/`](archive/elasticnet_regression/) |
| Fine-tuned neural bank, three seeds | Seven neural architectures on each of the three fine-tuned seeds. | [evaluation DL fine-tuned ARBERT three seeds](https://www.kaggle.com/code/ahmedresha/evaluation-dl-fine-tuned-arbert-three-seeds) | `3-finetuned-full-corpus/deep/evaluation-dl-fine-tuned-arbert-three-seeds.ipynb` |
| Frozen AraBERT v2 arm, Table 12 | The sixteen-classifier frozen AraBERT v2 table. | [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen) | `arabert-v2-arm/README.md` points at the notebook |
| Bootstrap intervals, Figures 14–15 | Per-configuration accuracy with its 95 per cent percentile bootstrap interval, and the per-document predictions as JSON. | [evaluation bootstrap available configs](https://www.kaggle.com/code/ahmedresha/evaluation-bootstrap-available-configs) | the producer is `producers/figures/fig14_15_manuscript.py` |
| Preprocessing ablation, Table 20 | Four preprocessing variants for TF-IDF and frozen ARBERT, six classifiers per group, plus the group means. | [ablation preprocessing variants](https://www.kaggle.com/code/ahmedresha/ablation-preprocessing-variants) | `ablation/ablation-preprocessing-variants.ipynb`; the refits that produced the raw, normalised and stop-word-removed arrays: `ablation/frozen-svm-refit-raw-norm-nostop.ipynb`; the stemming refit: `ablation/frozen-svm-refit-stem.ipynb`; the environment probe: `ablation/environment-probe.ipynb` |
| McNemar comparisons, Table 19 | Fixed-SVM pairwise McNemar comparisons with Holm correction. | no notebook needed: the committed CSV is regenerated from the saved prediction arrays and `y_test` | `statistical-analysis/figures-confusion-matrices-and-roc.ipynb`; `producers/tables/mcnemar_table20.py` |
| Confusion matrices and ROC, Figures 16–17 | Best-configuration confusion matrices and one-versus-one-rest ROC curves. | [figures confusion matrices and ROC](https://www.kaggle.com/code/ahmedresha/figures-confusion-matrices-and-roc) | `statistical-analysis/figures-confusion-matrices-and-roc.ipynb`; `producers/figures/fig16_17_confusion_and_roc.py` |
| External SANAD validation | One-seed external check over the three representations, with the per-document predictions and the McNemar tests. | [evaluation SANAD check predictions McNemar](https://www.kaggle.com/code/ahmedresha/evaluation-sanad-check-predictions-mcnemar) | `external-check-sanad/evaluation-sanad-check-predictions-mcnemar_v5.ipynb` |
| Word2Vec arm | CBOW and skip-gram on the paper split, outside the main comparison. | [ARBERT Word2Vec arm full corpus](https://www.kaggle.com/code/ahmedresha/arbert-word2vec-arm-full-corpus) | `word2vec-arm/arbert-word2vec-arm-full-corpus.ipynb` |
| Figure 18 projection and the alpha analysis | The separability analysis and the frozen/fine-tuned projection. | [analysis probe separability alpha](https://www.kaggle.com/code/ahmedresha/analysis-probe-separability-alpha); [ARBERT Figure 18 PCA t-SNE Coordinates](https://www.kaggle.com/code/ahmedresha/arbert-figure-18-pca-t-sne-coordinates) | `analysis/analysis-probe-separability-alpha.ipynb` |
| Truncation and subword-count analysis | Truncation share and the subword recount. | [truncation share full corpus](https://www.kaggle.com/code/ahmedresha/truncation-share-full-corpus); [ARBERT truncation subword recount](https://www.kaggle.com/code/ahmedresha/arbert-truncation-subword-recount) | `corpus-deduplicated-105526/eda/eda-on-the-deduplicated-corpus.ipynb`; `corpus-deduplicated-105526/truncation/truncation_token_counts.py` |

## Large artifacts

The corpus, the checkpoints and the embeddings are not stored here. [`datasets.md`](datasets.md) is the index of their external locations and says which artifacts the notebooks regenerate.

## Citation

If you use this code, please cite the paper.

## Licence

The code in this repository is released under the MIT licence; see [`LICENSE`](LICENSE). The figures in [`figures/`](figures/) and the derived tables in [`results/`](results/) are released under CC BY 4.0. The corpus is covered by neither: it is distributed under its own licence at the Mendeley record linked from [`datasets.md`](datasets.md). The copies of the notebooks published on Kaggle carry the Apache 2.0 licence that Kaggle applies to public notebooks; that licence covers those published copies, and the versions in this repository remain MIT.
