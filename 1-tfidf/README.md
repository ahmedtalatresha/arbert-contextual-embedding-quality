# 1 - TF-IDF representation

Paper: Table 9, and the TF-IDF series of Figures 8, 10, 11 and 12.

Lexical representation: 5,000 features, 1-2 grams, fitted on the 73,868 training rows only, then
applied unchanged to validation and test.

## Artifact

| File | What it is |
| --- | --- |
| `tfidf_vectorizer.pkl` | The fitted scikit-learn `TfidfVectorizer`. Transforming the same text gives the same matrix. |
| `vectorizer_config.json` | The settings, the fitted matrix shape (73,868 x 5,000), the density (0.0264), the vocabulary size and the corpus it was fitted on. |
| `classifier_bank.json` | The classifier bank and its preprocessing. |
| `build/build-tfidf-vectorizer-artifact.ipynb` | The notebook that fits the vectorizer and writes both files above. |

## Notebooks

| Notebook | What it produced |
| --- | --- |
| `classical/evaluation-classical-ml-and-dl-tf-idf-first-run.ipynb` | The classical bank on TF-IDF: the nine TF-IDF rows of the comparison table, and in the same pass the frozen-ARBERT classical rows. |
| `classical/evaluation-classical-ml-and-dl-frozen-and-tf-idf.ipynb` | The final full-corpus classical pass; its `predictions.json` carries the TF-IDF and frozen predictions behind Tables 9, 10 and 19. |
| [`../archive/tfidf_neural_failed/`](../archive/tfidf_neural_failed/) | The TF-IDF neural export whose run failed. The seven neural rows of Table 9 come from version 2 of [evaluation DL TF-IDF full corpus](https://www.kaggle.com/code/ahmedresha/evaluation-dl-tf-idf-full-corpus). |

## Results

`results/README.md` says where this representation's rows sit in the master result file.

## What it feeds in the paper

The TF-IDF rows of the representation-by-classifier table, the TF-IDF series in the mean-accuracy and
accuracy-against-F1 figures, and the TF-IDF arm of the paired tests.
