# 1 - TF-IDF representation

Lexical representation: 5,000 features, 1-2 grams, fitted on the 73,868 training rows only and then
applied unchanged to validation and test.

## Artifact

| File | What it is |
| --- | --- |
| `tfidf_vectorizer.pkl` | The fitted scikit-learn `TfidfVectorizer`. Transforming the same text gives the same matrix. |
| `vectorizer_config.json` | The settings, the fitted matrix shape (73,868 x 5,000), the density (0.0264), the vocabulary size, and the corpus it was fitted on. |
| `classifier_bank.json` | The classifier bank and its preprocessing. |

The same package is published on Kaggle as
[ahmedresha/arbert-tfidf-representation](https://www.kaggle.com/datasets/ahmedresha/arbert-tfidf-representation).

## Notebooks

| Notebook | What it produced |
| --- | --- |
| `classical/evaluation-classical-ml-and-dl-tf-idf-first-run.ipynb` | The classical bank on TF-IDF: the nine families that appear as the TF-IDF rows of the comparison table. |
| `classical/evaluation-classical-ml-and-dl-frozen-and-tf-idf.ipynb` | The continuation that completes the TF-IDF classical rows after the session limit. |
| `deep/evaluation-dl-tf-idf-full-corpus.ipynb` | The seven neural architectures on the same TF-IDF vectors, 30 epochs each. |
| `deep/evaluation-dl-tfidf-neural-predictions.ipynb` | The neural predictions on TF-IDF, dumped for the paired significance tests. |

## Results

`results/` carries the per-run result files for this representation. See its README for what belongs
there and what is still on its way.

## What it feeds in the paper

The TF-IDF rows of the representation-by-classifier table, the TF-IDF series in the mean-accuracy and
accuracy-against-F1 figures, and the TF-IDF arm of the paired tests.
