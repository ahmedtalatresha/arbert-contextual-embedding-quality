# 1 - TF-IDF representation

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
| `deep/evaluation-dl-tfidf-neural-predictions.ipynb` | The seven neural architectures on the same TF-IDF vectors, 30 epochs each, with the predicted test labels dumped for the paired significance tests. |

## Results

`results/README.md` says where this representation's rows sit in the master result file.

## What it feeds in the paper

The TF-IDF rows of the representation-by-classifier table, the TF-IDF series in the mean-accuracy and
accuracy-against-F1 figures, and the TF-IDF arm of the paired tests.
