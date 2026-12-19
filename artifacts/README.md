# Artifacts: the TF-IDF representation

`tfidf_vectorizer.pkl` is the fitted scikit-learn `TfidfVectorizer` used for the TF-IDF arm:
5,000 features, 1-2 grams, fitted on the 73,868 training rows only, then applied unchanged to the
validation and test rows. Transforming the same text gives the same matrix.

`vectorizer_config.json` records the settings, the fitted matrix shape (73,868 x 5,000), the density
(0.0264), the vocabulary size and the corpus it was fitted on.

This folder mirrors the public Kaggle package
[ahmedresha/arbert-tfidf-representation](https://www.kaggle.com/datasets/ahmedresha/arbert-tfidf-representation),
which also carries the notebooks for this arm and its per-run result files.

## What it feeds in the paper

The TF-IDF rows of the representation comparison: the nine classical classifiers on TF-IDF, the seven
neural architectures on the same vectors, and the accuracy-versus-F1 and distribution plots drawn from
those results.
