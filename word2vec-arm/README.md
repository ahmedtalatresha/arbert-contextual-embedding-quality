# Word2Vec arm

Paper: the Word2Vec rows of Table 14.

An arm outside the paper's main comparison: CBOW and skip-gram vectors on the same partition,
evaluated with the sixteen classifiers of the other arms; the run also fits the Euclidean KNN and the
elastic-net regression, which the paper does not report.

`arbert-word2vec-arm-full-corpus.ipynb` is the full-corpus run on the paper split.

## Results

[`../producers/tables/word2vec_table.csv`](../producers/tables/word2vec_table.csv), which Table 14 reads,
holds 18 rows per variant; the paper's sixteen are all of them except those two. The paper's main
comparison does not depend on this arm.
