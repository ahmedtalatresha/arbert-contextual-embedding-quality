# Frozen AraBERT v2 arm

Paper: Table 12, and the AraBERT v2 row of Table 14.

The arm uses `aubmindlab/bert-base-arabertv02` as a frozen encoder, without fine-tuning. Its code is
the Kaggle notebook [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen),
which writes this directory's CSV.

[`table12_frozen_arabertv02_sixteen.csv`](table12_frozen_arabertv02_sixteen.csv) is the sixteen-row
results table for this arm, behind paper Table 12.

## Results

Over the sixteen classifiers of the bank, mean accuracy is 95.32% with a standard deviation of 2.52
(minimum 85.77% for the decision tree, maximum 96.58% for BiGRU) and mean macro-F1 is 94.09% with a
standard deviation of 3.06. The CSV also carries two variants the paper does not print in the bank, the
Euclidean KNN and the elastic-net regression with rounded predictions; `producers/tables/build_tables.py`
drops those two before it builds Table 14.

`results.json` holds the same run as the notebook writes it: accuracy, macro-F1, wall clock and the
estimator settings for every configuration.
