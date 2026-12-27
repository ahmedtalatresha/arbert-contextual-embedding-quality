# Frozen AraBERT v2 arm

Paper: Table 12, and the AraBERT v2 row of Table 14.

The arm uses `aubmindlab/bert-base-arabertv02` as a frozen encoder, without fine-tuning. Its code is
the Kaggle notebook [evaluation AraBERT v2 sixteen classifiers frozen](https://www.kaggle.com/code/ahmedresha/evaluation-arabert-v2-sixteen-classifiers-frozen),
which writes this directory's CSV.

[`table12_frozen_arabertv02_sixteen.csv`](table12_frozen_arabertv02_sixteen.csv) is the sixteen-row
results table for this arm, behind paper Table 12.

## Results

Mean accuracy over the sixteen classifiers is 93.80%. LSTM is the top classifier at 96.59%, MLP next
at 96.47%; the elastic-net regression with rounded predictions is the bottom at 71.77%.
