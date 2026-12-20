# Frozen AraBERT v2 arm

The arm uses `aubmindlab/bert-base-arabertv02` as a frozen encoder, without fine-tuning. Its code is in the private Kaggle notebook: [AraBERT v2 arm](https://www.kaggle.com/code/ahmedresha/notebookb2c585282f). The notebook is not included in this repository because a faithful `.ipynb` export was unavailable. The committed Kaggle version has no output files.

[`table_frozen_arabertv02_sixteen.csv`](table_frozen_arabertv02_sixteen.csv) is the sixteen-row results table for this directory.

## Results

Mean accuracy is 93.80%. LSTM is the top classifier at 96.59%; ElasticNet regression is the bottom at 71.77%. The ElasticNet logistic variant was not run.
