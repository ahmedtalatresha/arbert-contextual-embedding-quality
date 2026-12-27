# 3 - Fine-tuned ARBERT, full corpus

Paper: Table 11, Table 6 and the fine-tuned series of Figures 8, 10, 11 and 12.

The arm behind the paper's numbers: `UBC-NLP/ARBERT` fine-tuned on the full training split, 73,868
rows, three seeds (42, 7, 2024), 3 epochs, best checkpoint selected on validation accuracy. The split is
identical across seeds; only initialisation, dropout and batch order change.

The checkpoints are 1.8 GB and are not stored here: [`../datasets.md`](../datasets.md) links them.

## Notebooks

| Notebook | What it produced |
| --- | --- |
| `training/train-fine-tuned-arbert-full-corpus-three-seeds.ipynb` | The three fine-tuning runs and the fine-tuned embeddings per seed. The main result. |
| `classical/evaluation-classical-ml-and-dl-frozen-and-tf-idf.ipynb` | The classical bank on the three fine-tuned seed sources. |
| `classical/evaluation-classical-ml-svm-cpu-check.ipynb` | The linear SVM on the three seed sources, CPU session. |
| `classical/evaluation-classical-ml-elasticnet-finetuned-cpu.ipynb` | The two elastic-net models on the three seed sources, CPU session. |
| `deep/evaluation-dl-fine-tuned-arbert-three-seeds.ipynb` | The seven neural architectures on the three seed sources: the mean and standard deviation rows of the fine-tuned arm. |

The prediction dump used for the paired tests against the frozen representation is produced by
`../2-frozen-arbert/deep/evaluation-dl-frozen-neural-predictions.ipynb`. The earlier three-pooling
comparison is in [`../archive/pooling_comparison/`](../archive/pooling_comparison/).

`finetuning.json` holds the fine-tuning settings as coded, and the classifier bank and its preprocessing are in [`../1-tfidf/classifier_bank.json`](../1-tfidf/classifier_bank.json).

## Results

`results/README.md` says where this arm's rows sit in the master result file; `results/per_seed/` holds
the training report of each seed.
