# 2 - Frozen ARBERT representation

Paper: Table 10, and the frozen series of Figures 8, 10, 11 and 12.

`UBC-NLP/ARBERT` used as a fixed encoder: no fine-tuning, the encoder weights untouched, three poolings
(unmasked mean, masked mean, CLS) with masked mean reported as the main setting.

The frozen encoder and the embeddings are not stored here: [`../datasets.md`](../datasets.md) links the
encoder and says why the embeddings are regenerated rather than shipped.

## Notebooks

| Notebook | What it produced |
| --- | --- |
| `deep/evaluation-dl-frozen-neural-predictions.ipynb` | The seven neural architectures on the frozen embeddings, with the predicted test labels dumped for the paired tests. |

The frozen classical rows come from the classical bank notebook in
[`../1-tfidf/classical/`](../1-tfidf/classical/), which builds both representations in one pass.

The classifier bank and its preprocessing are in [`../1-tfidf/classifier_bank.json`](../1-tfidf/classifier_bank.json).

## Results

`results/README.md` says where this representation's rows sit in the master result file.

## What it feeds in the paper

The frozen-ARBERT rows of the representation-by-classifier table and the frozen arm of the paired tests
against the fine-tuned representation. The masked-mean pooling the arm uses is the setting the method
reports; the earlier three-pooling comparison is in [`../archive/pooling_comparison/`](../archive/pooling_comparison/).
