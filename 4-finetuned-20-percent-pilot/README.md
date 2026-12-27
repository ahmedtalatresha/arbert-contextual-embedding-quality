# 4 - Fine-tuned ARBERT, 20 per cent pilot

Paper: none. The pilot is outside the reported results.

An earlier run of the same experiment on a fifth of the corpus. **Nothing in the paper's reported
numbers comes from this folder.** It is kept because the two original notebooks live here, and because
the pilot checkpoint is the one that can be published as a single downloadable file.

## Checkpoint

| Item | Where |
| --- | --- |
| Pilot checkpoint | 602 MB, attached to this repository's release `v1.0-arbert-checkpoint`; the link is in [`../datasets.md`](../datasets.md). Fine-tuned on the 20 per cent sample, 10 epochs, best checkpoint by validation loss. |

## Notebooks

| Notebook | What it does |
| --- | --- |
| `training/fine-tuning-colab.ipynb` | The original Colab fine-tuning: 10 epochs, learning rate 2e-5, batch 8, weight decay 0.01, best checkpoint by validation loss. |
| `training/train-fine-tuned-arbert-20-percent-run.ipynb` | The revision's CPU-only continuation of the pilot run, starting from the pilot checkpoint. Kaggle page: [fine-tuned ARBERT 20% pilot (not paper results)](https://www.kaggle.com/code/ahmedresha/fine-tuned-arbert-20-pilot-not-paper-results). |
| `evaluation/arbert-finetuned-last-v3.ipynb` | The original Kaggle evaluation: the classifier bank on TF-IDF, frozen and pilot fine-tuned representations. |

The settings as coded are in [`../3-finetuned-full-corpus/finetuning.json`](../3-finetuned-full-corpus/finetuning.json) and [`../1-tfidf/classifier_bank.json`](../1-tfidf/classifier_bank.json).

## Results

`results/` carries the pilot's per-run result files; see its README.

## Status in the paper

None of the paper's reported numbers comes from the pilot. The full-corpus runs in
[`../3-finetuned-full-corpus/`](../3-finetuned-full-corpus/) supersede it.
