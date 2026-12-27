# End-to-end pipeline

Paper: Sections 3 and 4 (method and experimental design).

`pipeline-arbert-end-to-end.ipynb` is the whole study in one notebook: corpus and split, the three
representations, the classifier bank, the metrics. One configuration block, every stage in run order,
and explicit guards that assert the split the notebook consumes is the split on disk.

It is the entry point if you want to read one file instead of following the folders.

## What it needs

- the corpus CSV from [`../datasets.md`](../datasets.md), mounted at the path in the config block;
- `UBC-NLP/ARBERT` from Hugging Face, for the frozen and fine-tuned representations;
- the fine-tuned checkpoints from [`../datasets.md`](../datasets.md) for the fine-tuned arm.

A full run is hours of GPU time. The per-representation folders carry the notebooks that produced
each table directly, which is the cheaper way to reproduce a single row.
