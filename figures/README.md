# Figures

**The rendered figure files are not in the repository yet.** They are being handed over from the
analysis work and will be committed here as PNG (1200 dpi) and PDF (vector), one file per figure.

Where each figure comes from:

| Figure | Produced by |
| --- | --- |
| 1. Pipeline overview | redrawn schematic (matplotlib), not a data plot |
| 2. Class distribution | `code/revision/eda-on-the-deduplicated-corpus.ipynb` |
| 3. Document length distribution | `code/revision/eda-on-the-deduplicated-corpus.ipynb` |
| 4. Word-frequency / length EDA | `code/revision/eda-on-the-deduplicated-corpus.ipynb` |
| 5. Truncation share at 256 tokens | `code/revision/train-fine-tuned-arbert-full-corpus-three-seeds.ipynb` (run log) |
| 6. Stratified partitioning schematic | redrawn schematic from `corpus/split.json` |
| 7. The three representation pipelines | redrawn schematic |
| 8-14. Result plots (ranked accuracy, mean accuracy per representation, accuracy against macro-F1, distribution across the bank, per-class behaviour) | the result files in `results/`, plotted by the figures notebook |
| 15-16. Bootstrap and paired-test summaries | the result files in `results/` |

When the files land, this table gains a column with the exact filename for each row.
