# Results for this representation

Paper: the fine-tuned rows of Tables 6, 11 and 17.

The master result files live one level up, in [`../../results/`](../../results/), because every table
and figure in the paper spans all three representations and is drawn from the same file.
The sixteen fine-tuned rows of the master table are the `representation == finetuned` rows, each with its standard deviation over the three seeds.

| Where | What it holds |
| --- | --- |
| [`../../results/all_results_full_corpus.csv`](../../results/all_results_full_corpus.csv) | All 48 configurations; the rows for this representation are `representation == finetuned`. |
| [`../../results/tables/`](../../results/tables/) | Tables 8 to 20 as CSV. |
| [`../../results/metrics_classical_full.csv`](../../results/metrics_classical_full.csv) | The classical configurations recomputed from stored predicted labels. |

## Per-seed reports

`per_seed/train_seed42.json`, `train_seed7.json` and `train_seed2024.json` are the training reports of
the three fine-tuning seeds: epochs, wall clock, validation history and final test metrics.
