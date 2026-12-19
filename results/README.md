# Results files

**The per-run result files are not in the repository yet.** They are being handed over from the
analysis work. What belongs here, and what each file feeds:

| File group | Contents | Feeds |
| --- | --- | --- |
| classifier bank tables | one row per (representation, pooling, classifier): validation accuracy, test accuracy, macro-F1, precision and recall, fit time | the representation-by-classifier table and Figures 8-14 |
| seed replicates | the same rows per seed (42, 7, 2024) for the fine-tuned sources, with mean and standard deviation | the seed-replicate table and the variance claim |
| prediction dumps | the predicted test labels per configuration, keyed by representation, pooling and classifier | the McNemar and paired-bootstrap tests |
| run logs | the timestamped log of each notebook run, including the split assertion and the test fingerprint | the reproducibility claims and the measured runtimes |

Every file is small (kilobytes to a few hundred kilobytes); only the embeddings are large, and those
are regenerated rather than shipped. See [`../datasets.md`](../datasets.md).
