# Results: fine-tuned ARBERT, full corpus

**The per-run result files are not in this folder yet.** They are being handed over as a public
Kaggle dataset and will be committed here.

What belongs here:

| File group | Contents |
| --- | --- |
| classifier bank table | one row per (pooling, classifier): validation accuracy, test accuracy, macro-F1, precision and recall, fit time |
| seed replicates | the same rows per seed, with mean and standard deviation (fine-tuned folders) |
| prediction dumps | the predicted test labels per configuration, for the paired significance tests |
| run logs | the timestamped log of the run, including the split assertion and the test fingerprint |

Every file is small - kilobytes to a few hundred kilobytes. Only the embeddings are large, and those
are regenerated rather than shipped; see [`../../datasets.md`](../../datasets.md).
