# Figures 17 and 18: confusion matrices and the statistical comparison

Figure 17 - confusion matrices for the leading configuration of each representation.
Figure 18 - the statistical comparison: paired tests across representations, with the intervals the
paper reports.

**The rendered files are not in this folder yet.** Figures 15 to 18 - bootstrap intervals, the forest
plot, the confusion matrices and the per-class precision and recall - come from the statistics
notebook and will arrive as a new version of the results package, then be committed here as PNG and
PDF. When they land, this README names each file and the result file it was drawn from.

What they are drawn from: the prediction dumps and metric files in
[`../3-finetuned-full-corpus/results/`](../3-finetuned-full-corpus/results/),
[`../2-frozen-arbert/results/`](../2-frozen-arbert/results/) and [`../1-tfidf/results/`](../1-tfidf/results/),
combined by the figures notebook. The test set is fixed, so a confusion matrix is comparable across
representations only when it is drawn from the same partition: fingerprint
`abf0ba482bcefdc4d71a116d68101b7f`.
