# Figures 1 to 19

Figures 1 to 14 and 19 live here, at their manuscript numbers, as PNG (1200 dpi) and vector PDF.
Figures 15 to 18 are drawn by the producers and land with the statistics notebook; see below. Two files
are PNG only: Figure 5 is a screenshot-style illustration of the preprocessing rather than a plotted
chart, and Figure 19 has no vector original yet.

| File | Manuscript | Caption |
| --- | --- | --- |
| `figure01.png`, `figure01.pdf` | Figure 1 | Overall architecture of the proposed framework |
| `figure02.png`, `figure02.pdf` | Figure 2 | Documents per class in the deduplicated corpus |
| `figure03.png`, `figure03.pdf` | Figure 3 | Distribution of document lengths by class |
| `figure04.png`, `figure04.pdf` | Figure 4 | Length histogram, log-scale axis |
| `figure05.png` | Figure 5 | Preprocessing example, before and after |
| `figure06.png`, `figure06.pdf` | Figure 6 | Stratified partitioning of the corpus |
| `figure07.png`, `figure07.pdf` | Figure 7 | The three feature-extraction pipelines |
| `figure08.png`, `figure08.pdf` | Figure 8 | Ranked test accuracy for all 48 configurations |
| `figure09.png`, `figure09.pdf` | Figure 9 | Mean accuracy and macro-F1 over the seven neural classifiers |
| `figure10.png`, `figure10.pdf` | Figure 10 | Best, mean and weakest accuracy by representation |
| `figure11.png`, `figure11.pdf` | Figure 11 | Top five classifiers under each representation |
| `figure12.png`, `figure12.pdf` | Figure 12 | Accuracy minus macro-F1 for all 48 configurations |
| `figure13.png`, `figure13.pdf` | Figure 13 | Accuracy distribution across classifiers |
| `figure14.png`, `figure14.pdf` | Figure 14 | Metric profile of the best configuration |
| `figure19.png` | Figure 19 | Two-dimensional projection of the frozen and fine-tuned representations |

Figures 15 to 18 are not in this folder. The bootstrap intervals, the forest plot, the confusion
matrices and the ROC comparison are drawn by [`../producers/figures/`](../producers/figures/) from the
numbers the statistics notebook in
[`../figures-17-18-confusion-matrices-and-statistical-comparison/`](../figures-17-18-confusion-matrices-and-statistical-comparison/)
computes.

### Figure 19

`figure19.png` is the output of cell 8 of
[`../analysis/analysis-probe-separability-alpha.ipynb`](../analysis/analysis-probe-separability-alpha.ipynb),
the notebook that also computes the silhouette, Davies-Bouldin and linear-probe values quoted with it.
It is 10,945 by 5,181 pixels: the notebook's 9.2 by 4.4 inch figure saved at 1200 dpi with a tight
bounding box, copied here as it was written, not re-rendered. The notebook names its output
`figure_projection_2d`; the file here carries the manuscript's figure number instead.

It cannot currently be regenerated from the published data. The frozen embedding file in the Kaggle
dataset is truncated at exactly 440,401,920 bytes, 420 MiB to the byte, and opens as a corrupt archive,
so the notebook cannot be run end to end from what is published. A vector PDF will follow if the
embeddings are re-uploaded. None is committed now: the only PDF that exists was rasterised from this
PNG, and publishing it as a vector original would misrepresent it.

Figures 1, 6 and 7 are schematics drawn by their own scripts in
[`../producers/figures/`](../producers/figures/). Figures 2, 3 and 4 are drawn from `eda_stats.json` in
the corpus folder. Figures 8 to 14 are drawn from
[`../results/all_results_full_corpus.csv`](../results/all_results_full_corpus.csv) by the scripts in
[`../producers/figures/`](../producers/figures/).
