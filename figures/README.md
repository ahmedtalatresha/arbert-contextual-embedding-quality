# Figures 1 to 14

Every figure at its manuscript number, as PNG (1200 dpi) and vector PDF. Figure 5 is PNG only: it is a
screenshot-style illustration of the preprocessing, not a plotted chart.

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

Figures 15 to 19 are not in this folder. Figures 15 to 18 - the bootstrap intervals, the forest plot,
the confusion matrices and the ROC comparison - are drawn by
[`../producers/figures/`](../producers/figures/) from the numbers the statistics notebook in
[`../figures-17-18-confusion-matrices-and-statistical-comparison/`](../figures-17-18-confusion-matrices-and-statistical-comparison/)
computes. Figure 19, the two-dimensional projection, is drawn by
[`../analysis/analysis-probe-separability-alpha.ipynb`](../analysis/analysis-probe-separability-alpha.ipynb),
which also computes the silhouette, Davies-Bouldin and linear-probe values quoted with it.

Figures 1, 6 and 7 are schematics drawn by their own scripts in
[`../producers/figures/`](../producers/figures/). Figures 2, 3 and 4 are drawn from `eda_stats.json` in
the corpus folder. Figures 8 to 14 are drawn from
[`../results/all_results_full_corpus.csv`](../results/all_results_full_corpus.csv) by the scripts in
[`../producers/figures/`](../producers/figures/).
