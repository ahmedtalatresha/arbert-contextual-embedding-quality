# Manuscript figures 1–18

File names and captions follow the rendered v61 manuscript. Figures 1–18 have rendered files in this directory, except Figure 5 and Figure 18, which are PNG-only. Figure 5 is PNG-only; Figure 18 is PNG-only.

| Paper figure | File | Caption / content | Source |
| --- | --- | --- | --- |
| 1 | `figure01.png`, `figure01.pdf` | Architecture of the framework, from corpus to classifier evaluation | `producers/figures/fig01_architecture.py` |
| 2 | `figure02.png`, `figure02.pdf` | Documents per class, with each class's share of the corpus | Corpus EDA notebook |
| 3 | `figure03.png`, `figure03.pdf` | Distribution of document length in words for each class | Corpus EDA notebook |
| 4 | `figure04.png`, `figure04.pdf` | Document-length histograms in words for each class | Corpus EDA notebook |
| 5 | `figure05.png` | The six preprocessing stages, from raw input to cleaned text | Illustration; no producer script |
| 6 | `figure06.png`, `figure06.pdf` | Stratified 70/15/15 partitioning of the corpus | `producers/figures/fig06_fig07_schematics.py` |
| 7 | `figure07.png`, `figure07.pdf` | TF-IDF and the two ARBERT feature-extraction pipelines | `producers/figures/fig06_fig07_schematics.py` |
| 8 | `figure08.png`, `figure08.pdf` | Test accuracy of all 48 configurations, sorted by accuracy | `producers/figures/fig08_ranked_accuracy.py` |
| 9 | `figure09.png`, `figure09.pdf` | Mean accuracy and macro-F1 over the seven neural classifiers, by representation | `producers/figures/fig09_10_13_mean_and_profile.py` |
| 10 | `figure10.png`, `figure10.pdf` | Best, mean and weakest accuracy for each representation | `producers/figures/fig09_10_13_mean_and_profile.py` |
| 11 | `figure11_common_classifiers.png`, `figure11_common_classifiers.pdf` | Test accuracy of the eight classifiers common to all three representations | `producers/figures/fig11_common_classifiers.py`, from Table 14 |
| 12 | `figure12.png`, `figure12.pdf` | Distribution of accuracy across classifiers, by representation | `producers/figures/fig12_accuracy_distribution.py` |
| 13 | `figure13.png`, `figure13.pdf` | Accuracy and macro-F1 of the best configuration, fine-tuned ARBERT with LSTM | `producers/figures/fig09_10_13_mean_and_profile.py` |
| 14 | `figure14_bootstrap_intervals.png`, `figure14_bootstrap_intervals.pdf` | Test accuracy with 95% bootstrap intervals for the 24 configurations with retained predictions | `producers/figures/fig14_15_intervals.py` |
| 15 | `figure15_forest_plot.png`, `figure15_forest_plot.pdf` | Bootstrap 95% confidence intervals for the same 24 configurations | `producers/figures/fig14_15_intervals.py` |
| 16 | `figure16_confusion_matrices.png`, `figure16_confusion_matrices.pdf` | Confusion matrices for TF-IDF with BiLSTM, frozen ARBERT with BiLSTM and fine-tuned ARBERT with LSTM | `producers/figures/fig16_17_confusion_and_roc.py` |
| 17 | `figure17_roc_per_class.png`, `figure17_roc_per_class.pdf` | One-versus-rest ROC curves for those three configurations | `producers/figures/fig16_17_confusion_and_roc.py` and `statistical-analysis/` notebook |
| 18 | `figure18.png` | Two-dimensional projection of frozen and fine-tuned representations | `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 |

## Unnumbered supplementary plots

`supplementary/top5_by_representation.png` and `top5_by_representation.pdf` are the previous top-five comparison; it does not correspond to a numbered figure in the current manuscript. `accuracy_vs_macro_f1.png` and its PDF show the accuracy–macro-F1 scatter and likewise have no matching manuscript figure. Their producers are named `supplementary_*.py`.

The previous `figure19.png` is the current Figure 18 projection. The former Figure 11 top-five chart is not the manuscript's Figure 11; the current Figure 11 is generated from the eight rows in Table 14.
