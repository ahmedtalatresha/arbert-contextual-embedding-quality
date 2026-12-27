# Manuscript figures 1–18

Paper: Figures 1 to 18.

File names and captions follow the revised manuscript. The images embedded in the manuscript are in `manuscript/`, named `Figure01.png` to `Figure18.png` in paper order; they supersede the renders that previously sat directly in this directory. The earlier PNGs and their vector PDFs were removed as a set: the PDFs were not consistent with the manuscript, with Figure 8 still portrait where the manuscript is landscape and Figure 1 still holding the older drawing.

| Paper figure | File | Caption / content | Source |
| --- | --- | --- | --- |
| 1 | `manuscript/Figure01.png` | Architecture of the framework, from corpus to classifier evaluation | `producers/figures/fig01_architecture.py` |
| 2 | `manuscript/Figure02.png` | Documents per class, with each class's share of the corpus | Corpus EDA notebook |
| 3 | `manuscript/Figure03.png` | Distribution of document length in words for each class | Corpus EDA notebook |
| 4 | `manuscript/Figure04.png` | Document-length histograms in words for each class | Corpus EDA notebook |
| 5 | `manuscript/Figure05.png` | The six preprocessing stages, from raw input to cleaned text | Illustration; no producer script |
| 6 | `manuscript/Figure06.png` | Stratified 70/15/15 partitioning of the corpus | `producers/figures/fig06_fig07_schematics.py` |
| 7 | `manuscript/Figure07.png` | TF-IDF and the two ARBERT feature-extraction pipelines | `producers/figures/fig06_fig07_schematics.py` |
| 8 | `manuscript/Figure08.png` | Test accuracy of all 48 configurations, sorted by accuracy | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json` |
| 9 | `manuscript/Figure09.png` | Mean accuracy and macro-F1 over the seven neural classifiers, by representation | `producers/figures/fig09_10_13_mean_and_profile.py` |
| 10 | `manuscript/Figure10.png` | Best, mean and weakest accuracy for each representation | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json` |
| 11 | `manuscript/Figure11.png` | Test accuracy of the eight classifiers common to all three representations | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json`, from Table 15 |
| 12 | `manuscript/Figure12.png` | Distribution of accuracy across classifiers, by representation | `producers/figures/fig08_10_11_12_manuscript.py` with `producers/figures/data_revised.json` |
| 13 | `manuscript/Figure13.png` | Accuracy and macro-F1 of the best configuration, fine-tuned ARBERT with LSTM | `producers/figures/fig09_10_13_mean_and_profile.py` |
| 14 | `manuscript/Figure14.png` | Test accuracy with 95% bootstrap intervals for the 27 configurations with retained predictions | `producers/figures/fig14_15_manuscript.py` with `producers/tables/bootstrap_available_configs.csv`, mode `revised` |
| 15 | `manuscript/Figure15.png` | Bootstrap 95% confidence intervals for the same 27 configurations | `producers/figures/fig14_15_manuscript.py` with `producers/tables/bootstrap_available_configs.csv`, mode `revised` |
| 16 | `manuscript/Figure16.png` | Confusion matrices for TF-IDF with BiLSTM, frozen ARBERT with BiLSTM and fine-tuned ARBERT with LSTM | `producers/figures/fig16_17_confusion_and_roc.py` |
| 17 | `manuscript/Figure17.png` | One-versus-rest ROC curves for those three configurations | `producers/figures/fig16_17_confusion_and_roc.py` and `statistical-analysis/` notebook |
| 18 | `manuscript/Figure18.png` | Two-dimensional projection of frozen and fine-tuned representations | `analysis/analysis-probe-separability-alpha.ipynb`, cell 8 |

## Unnumbered supplementary plots

The two unnumbered charts that were rendered under `supplementary/`, the previous top-five comparison and the accuracy–macro-F1 scatter, were removed with their PDFs: neither corresponds to a numbered figure in the current manuscript, and both duplicated figures that no longer carry those numbers. Their producers remain in `producers/figures/` as `supplementary_*.py`.

The projection once published as Figure 19 is now Figure 18. The former Figure 11 top-five chart is not the manuscript's Figure 11; the current Figure 11 is generated from the eight rows in Table 15.
