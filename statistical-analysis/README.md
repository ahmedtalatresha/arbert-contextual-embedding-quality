# Statistical analysis and Figure 16–17 sources

Paper: Figures 16 and 17.

This notebook re-fits the configuration used in Table 18 for each of TF-IDF, frozen ARBERT and fine-tuned ARBERT, then computes confusion matrices, one-versus-rest ROC curves, bootstrap intervals and paired tests from saved predictions. Its current figure labels are Figure 16 (confusion matrices) and Figure 17 (ROC curves). The paper-numbered interval figures are produced by `../producers/figures/fig14_15_manuscript.py`; the McNemar table is `../results/tables/table19_mcnemar_svm_fixed.csv`.

Version 6 on Kaggle stopped at the bootstrap print line after all refits were written; the repository copy fixes the format string.

The notebook contains no saved cell outputs. It expects its inputs under Kaggle `/kaggle/input` and writes run outputs under `/kaggle/working/refits/`.
