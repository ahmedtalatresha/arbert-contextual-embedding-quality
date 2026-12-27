# Producer for manuscript Figures 8, 10, 11 and 12

Paper: Figures 8, 10, 11, 12, 14 and 15.

    python fig08_10_11_12_manuscript.py data_revised.json <outdir> 7.4

writes Figure08.png, Figure10.png, Figure11.png and Figure12.png at 1200 dpi with the manuscript's pixel sizes
(7583x4569, 7833x3558, 8533x3782, 8533x4610).

- `data_revised.json`: accuracy and macro-F1 of the sixteen classifiers per arm, as in Tables 9-11 of the revised manuscript
  (cosine KNN, elastic-net logistic regression). Row order is the table order; ties in accuracy are drawn in reverse table order.
- `data_submitted_v73.json`: the same for the version submitted on 26 December 2026 (Euclidean KNN, elastic-net regression on the
  fine-tuned arm). Running the script on it redraws the figures as they were published in that version, for comparison.
- Figure 11 uses the eight classifiers of Table 15. Figure 12 draws outliers by the 1.5 x IQR rule and labels them from the data;
  the IQR printed above each box is computed from the same quartiles as the box.

# Producer for manuscript Figures 14 and 15

    python fig14_15_manuscript.py <bootstrap.csv> <outdir> revised     # revised manuscript
    python fig14_15_manuscript.py <bootstrap.csv> <outdir> submitted   # version of 26 December 2026

reads a CSV with columns key, accuracy, ci_low, ci_high (proportions), keys as in `bootstrap_available_configs.csv`,
and writes Figure14.png (8533x7032) and Figure15.png (8533x6829) at 1200 dpi. `revised` draws the cosine KNN and the
fine-tuned elastic-net logistic regression; `submitted` draws the Euclidean KNN and the fine-tuned elastic-net regression.
