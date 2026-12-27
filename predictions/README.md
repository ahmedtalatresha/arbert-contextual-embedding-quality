# Per-document predictions

Paper: Table 19 and Figures 14 and 15.

One file per configuration: the 28 per-document arrays behind Figures 14 and 15, and the three SVM arrays among them also feed Table 19. `tfidf_<classifier>.npy`, `frozen_<classifier>.npy`, `finetuned_svm_seed<seed>.npy` and `finetuned_enet_seed<seed>.npy`.

`arabertv2_<classifier>.npy` holds the eighteen predictions of the frozen AraBERT v2 arm, one per classifier, for the same 15,829-document test partition in the same row order.

Each array holds one int8 class label per document in the 15,829-document test partition.

Row order matches `../producers/tables/y_test.csv`, also published as `y_test.npy` beside it.

`SHA256SUMS` holds the sha256 of every array here; run `sha256sum -c SHA256SUMS` inside this directory to verify them.

`ablation/` holds the four frozen-ARBERT SVM predictions behind the Table 20 preprocessing ablation, for raw text, normalisation, stop-word removal and ISRI stemming; the paired tests between them are recomputed by `../producers/tables/mcnemar_table20.py`.
