# Optimizing Contextual Embedding Quality

Material released with the manuscript *Optimizing Contextual Embedding Quality* (MDPI *Computers*,
manuscript computers-4793413): a controlled comparison of TF-IDF, frozen ARBERT and fine-tuned ARBERT
representations across a bank of sixteen classical and neural classifiers for 5-class Modern Standard
Arabic news classification.

This repository is the project's home: the code, the configurations, the exact dataset partition and the
fitted TF-IDF artifact. The result files and the rendered figures are being added; the corpus and the
model weights are too large for git and live on Kaggle - see [`datasets.md`](datasets.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`README.md`](README.md) | This file. |
| [`datasets.md`](datasets.md) | Every dataset and model file, with sizes and links; says what is pending. |
| [`corpus/`](corpus/) | The partition: `split.json`, the split indices, the duplicate lists, and `build_split.py`. No text. |
| [`code/`](code/) | The two original notebooks, plus `code/revision/` with the notebooks that produced the paper's numbers. |
| [`configs/`](configs/) | `finetuning.json` and `classifier_bank.json`, as coded. |
| [`artifacts/`](artifacts/) | The fitted TF-IDF vectorizer and its configuration. |
| [`results/`](results/) | The per-run result files that the tables and figures are drawn from. |
| [`figures/`](figures/) | The rendered figures, PNG and vector PDF. |

## What is not in the repository, and why

GitHub refuses files over 100 MB. Two artifacts exceed that:

- the corpus CSV, 302 MB - on Kaggle, link in [`datasets.md`](datasets.md);
- the fine-tuned checkpoints, about 1.3 GB in total - on Kaggle, link in [`datasets.md`](datasets.md).

Any path in this tree that names `arabic_dataset_classifiction.csv` means the Kaggle copy. Nothing in
this repository is a stand-in for it.

## Corpus and partition

The corpus as released holds 111,728 Arabic news documents in five classes. 2,939 rows carry no text;
108,789 usable rows remain. After normalising the text and hashing it, 3,263 rows are exact repeats of
an earlier row and are dropped, keeping the first occurrence. 105,526 distinct documents remain, and
every experiment in the paper was run on that set.

| Class | Documents |
| --- | --- |
| Culture | 13,394 |
| Diverse | 15,965 |
| Economy | 13,694 |
| Politics | 19,779 |
| Sports | 42,694 |
| **Total** | **105,526** |

The partition is stratified 70/15/15 on the label, drawn with `sklearn.model_selection.train_test_split`
(`test_size=0.30`, then `0.50`, `random_state=42`): 73,868 training, 15,829 validation, 15,829 test.
The validation split selects the checkpoint; the test split is scored once. No document appears in
more than one split. The test fingerprint is `abf0ba482bcefdc4d71a116d68101b7f`.

[`corpus/README.md`](corpus/README.md) gives the full account, and `corpus/split.json` holds it in
machine-readable form.

### Reproducing the partition

```
python3 corpus/build_split.py arabic_dataset_classifiction.csv corpus/
```

The script asserts the three split sizes and the test fingerprint before writing anything. It needs
pandas, numpy and scikit-learn. We do not redistribute the corpus.

## Configurations

### Fine-tuning

| Setting | Value |
| --- | --- |
| Base model | `UBC-NLP/ARBERT` |
| Max sequence length | 256 |
| Optimizer | AdamW (transformers default) |
| Learning rate | 2e-5 |
| Batch size (train / eval) | 8 / 8 |
| Epochs | 10 in the pilot; 3 in the full-training-split runs |
| Weight decay | 0.01 |
| Warmup | none (0 steps) |
| Checkpoint selection | lowest validation loss in the pilot; validation accuracy in the full-training-split runs |

The runs behind the paper's numbers use the full training split (73,868 rows), 3 epochs, three seeds
(42, 7, 2024) and checkpoint selection on validation accuracy; the split is identical across seeds and
only initialisation, dropout and batch order change. Both configurations are recorded in
[`configs/finetuning.json`](configs/finetuning.json).

### Classifier bank

TF-IDF: `max_features=5000`, `ngram_range=(1, 2)`, fitted on the training split only; the fitted
vectorizer is in [`artifacts/`](artifacts/).

Classical models: KNN (cosine, L2-normalised) and KNN (Euclidean, standardised), Decision Tree, Extra
Trees, Random Forest, Histogram Gradient Boosting, LightGBM, XGBoost, linear SVM (standardised),
ElasticNet regression with rounded predictions (standardised), and ElasticNet-penalised logistic
regression (standardised).

Neural models: MLP, CNN, LSTM, BiLSTM, GRU, BiGRU and a Transformer encoder, each trained for 30 epochs
with Adam at 1e-3, batch size 32 and cross-entropy loss, on the representation under test. ARBERT
representations are taken with three poolings - unmasked mean, masked mean and the CLS token - with
masked mean reported as the main setting.

Both files are in [`configs/`](configs/).

## The notebooks behind the paper's numbers

`code/arbert-finetuned-last-v3.ipynb` and `code/fine-tuning-colab.ipynb` are the original
implementation. The results reported in the paper come from the revision's notebooks in
`code/revision/`. They ran on Kaggle in the author's account; outputs are cleared here, because the
numbers the earlier runs printed belong to the earlier version of the study and the paper is the
record of the final results.

| Notebook | What it does, and what it feeds |
| --- | --- |
| `pipeline-arbert-end-to-end.ipynb` | The whole path in one notebook: corpus and split, the three representations, the classifier bank, the metrics. The entry point if you want to read one file. |
| `train-fine-tuned-arbert-full-corpus-three-seeds.ipynb` | Fine-tunes seeds 42, 7 and 2024 on the full training split (3 epochs, best checkpoint by validation accuracy) and computes the fine-tuned embeddings. Produces the fine-tuned arm of the main table. |
| `train-fine-tuned-arbert-20-percent-run.ipynb` | The earlier 20 per cent sample run; CPU only, starting from the pilot checkpoint. |
| `evaluation-classical-ml-and-dl-tf-idf-first-run.ipynb` | TF-IDF and frozen ARBERT across the classical bank; the first complete pass. |
| `evaluation-classical-ml-and-dl-frozen-and-tf-idf.ipynb` | Continuation that completes the bank on the frozen and TF-IDF representations after the session limit. |
| `evaluation-dl-fine-tuned-arbert-three-seeds.ipynb` | The seven neural architectures on the three fine-tuned seed sources: the mean and standard deviation rows of the fine-tuned arm. |
| `evaluation-dl-tf-idf-full-corpus.ipynb` | The seven neural architectures on TF-IDF. |
| `evaluation-dl-tfidf-neural-predictions.ipynb` | Neural predictions on TF-IDF, dumped for the paired significance tests. |
| `evaluation-dl-frozen-neural-predictions.ipynb` | Neural predictions on the frozen and fine-tuned seed sources, dumped for the same tests. |
| `evaluation-classical-ml-svm-cpu-check.ipynb` | The linear SVM on the three seed sources, CPU session. |
| `evaluation-classical-ml-elasticnet-finetuned-cpu.ipynb` | The two elastic-net models on the three fine-tuned sources, CPU session. |
| `evaluation-classical-ml-word2vec.ipynb` | The Word2Vec arm (CBOW and skip-gram) on the same split and the same sixteen classifiers. |
| `evaluation-pooling-comparison.ipynb` | The three poolings: unmasked mean, masked mean and CLS. |
| `evaluation-external-sanad-check.ipynb` | The external check of the central comparison on SANAD. |
| `audit-duplicate-documents.ipynb`, `audit-near-duplicate-documents.ipynb`, `audit-labels.ipynb` | The corpus audits behind the dataset section: exact duplicates, near duplicates, label distribution. |
| `eda-on-the-deduplicated-corpus.ipynb` | Descriptive statistics and the EDA figures on the 105,526 documents. |

## Fine-tuned checkpoints

**The checkpoint attached to this repository's release is the pilot encoder, not the model behind the
paper's results.** It is the ARBERT checkpoint fine-tuned on the 20 per cent sample, and it fed the
fine-tuned embeddings of that pilot run.

The encoder used for the numbers reported in the paper was fine-tuned on the full training split
(73,868 rows) with three seeds. Those three seed checkpoints are published as a Kaggle dataset; the
link is in [`datasets.md`](datasets.md).

The pilot weights are about 650 MB and are attached to the release
[`v1.0-arbert-checkpoint`](https://github.com/ahmedtalatresha/arbert-contextual-embedding-quality/releases/tag/v1.0-arbert-checkpoint)
as `arabert-finetuned-targe.zip` (602 MB): `model.safetensors` (651,404,276 bytes), `config.json`,
`tokenizer.json`, `tokenizer_config.json` and `training_args.bin`. Load it with
`AutoTokenizer.from_pretrained(dir)` and `AutoModelForSequenceClassification.from_pretrained(dir)`.

## Citation

If you use this code, please cite the paper.
