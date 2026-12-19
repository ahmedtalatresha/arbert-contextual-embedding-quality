# Datasets and model files

Everything too large for this repository, and where each representation's artifact lives. The
repository holds the code, the configurations, the partition, the result files and the figures; the
corpus and the model weights are on Kaggle.

| Artifact | What it is | Size | Where |
| --- | --- | --- | --- |
| Corpus | `arabic_dataset_classifiction.csv` as distributed (111,728 rows, `text` and `targe`), plus the deduplicated 105,526-document copy. | 288 MB | https://www.kaggle.com/datasets/ahmedresha/arabic-news-corpus-deduplicated-105526 |
| TF-IDF vectorizer | The fitted `TfidfVectorizer`, 5,000 features, 1-2 grams, fitted on the 73,868 training rows, with its configuration. | 214 KB | In the repository: [`1-tfidf/`](1-tfidf/). Also on Kaggle: https://www.kaggle.com/datasets/ahmedresha/arbert-tfidf-representation |
| Frozen ARBERT encoder | `UBC-NLP/ARBERT`, used as a fixed encoder. | about 440 MB | Public on Hugging Face: https://huggingface.co/UBC-NLP/ARBERT |
| Fine-tuned checkpoints, three seeds | ARBERT fine-tuned on the full training split (73,868 rows), seeds 42, 7 and 2024. These are the encoders behind the paper's fine-tuned results. | 1.8 GB | https://www.kaggle.com/datasets/ahmedresha/arbert-finetuned-full-corpus-three-seeds |
| Pilot checkpoint (20 per cent run) | Fine-tuned ARBERT, five-way head, trained on the 20 per cent sample. Not the model behind the paper's numbers. | 602 MB | [Release v1.0-arbert-checkpoint](https://github.com/ahmedtalatresha/arbert-contextual-embedding-quality/releases/tag/v1.0-arbert-checkpoint) |
| Results and figures package | Figures 1 to 14 as PNG and PDF, the forty-eight-row result table, the per-class derivation, the per-configuration metrics, the per-seed reports and Tables 5 to 10 as CSV and XLSX. | 9.6 MB | https://www.kaggle.com/datasets/ahmedresha/arbert-results-and-figures (mirrored in [`figures/`](figures/) and [`results/`](results/)) |
| SANAD corpus | The external check corpus, public. | 69 MB | https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset |

## Not published yet

Figures 15 to 18 - bootstrap intervals, the forest plot, the confusion matrices and the per-class
precision and recall - come from the statistics notebook and will be added to the results package as a
new version. [`figures-17-18-confusion-matrices-and-statistical-comparison/`](figures-17-18-confusion-matrices-and-statistical-comparison/)
holds their README until then.

## Not published at all

- The document embeddings (frozen, fine-tuned per seed, and the TF-IDF matrices) are not shipped: they
  are several gigabytes and are regenerated from the corpus and the checkpoints by the notebooks in
  each representation folder.
- Nothing here contains judge files, answer keys or annotation material from any other study.

## A note on paths

Paths inside the notebooks point at Kaggle's `/kaggle/input/...` mounts, because that is where they
ran. Where a file is not in this repository, the folder README names it and links here; no path in the
tree points at a file that is absent without saying so.
