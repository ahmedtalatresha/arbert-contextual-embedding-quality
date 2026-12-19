# Datasets and model files

Everything too large for this repository, and where each representation's artifact lives. The
repository holds code, configurations, the partition and the small result files.

| Artifact | What it is | Size | Where |
| --- | --- | --- | --- |
| `arabic_dataset_classifiction.csv` | The corpus as distributed: 111,728 rows, `text` and `targe`. | 302 MB | **Pending.** Being published as a Kaggle dataset; the link goes here when it is live. Not in this repository. |
| TF-IDF vectorizer | The fitted `TfidfVectorizer`, 5,000 features, 1-2 grams, fitted on the 73,868 training rows, with its configuration. | 214 KB | In the repository: [`1-tfidf/`](1-tfidf/). Also on Kaggle: https://www.kaggle.com/datasets/ahmedresha/arbert-tfidf-representation |
| Frozen ARBERT encoder | `UBC-NLP/ARBERT`, used as a fixed encoder. | about 440 MB | Public on Hugging Face: https://huggingface.co/UBC-NLP/ARBERT |
| Fine-tuned checkpoints, three seeds | ARBERT fine-tuned on the full training split (73,868 rows), seeds 42, 7 and 2024. These are the encoders behind the paper's fine-tuned results. | about 1.3 GB | **Pending.** Being published as a Kaggle dataset; the link goes here when it is live. |
| Pilot checkpoint (20 per cent run) | Fine-tuned ARBERT, five-way head, trained on the 20 per cent sample. Not the model behind the paper's numbers. | 602 MB | [Release v1.0-arbert-checkpoint](https://github.com/ahmedtalatresha/arbert-contextual-embedding-quality/releases/tag/v1.0-arbert-checkpoint) |
| SANAD corpus | The external check corpus, public. | 69 MB | https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset |
| Figures 17 and 18 | Confusion matrices and the statistical comparison, PNG and PDF. | small | **Pending.** Being handed over as a public Kaggle dataset; the files will be committed to [`figures-17-18-confusion-matrices-and-statistical-comparison/`](figures-17-18-confusion-matrices-and-statistical-comparison/). |

## Not published

- The document embeddings (frozen, fine-tuned per seed, and the TF-IDF matrices) are not shipped: they
  are several gigabytes and are regenerated from the corpus and the checkpoints by the notebooks in
  each representation folder.
- Nothing here contains judge files, answer keys or annotation material from any other study.

## A note on paths

Paths inside the notebooks point at Kaggle's `/kaggle/input/...` mounts, because that is where they
ran. Where a file is not in this repository, the folder README names it and links here; no path in the
tree points at a file that is absent without saying so.
