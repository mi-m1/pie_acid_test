# valeria_book_chapter

Data pipeline and experiments for book chapter on idiomaticity / compositionality of
multiword expressions (noun compounds and idioms).

Languages covered: English, Portuguese, French, and Galician.

## Pipeline

The `preprocessing/` contains code that collects several public
datasets, normalises them into one schema, and generates single-word
paraphrases for each expression using OpenAi API and WordNet.

The scripts in `preprocessing/src/` are numbered and run in order. Each reads
from `data/` and writes back into it.

| Step | Script | Produces |
| --- | --- | --- |
| 1. Download | `1_grab_datasets.py` | Raw datasets in `data/raw/` (Ramisch compounds, EACL 2021 noun-compound senses, SemEval-2022 Task 2, DICE). Re-running skips anything already present unless `--force` is passed. |
| 2. Unify | `2_unify_formats.py` | Per-source CSVs in `data/processed/` (`nc.csv`, `semeval_subtaskA.csv`, `dice.csv`, …) plus the merged **`data/processed/unified.csv`**. |
| 3. Paraphrase | `3_paraphrases.py` | **`data/processed/paraphrases.csv`** — one single-word paraphrase per expression from each language model, plus WordNet synonyms, reasoning traces, and token counts. |

(There is also an alternative normaliser, `2_process_datasets.py`, which writes
a single `data/processed/combined.csv` with a slightly different schema. The
main pipeline uses `2_unify_formats.py`.)

See `data/processed/README.md` for a column-by-column description of
`unified.csv` and `paraphrases.csv`.

## Running

```bash
# 1. fetch the raw data
python preprocessing/src/1_grab_datasets.py        # add --force to re-download

# 1b. one file is NOT auto-downloaded: the SemEval-2022 Task 2 Subtask A
#     test-gold labels. Obtain semeval-test_gold_a.csv and place it at
#     data/raw/semeval-test_gold_a.csv before running step 2.

# 2. normalise into data/processed/ and build unified.csv
python preprocessing/src/2_unify_formats.py

# 3. generate paraphrases (needs an OpenAI API key + WordNet data)
export OPENAI_API_KEY=...
python preprocessing/src/3_paraphrases.py
```

Step 3 calls the OpenAI API (models are listed in the `MODELS` variable at the
bottom of `3_paraphrases.py`) and uses local WordNet lookups, which require:

```python
import nltk; nltk.download("wordnet"); nltk.download("omw-1.4")
```

### On the cluster (SLURM)

Step 3 can be submitted as a batch job:

```bash
sbatch preprocessing/scripts/run_paraphrases.sh
```

The script loads the conda environment and expects `OPENAI_API_KEY` to be
exported beforehand or placed in `~/.openai_env` (`chmod 600`). Logs are
written to `preprocessing/scripts/logs/`.

## Embeddings

Dense embeddings are stored under `embeddings/`. They were generated from the
current `main` versions of:

- `data/processed/unified.csv`
  - rows: 16,429
  - sha256: `82c9e6a5ef30969c8048778b1ff833dbd13caa60e778997764f1e91d24a556c7`
- `data/processed/paraphrases.csv`
  - rows: 1,121
  - sha256: `b11be82e97b466fc6898fa39616f9683e4534fc8b269c833c381eb3230ef71ed`

Available embedding sets:

| Directory | Model | Rows | Unique texts | Dimension | Pooling | Normalized |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `embeddings/xlm-roberta-base/` | `xlm-roberta-base` | 16,429 | 19,488 | 768 | `mean` | no |
| `embeddings/BAAI-bge-m3/` | `BAAI/bge-m3` | 16,429 | 19,488 | 1024 | `cls` | yes |

See `embeddings/README.md` and each model directory for metadata, checksums,
and shard reconstruction commands.
