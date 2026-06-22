# Embeddings

This directory contains dense embeddings generated from Maggie's preprocessed
chapter data in `data/processed/unified.csv` and `data/processed/paraphrases.csv`.

## Input Audit

The embedding inputs were checked against this repository before upload:

| File | Rows | sha256 |
| --- | ---: | --- |
| `data/processed/unified.csv` | 16,429 | `82c9e6a5ef30969c8048778b1ff833dbd13caa60e778997764f1e91d24a556c7` |
| `data/processed/paraphrases.csv` | 1,121 | `b11be82e97b466fc6898fa39616f9683e4534fc8b269c833c381eb3230ef71ed` |

The pipeline uses the expression, component, label, compositionality, raw
paraphrase, split, and model paraphrase columns. Reasoning text and token-count
columns in `paraphrases.csv` are not used as embedding input.

## Model Directories

| Directory | Model | Rows | Unique texts | Dimension | Pooling | Normalized |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `xlm-roberta-base/` | `xlm-roberta-base` | 16,429 | 19,488 | 768 | `mean` | no |
| `BAAI-bge-m3/` | `BAAI/bge-m3` | 16,429 | 19,488 | 1024 | `cls` | yes |

## JSON Format

`json_format/` contains compound-only JSON exports using the schema from
Rodrigo's `fake_dataset.json`, plus fields for dataset, language, split, and
the two target labels. The JSON exports include the 1,848 rows with complete
head, modifier, and paraphrase embeddings.

`json_format_variable_mwe/` contains a separate sharded JSON export for the
labeled SemEval-A and DICE rows. These expressions can have more than two
words, so the records use variable fields `w1..wN` and `v1..vN`, where
`N == n_words`.

All JSON exports include `split` for train/dev/test filtering and
`original_split` when the source dataset provides one. They also separate the
two target labels:

- `label_head_modifier`: `LOW`, `MID`, `HIGH`, or `UNKNOWN`
- `label_idiomaticity`: `IDIOMATIC`, `LITERAL`, or `UNKNOWN`

The older `label` field remains for backward compatibility. In the compound
files it matches `label_head_modifier`; in the SemEval-A/DICE variable-length
files it matches `label_idiomaticity`.

Each model directory contains:

- `unique_text_metadata.csv`
- `unique_text_embeddings.npz`
- `row_embedding_metadata.csv`
- `row_embeddings.npz`
- `embedding_config.json`
- `embedding_report.md`
- checksum and part manifests for the embedding arrays

Large `.npz` files may be split into `.part-*` files. Reconstruct them inside
the model directory, then verify the checksum:

```bash
cat row_embeddings.npz.part-* > row_embeddings.npz
sha256sum -c row_embeddings.npz.sha256
cat unique_text_embeddings.npz.part-* > unique_text_embeddings.npz
sha256sum -c unique_text_embeddings.npz.sha256
```

If the full `.npz` file is present directly, no reconstruction is needed for
that file.
