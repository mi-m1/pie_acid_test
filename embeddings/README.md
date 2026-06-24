# Embeddings

This directory contains dense embeddings generated from Maggie's preprocessed
chapter data in `data/processed/unified.csv` and `data/processed/paraphrases.csv`.

## Input Audit

The embedding inputs were checked against this repository before upload:

| File | Rows | sha256 |
| --- | ---: | --- |
| `data/processed/unified.csv` | 3,719 | `a8a627bfac995dc34509262f260e57068738b754dff404df35bf5a0fbd52ebaf` |
| `data/processed/paraphrases.csv` | 1,121 | `b11be82e97b466fc6898fa39616f9683e4534fc8b269c833c381eb3230ef71ed` |

The pipeline uses the expression, component, label, compositionality, raw
paraphrase, split, and model paraphrase columns. Reasoning text and token-count
columns in `paraphrases.csv` are not used as embedding input.

For SemEval-B and DICE rows in this revised dataset, the row-level
`raw_paraphrase` is sense-dependent and is used as the canonical paraphrase
before expression-level paraphrases from `paraphrases.csv`.

## Model Directories

| Directory | Model | Rows | Unique texts | Dimension | Pooling | Normalized |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `xlm-roberta-base/` | `xlm-roberta-base` | 3,719 | 20,356 | 768 | `mean` | no |
| `BAAI-bge-m3/` | `BAAI/bge-m3` | 3,719 | 20,356 | 1024 | `cls` | yes |

## How Embeddings Were Generated

For each model, the pipeline first builds a table of texts to embed from the
3,719 rows in `unified.csv` after merging in the paraphrase information from
`paraphrases.csv`.

The embedded text fields are:

- `expression`
- `head`
- `modifier`
- `canonical_paraphrase`
- additional paraphrase candidates used for the optional `paraphrase_mean`
  array

`canonical_paraphrase` is the row-level `raw_paraphrase` when it is available.
This matters for SemEval-B and DICE, where Maggie's revised preprocessing gives
sense-dependent paraphrases for idiomatic and literal rows. When no usable
row-level paraphrase is available, the pipeline falls back to expression-level
paraphrases from `paraphrases.csv`.

Texts are cleaned by trimming whitespace and removing empty/missing values.
They are then deduplicated by lower-cased text, language, and text type, giving
20,356 unique text records. The unique text table is stored as
`unique_text_metadata.csv`; the corresponding vectors are stored in
`unique_text_embeddings.npz`.

Each unique text is encoded with the Hugging Face tokenizer/model for the target
model, with padding/truncation and `max_length = 64`. The pooling differs by
model:

- `xlm-roberta-base`: mean pooling over non-special tokens from the last hidden
  layer, no L2 normalization.
- `BAAI/bge-m3`: first-token/CLS pooling, followed by L2 normalization.

Vectors are saved as `float32`. After the unique text vectors are generated,
the pipeline maps them back onto the original rows to build `row_embeddings.npz`.
That row-level file contains arrays for:

- `expression`
- `head`
- `modifier`
- `paraphrase_canonical`
- `paraphrase_mean`

The matching `mask_*` arrays indicate whether each row has a usable vector for
that field. Missing fields are stored as zero vectors with mask value `0`.

## JSON Format

`json_format/` contains head/modifier JSON exports using the schema from
Rodrigo's `fake_dataset.json`, plus fields for dataset, language, split, and
the two target labels. The JSON exports include the 2,726 rows with complete
head, modifier, and paraphrase embeddings.

`json_format_variable_mwe/` contains a separate sharded JSON export for the
labeled SemEval-B and DICE rows. These expressions can have more than two
words, so the records use variable fields `w1..wN` and `v1..vN`, where
`N == n_words`.

All JSON exports include `split` for train/dev/test filtering and
`original_split` when the source dataset provides one. They also separate the
two target labels:

- `label_head_modifier`: `LOW`, `MID`, `HIGH`, or `UNKNOWN`
- `label_idiomaticity`: `IDIOMATIC`, `LITERAL`, or `UNKNOWN`

The older `label` field remains for backward compatibility. In the
head/modifier files it matches `label_head_modifier`; in the SemEval-B/DICE
variable-length files it matches `label_idiomaticity`.

## Label Derivation

The two label fields come from different annotations in the source data.

`label_head_modifier` is derived from compositionality scores. The pipeline
uses `compositionality_score` where available. If it is missing, it uses the
average of `compositionality_type` and `compositionality_token` where available.
The score is normalized and binned as `LOW`, `MID`, or `HIGH`; rows without a
usable compositionality score are marked `UNKNOWN`.

`label_idiomaticity` is derived from the original idiomatic/literal label.
Values such as `i`, `idiom`, `idiomatic`, `figurative`, `1`, or `1.0` are
mapped to `IDIOMATIC`. Values such as `l`, `literal`, `compositional`, `0`, or
`0.0` are mapped to `LITERAL`. Missing or unrecognized values are marked
`UNKNOWN`.

In practice, `label_head_modifier` is mainly meaningful for `nc`, `nctti`, and
`ncimp`, while `label_idiomaticity` is mainly meaningful for `semeval_b` and
`dice`.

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
