# Rodrigo Head/Modifier JSON Format

These files reformat rows with complete `head`, `modifier`, and canonical
paraphrase embeddings into the JSON schema from Rodrigo's `fake_dataset.json`,
with extra fields for dataset, language, split, and the two target labels.

```json
{
  "id": "row_0",
  "dataset": "nc",
  "lang": "eng",
  "split": "train",
  "original_split": "",
  "w1": "history",
  "w2": "ancient",
  "paraphrase": "past",
  "v1": [0.0],
  "v2": [0.0],
  "vp": [0.0],
  "label": "MID",
  "label_head_modifier": "MID",
  "label_idiomaticity": "UNKNOWN"
}
```

Fields:

- `id`: source row id from the processed dataset.
- `dataset`: source dataset from `data/processed/unified.csv`.
- `lang`: expression language.
- `split`: normalized split for train/dev/test filtering.
- `original_split`: original dataset split when present; otherwise empty.
- `w1`: head word or phrase.
- `w2`: modifier word or phrase.
- `paraphrase`: canonical paraphrase used by the embedding pipeline.
- `v1`: embedding vector for `w1`.
- `v2`: embedding vector for `w2`.
- `vp`: embedding vector for `paraphrase`.
- `label`: backward-compatible label field. In this export it matches `label_head_modifier`.
- `label_head_modifier`: head/modifier compositionality category, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`.
- `label_idiomaticity`: idiomatic/literal target, one of `IDIOMATIC`, `LITERAL`, or `UNKNOWN`.

## Label Derivation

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

This refresh includes 2,726 rows with complete head, modifier, and paraphrase
embeddings:

| Dataset | Rows |
| --- | ---: |
| `ncimp` | 837 |
| `nc` | 550 |
| `semeval_b` | 488 |
| `nctti` | 461 |
| `dice` | 390 |

Available files:

| File | Model | Rows | Vector dim | sha256 |
| --- | --- | ---: | ---: | --- |
| `xlm-roberta-base_head_modifier.json` | `xlm-roberta-base` | 2,726 | 768 | `df10c17d494667cb41d31ac3c1ad713c9f7e88fad155be93b5768c7c91b4d4b7` |
| `BAAI-bge-m3_head_modifier.json` | `BAAI/bge-m3` | 2,726 | 1024 | `e95972dbb5ec56c0a368f145b1f0af5adda25289fdc1aeed2d10cd58f42d7580` |

The `.summary.json` and `.sha256` sidecar files record the schema, row count,
file size, and checksum.
