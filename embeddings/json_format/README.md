# Rodrigo JSON Format

These files reformat the compound embeddings into the JSON schema from
`fake_dataset.json`:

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
- `dataset`: source dataset from `data/processed/unified.csv`, e.g. `nc`, `nctti`, or `ncimp`.
- `lang`: expression language.
- `split`: normalized split for train/dev/test filtering.
- `original_split`: original dataset split when present; otherwise empty.
- `w1`: head word.
- `w2`: modifier word.
- `paraphrase`: canonical paraphrase used by the embedding pipeline.
- `v1`: embedding vector for `w1`.
- `v2`: embedding vector for `w2`.
- `vp`: embedding vector for `paraphrase`.
- `label`: backward-compatible label field. For these compound files it matches `label_head_modifier`.
- `label_head_modifier`: derived head/modifier compositionality category, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`.
- `label_idiomaticity`: idiomatic/literal target, one of `IDIOMATIC`, `LITERAL`, or `UNKNOWN`. It is `UNKNOWN` for these compound-only rows.

Only rows with complete `head`, `modifier`, and canonical paraphrase embeddings
are included. This yields 1,848 compound rows from `nc`, `nctti`, and `ncimp`.
Filter by source dataset with `record["dataset"]` and by split with
`record["split"]`.

Available files:

| File | Model | Rows | Vector dim | sha256 |
| --- | --- | ---: | ---: | --- |
| `xlm-roberta-base_compounds.json` | `xlm-roberta-base` | 1,848 | 768 | `9b723f0100b00cbe12c31fa51489240e97b027428f31ff366d0fc6e1a1d66b8e` |
| `BAAI-bge-m3_compounds.json` | `BAAI/bge-m3` | 1,848 | 1024 | `25c770282854b2be4478ef28ac8aabbd0490887050c8740f2c4c5cd8199d03a3` |

The `.summary.json` and `.sha256` sidecar files record the schema, row count,
file size, and checksum.
