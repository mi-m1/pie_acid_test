# Rodrigo JSON Format

These files reformat the compound embeddings into the JSON schema from
`fake_dataset.json`:

```json
{
  "id": "row_0",
  "w1": "history",
  "w2": "ancient",
  "paraphrase": "past",
  "v1": [0.0],
  "v2": [0.0],
  "vp": [0.0],
  "label": "MID"
}
```

Fields:

- `id`: source row id from the processed dataset.
- `w1`: head word.
- `w2`: modifier word.
- `paraphrase`: canonical paraphrase used by the embedding pipeline.
- `v1`: embedding vector for `w1`.
- `v2`: embedding vector for `w2`.
- `vp`: embedding vector for `paraphrase`.
- `label`: derived compositionality category, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`.

Only rows with complete `head`, `modifier`, and canonical paraphrase embeddings
are included. This yields 1,848 compound rows from `nc`, `nctti`, and `ncimp`.

Available files:

| File | Model | Rows | Vector dim | sha256 |
| --- | --- | ---: | ---: | --- |
| `xlm-roberta-base_compounds.json` | `xlm-roberta-base` | 1,848 | 768 | `44173f778edc2f2da9bd4063c5436dc1c5a7a02bb5483f9fc1b2b49c05b9ded4` |
| `BAAI-bge-m3_compounds.json` | `BAAI/bge-m3` | 1,848 | 1024 | `70105784c91bc5d13c0c1a5ce4962d85d0adc5534c9c3258cea777825ab8b791` |

The `.summary.json` and `.sha256` sidecar files record the schema, row count,
file size, and checksum.
