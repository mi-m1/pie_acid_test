# Rodrigo JSON Format

These files reformat the compound embeddings into the JSON schema from
`fake_dataset.json`:

```json
{
  "id": "row_0",
  "dataset": "nc",
  "lang": "eng",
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
- `dataset`: source dataset from `data/processed/unified.csv`, e.g. `nc`, `nctti`, or `ncimp`.
- `lang`: expression language.
- `w1`: head word.
- `w2`: modifier word.
- `paraphrase`: canonical paraphrase used by the embedding pipeline.
- `v1`: embedding vector for `w1`.
- `v2`: embedding vector for `w2`.
- `vp`: embedding vector for `paraphrase`.
- `label`: derived compositionality category, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`.

Only rows with complete `head`, `modifier`, and canonical paraphrase embeddings
are included. This yields 1,848 compound rows from `nc`, `nctti`, and `ncimp`.
Filter by source dataset with `record["dataset"]`.

Available files:

| File | Model | Rows | Vector dim | sha256 |
| --- | --- | ---: | ---: | --- |
| `xlm-roberta-base_compounds.json` | `xlm-roberta-base` | 1,848 | 768 | `d8f2bf5e4d046a62e20e7a15eefaaf77f641fe16121c1ff5e8cb83c8d6990338` |
| `BAAI-bge-m3_compounds.json` | `BAAI/bge-m3` | 1,848 | 1024 | `9cadf8228f5db3d76c19545745be4ad8af6b49d1dc60a237ab235a8b28f0e409` |

The `.summary.json` and `.sha256` sidecar files record the schema, row count,
file size, and checksum.
