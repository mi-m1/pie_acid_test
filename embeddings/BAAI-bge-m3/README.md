# BAAI/bge-m3 Embeddings

Dense embeddings generated from Maggie's preprocessed chapter data.

## Configuration

- Model: `BAAI/bge-m3`
- Pooling: `cls`
- L2 normalized: `True`
- Max token length: `64`
- Rows: `3719`
- Unique texts: `20356`
- Embedding dimension: `1024`

## Files

- `unique_text_metadata.csv`
- `row_embedding_metadata.csv`
- `embedding_config.json`
- `embedding_report.md` when validation was run before upload

| file | bytes | sha256 | sharded |
| --- | ---: | --- | --- |
| `unique_text_embeddings.npz` | 76762961 | `228c1dfbc960c734a5507a508f91a6d5d5d6dd655b2bd9f5d87ec36b263a5133` | yes |
| `row_embeddings.npz` | 61698444 | `975fa22538d27415a4ec6dc1d0c15b035734cea67629f64a7090f76439a5ecd6` | yes |

If an `.npz` file is sharded, reconstruct it in this directory with:

```bash
cat row_embeddings.npz.part-* > row_embeddings.npz
sha256sum -c row_embeddings.npz.sha256
cat unique_text_embeddings.npz.part-* > unique_text_embeddings.npz
sha256sum -c unique_text_embeddings.npz.sha256
```
