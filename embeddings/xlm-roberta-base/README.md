# xlm-roberta-base Embeddings

Dense embeddings generated from Maggie's preprocessed chapter data.

## Configuration

- Model: `xlm-roberta-base`
- Pooling: `mean`
- L2 normalized: `False`
- Max token length: `64`
- Rows: `3719`
- Unique texts: `20356`
- Embedding dimension: `768`

## Files

- `unique_text_metadata.csv`
- `row_embedding_metadata.csv`
- `embedding_config.json`
- `embedding_report.md` when validation was run before upload

| file | bytes | sha256 | sharded |
| --- | ---: | --- | --- |
| `unique_text_embeddings.npz` | 57645256 | `21fc1d11d7f57c1704d22c54ab7cc9e6f6a706466a5e908e932c6479dde70108` | yes |
| `row_embeddings.npz` | 46215893 | `75a356a768f0f3a61353fe259a9b059b2c899778ebe504cd58734682f4074d77` | no |

If an `.npz` file is sharded, reconstruct it in this directory with:

```bash
cat row_embeddings.npz.part-* > row_embeddings.npz
sha256sum -c row_embeddings.npz.sha256
cat unique_text_embeddings.npz.part-* > unique_text_embeddings.npz
sha256sum -c unique_text_embeddings.npz.sha256
```
