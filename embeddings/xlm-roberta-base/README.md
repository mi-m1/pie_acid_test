# xlm-roberta-base Embeddings

Dense embeddings generated from Maggie's preprocessed chapter data.

## Configuration

- Model: `xlm-roberta-base`
- Pooling: `mean`
- L2 normalized: `False`
- Max token length: ``
- Rows: `16429`
- Unique texts: `19488`
- Embedding dimension: `768`

## Files

- `unique_text_metadata.csv`
- `row_embedding_metadata.csv`
- `embedding_config.json`
- `embedding_report.md` when validation was run before upload

| file | bytes | sha256 | sharded |
| --- | ---: | --- | --- |
| `unique_text_embeddings.npz` | 35500973 | `c2ef242ef3ceddffbf6d73dd27fed497491bc22952b9b52f3b3081308d99c44b` | no |
| `row_embeddings.npz` | 32568341 | `9f3b2a8cbec675fc14037e69719d6b43beee039d0fb76ee70c83690312c1b6e2` | no |

If an `.npz` file is sharded, reconstruct it in this directory with:

```bash
cat row_embeddings.npz.part-* > row_embeddings.npz
sha256sum -c row_embeddings.npz.sha256
cat unique_text_embeddings.npz.part-* > unique_text_embeddings.npz
sha256sum -c unique_text_embeddings.npz.sha256
```
