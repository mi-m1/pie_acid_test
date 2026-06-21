# Processed data

## `paraphrases.csv`

1,121 expressions (idioms / multiword expressions across English, Portuguese,
French, and Galician), each given a single-word paraphrase by two language
models. Each row pairs an expression with the paraphrases, the models'
reasoning traces, token-usage counts, and — where available — WordNet synonyms
for comparison.

Languages: `eng` (629), `pt` (262), `fr` (180), `gl` (50).

### Columns

| Column | Description |
| --- | --- |
| `expression` | The source expression being paraphrased. |
| `lang` | Its language (`eng`, `pt`, `fr`, `gl`). |
| `wordnet_synonyms` | WordNet synonym set for the expression (populated for 272 rows only). |
| `wordnet_synonym1` | The first WordNet synonym (populated for 272 rows only). |
| `paraphrase1_gpt55pro20260423` | One-word paraphrase produced by the `gpt55pro20260423` model. |
| `paraphrase1_gpt5nano20250807` | One-word paraphrase produced by the `gpt5nano20250807` model. |
| `reasoning1_gpt55pro20260423` | The `gpt55pro20260423` model's reasoning text for its answer. |
| `reasoning1_gpt5nano20250807` | The `gpt5nano20250807` model's reasoning text for its answer. |
| `input_tokens_<model>` | Input token count for that model's API call. |
| `output_tokens_<model>` | Output token count for that model's API call. |
| `reasoning_tokens_<model>` | Reasoning token count for that model's API call. |
| `total_tokens_<model>` | Total token count for that model's API call. |

The `<model>` suffix is one of `gpt55pro20260423` or `gpt5nano20250807`.

## `unified.csv`

16,429 rows pooling several idiom / multiword-expression datasets into one
schema. Because the contributing datasets differ in what they annotate, most
columns are populated only for the sources that provide them — many cells are
empty by design.

Sources (`source` column): `semeval_a` (7,712), `semeval_b` (4,263),
`dice` (2,066), `ncimp` (1,377), `nc` (550), `nctti` (461).
Languages: `eng` (11,219), `pt` (4,317), `gl` (713), `fr` (180).

### Columns

| Column | Description |
| --- | --- |
| `source` | Originating dataset: `semeval_a`, `semeval_b`, `dice`, `ncimp`, `nc`, `nctti`. |
| `lang` | Language (`eng`, `pt`, `gl`, `fr`). |
| `expression` | The expression (noun compound or idiom). |
| `head` | Head word of the compound (noun-compound sources `nc`, `nctti`, `ncimp` only). |
| `modifier` | Modifier word of the compound (`nc`, `nctti`, `ncimp` only). |
| `label` | Idiomaticity label — binary `0.0`/`1.0` (`semeval_a`) or `i` (idiomatic) / `l` (literal) (`dice`). |
| `compositionality_score` | Human compositionality rating, 0–5 (`nc`, `nctti`). |
| `compositionality_type` | Type-level compositionality rating (`ncimp`). |
| `compositionality_token` | Token-level compositionality rating (`ncimp`). |
| `raw_paraphrase` | Raw human paraphrases with vote counts, e.g. `old news(6);in the past(3);...` (`nc`, `nctti`, `semeval_b`). |
| `original_split` | Train/dev/test split from the source dataset (`semeval_a`, `semeval_b`). |
