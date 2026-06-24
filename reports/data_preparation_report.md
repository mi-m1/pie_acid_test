# Data Preparation Report

## Inputs

- Main input: `data/maggie/unified.csv`
- Paraphrase input: `data/maggie/paraphrases.csv`
- Raw dataset downloading was not used.

## Summary

- Rows: 3719
- Unique `(source, lang, expression)` groups: 2199
- Unique expressions: 1071
- Paraphrase coverage: 99.97%
- Missing head rows: 542
- Missing modifier rows: 993

## Rows By Source

| value | rows |
| --- | ---: |
| ncimp | 1377 |
| dice | 782 |
| nc | 550 |
| semeval_b | 549 |
| nctti | 461 |

## Rows By Language

| value | rows |
| --- | ---: |
| eng | 2447 |
| pt | 1092 |
| fr | 180 |

## Label Distribution

| value | rows |
| --- | ---: |
| UNKNOWN | 2388 |
| IDIOMATIC | 729 |
| LITERAL | 602 |

## Contribution Labels

| value | rows |
| --- | ---: |
| UNKNOWN | 3719 |

## Compositionality Bins

| value | rows |
| --- | ---: |
| unknown | 2709 |
| high | 382 |
| low | 351 |
| mid | 277 |

## Warnings

- Ignored non-input paraphrase metadata columns: input_tokens_gpt55pro20260423, input_tokens_gpt5nano20250807, output_tokens_gpt55pro20260423, output_tokens_gpt5nano20250807, reasoning1_gpt55pro20260423, reasoning1_gpt5nano20250807, reasoning_tokens_gpt55pro20260423, reasoning_tokens_gpt5nano20250807, total_tokens_gpt55pro20260423, total_tokens_gpt5nano20250807
- No head/modifier contribution score columns detected; contribution_label is heuristic UNKNOWN.


## Split Generation

Split column: `split_701020`

Split source: generated grouped 70/10/20 split. `original_split` is preserved separately.

### Overall Split Counts

| split_701020 | rows |
| --- | --- |
| dev | 372 |
| test | 751 |
| train | 2596 |

### Split Counts By Source

| source | split_701020 | rows |
| --- | --- | --- |
| dice | dev | 78 |
| dice | test | 159 |
| dice | train | 545 |
| nc | dev | 55 |
| nc | test | 110 |
| nc | train | 385 |
| ncimp | dev | 138 |
| ncimp | test | 276 |
| ncimp | train | 963 |
| nctti | dev | 46 |
| nctti | test | 93 |
| nctti | train | 322 |
| semeval_b | dev | 55 |
| semeval_b | test | 113 |
| semeval_b | train | 381 |

### Split Counts By Language

| lang | split_701020 | rows |
| --- | --- | --- |
| eng | dev | 250 |
| eng | test | 496 |
| eng | train | 1701 |
| fr | dev | 18 |
| fr | test | 35 |
| fr | train | 127 |
| pt | dev | 104 |
| pt | test | 220 |
| pt | train | 768 |

### Split Counts By Label

| label_norm | split_701020 | rows |
| --- | --- | --- |
| IDIOMATIC | dev | 73 |
| IDIOMATIC | test | 147 |
| IDIOMATIC | train | 509 |
| LITERAL | dev | 60 |
| LITERAL | test | 125 |
| LITERAL | train | 417 |
| UNKNOWN | dev | 239 |
| UNKNOWN | test | 479 |
| UNKNOWN | train | 1670 |

### Split Warnings

- None.
