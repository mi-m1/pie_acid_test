# Variable-Length MWE JSON

This directory contains a separate JSON export for the labeled SemEval and DICE
rows where expressions are not restricted to binary noun compounds.

The export includes:

- `semeval_a`: 7,712 rows
- `dice`: 2,066 rows

Total: 9,778 rows.

`semeval_b` is not included in this labeled export because every `semeval_b`
row in the current `data/processed/unified.csv` has `label_binary = UNKNOWN`.
It can be exported separately if unlabeled examples are needed.

## Schema

Each JSON record has fixed metadata fields and variable word/vector fields:

```json
{
  "id": "row_1011",
  "dataset": "semeval_a",
  "lang": "eng",
  "expression": "double dutch",
  "n_words": 2,
  "paraphrase": "gibberish",
  "vp": [0.0],
  "label": "LITERAL",
  "split": "test",
  "w1": "double",
  "w2": "dutch",
  "v1": [0.0],
  "v2": [0.0]
}
```

For longer expressions, fields continue as `w3`, `v3`, ..., up to `n_words`.

## Files

The files are sharded because the full JSON arrays are larger than GitHub's
single-file limit. Each `.part-*.json` file is a valid JSON array. The manifest
records row counts, checksums, and part names.

| Directory | Model | Rows | Parts | Vector dim |
| --- | --- | ---: | ---: | ---: |
| `xlm-roberta-base_semeval-dice/` | `xlm-roberta-base` | 9,778 | 6 | 768 |
| `BAAI-bge-m3_semeval-dice/` | `BAAI/bge-m3` | 9,778 | 7 | 1024 |

## Loading

```python
import json
from pathlib import Path

records = []
for part in sorted(Path("xlm-roberta-base_semeval-dice").glob("*.part-*.json")):
    records.extend(json.loads(part.read_text()))

print(len(records))
```
