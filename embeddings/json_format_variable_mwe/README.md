# Variable-Length MWE JSON

This directory contains a separate JSON export for the labeled SemEval-A and
DICE rows where expressions are not restricted to binary noun compounds.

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
  "label_head_modifier": "UNKNOWN",
  "label_idiomaticity": "LITERAL",
  "split": "test",
  "original_split": "train",
  "w1": "double",
  "w2": "dutch",
  "v1": [0.0],
  "v2": [0.0]
}
```

For longer expressions, fields continue as `w3`, `v3`, ..., up to `n_words`.

Fields:

- `dataset`: source dataset, either `semeval_a` or `dice`.
- `split`: normalized split for train/dev/test filtering.
- `original_split`: original dataset split when present; otherwise empty.
- `label`: backward-compatible label field. For this variable-length MWE export it matches `label_idiomaticity`.
- `label_head_modifier`: head/modifier compositionality target, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`. It is `UNKNOWN` for SemEval-A and DICE.
- `label_idiomaticity`: idiomatic/literal target, either `IDIOMATIC` or `LITERAL` for all rows in this export.

## Files

The files are sharded because the full JSON arrays are larger than GitHub's
single-file limit. Each `.part-*.json` file is a valid JSON array. The manifest
records row counts, checksums, schema fields, and part names.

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

train_records = [record for record in records if record["split"] == "train"]
idiomatic_records = [
    record for record in records
    if record["label_idiomaticity"] == "IDIOMATIC"
]

print(len(records), len(train_records), len(idiomatic_records))
```
