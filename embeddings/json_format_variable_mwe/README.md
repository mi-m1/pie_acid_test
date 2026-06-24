# Variable-Length MWE JSON

This directory contains a separate JSON export for labeled SemEval-B and DICE
rows where expressions are not restricted to binary noun compounds. The revised
`unified.csv` no longer uses SemEval-A as the main idiom source.

The export includes labeled rows with usable canonical paraphrase embeddings:

- `semeval_b`: 548 rows
- `dice`: 782 rows

Total: 1,330 rows.

One labeled SemEval-B row is not included because it has no usable canonical
paraphrase embedding in the current processed data.

## Schema

Each JSON record has fixed metadata fields and variable word/vector fields:

```json
{
  "id": "row_1011",
  "dataset": "semeval_b",
  "lang": "eng",
  "expression": "home run",
  "n_words": 2,
  "paraphrase": "baseball run",
  "vp": [0.0],
  "label": "IDIOMATIC",
  "label_head_modifier": "UNKNOWN",
  "label_idiomaticity": "IDIOMATIC",
  "split": "test",
  "original_split": "train",
  "w1": "home",
  "w2": "run",
  "v1": [0.0],
  "v2": [0.0]
}
```

For longer expressions, fields continue as `w3`, `v3`, ..., up to `n_words`.

Fields:

- `dataset`: source dataset, either `semeval_b` or `dice`.
- `split`: normalized split for train/dev/test filtering.
- `original_split`: original dataset split when present; otherwise empty.
- `label`: backward-compatible label field. For this variable-length MWE export it matches `label_idiomaticity`.
- `label_head_modifier`: head/modifier compositionality target, one of `LOW`, `MID`, `HIGH`, or `UNKNOWN`. It is `UNKNOWN` for SemEval-B and DICE.
- `label_idiomaticity`: idiomatic/literal target, either `IDIOMATIC` or `LITERAL` for all rows in this export.

## Files

The files are sharded when needed because full JSON arrays can exceed GitHub's
recommended single-file size. Each `.part-*.json` file is a valid JSON array.
The manifest records row counts, checksums, schema fields, and part names.

| Directory | Model | Rows | Parts | Vector dim |
| --- | --- | ---: | ---: | ---: |
| `xlm-roberta-base_semevalb-dice/` | `xlm-roberta-base` | 1,330 | 1 | 768 |
| `BAAI-bge-m3_semevalb-dice/` | `BAAI/bge-m3` | 1,330 | 2 | 1024 |

## Loading

```python
import json
from pathlib import Path

records = []
for part in sorted(Path("xlm-roberta-base_semevalb-dice").glob("*.part-*.json")):
    records.extend(json.loads(part.read_text()))

train_records = [record for record in records if record["split"] == "train"]
idiomatic_records = [
    record for record in records
    if record["label_idiomaticity"] == "IDIOMATIC"
]

print(len(records), len(train_records), len(idiomatic_records))
```
