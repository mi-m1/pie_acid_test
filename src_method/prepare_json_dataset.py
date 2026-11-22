# prepare_json_dataset.py

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import sys

def parse_npz_uid(uid: str):
    """
    Example:
        dice:data/raw/dice/huggingface_mmi01_DICE/train.csv:0

    Returns:
        source = dice
        row_id = 0
    """
    parts = str(uid).split(":")
    source = parts[0]
    row_id = int(parts[-1])
    return source, row_id


def to_jsonable_vector(x):
    if x is None:
        return None
    return np.asarray(x, dtype=float).tolist()


def safe_str(value):
    if pd.isna(value):
        return None
    return str(value)


def build_npz_index(aux):
    index = {}

    for i, uid in enumerate(aux["uid"].astype(str)):
        source, row_id = parse_npz_uid(uid)
        index[(source, row_id)] = i

    return index


def get_embedding(aux, key, i):
    has_key = f"has_{key}_embedding"

    if has_key in aux.files:
        if not bool(aux[has_key][i]):
            return None, False

    vector = aux[key][i]

    if np.all(vector == 0):
        return None, False

    return to_jsonable_vector(vector), True


def make_datapoint(
    row,
    aux,
    npz_idx,
    label_column,
    paraphrase_key,
):
    v1, has_v1 = get_embedding(aux, "w1_standalone", npz_idx)
    v2, has_v2 = get_embedding(aux, "w2_standalone", npz_idx)
    vp, has_vp = get_embedding(aux, paraphrase_key, npz_idx)

    if not has_v1 or not has_v2:
        return None

    label = row.get(label_column)

    if pd.isna(label):
        return None

    return {
        "id": str(aux["uid"][npz_idx]),
        "source": safe_str(row.get("source")),
        "lang": safe_str(row.get("lang")),
        "split": safe_str(row.get("split_701020")),
        "row_id": int(row.get("row_id")),

        "w1": safe_str(row.get("modifier")),
        "w2": safe_str(row.get("head")),
        "head": safe_str(row.get("head")),
        "modifier": safe_str(row.get("modifier")),
        "expression": safe_str(row.get("expression")),

        "paraphrase": safe_str(row.get("canonical_paraphrase")),
        "raw_paraphrase": safe_str(row.get("raw_paraphrase")),
        "paraphrase_candidates": safe_str(row.get("paraphrase_candidates")),

        "label": safe_str(label),
        "label_column": label_column,

        "compositionality_score": (
            None if pd.isna(row.get("compositionality_score"))
            else float(row.get("compositionality_score"))
        ),
        "compositionality_score_norm": (
            None if pd.isna(row.get("compositionality_score_norm"))
            else float(row.get("compositionality_score_norm"))
        ),
        "compositionality_bin": safe_str(row.get("compositionality_bin")),
        "contribution_label": safe_str(row.get("contribution_label")),
        "label_binary": safe_str(row.get("label_binary")),

        "v1": v1,
        "v2": v2,
        "vp": vp,
        "has_vp": has_vp,
        "paraphrase_key": paraphrase_key,
    }


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def prepare_json_dataset(
    csv_path,
    npz_path,
    output_dir,
    label_column,
    paraphrase_key,
    split_column,
):
    df = pd.read_csv(csv_path)
    aux = np.load(npz_path, allow_pickle=True)

    npz_index = build_npz_index(aux)

    grouped = {}

    skipped_no_npz = 0
    skipped_invalid = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing JSON dataset"):

        source = str(row["source"])
        row_id = int(row["row_id"])
        split = str(row[split_column])

        key = (source, row_id)

        if key not in npz_index:
            skipped_no_npz += 1
            continue

        npz_idx = npz_index[key]

        datapoint = make_datapoint(
            row=row,
            aux=aux,
            npz_idx=npz_idx,
            label_column=label_column,
            paraphrase_key=paraphrase_key,
        )

        if datapoint is None:
            skipped_invalid += 1
            continue

        corpus = datapoint["source"]

        grouped.setdefault(corpus, {})
        grouped[corpus].setdefault(split, [])
        grouped[corpus][split].append(datapoint)

    output_dir = Path(output_dir)

    summary = {
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
        "label_column": label_column,
        "paraphrase_key": paraphrase_key,
        "split_column": split_column,
        "skipped_no_npz": skipped_no_npz,
        "skipped_invalid": skipped_invalid,
        "corpora": {},
    }

    for corpus, split_data in grouped.items():

        summary["corpora"][corpus] = {}

        for split, records in split_data.items():

            out_path = output_dir / corpus / f"{split}.json"

            save_json(records, out_path)

            summary["corpora"][corpus][split] = {
                "n": len(records),
                "path": str(out_path),
                "with_paraphrase": sum(1 for r in records if r["has_vp"]),
                "without_paraphrase": sum(1 for r in records if not r["has_vp"]),
            }

    save_json(summary, output_dir / "dataset_summary.json")

    print("Done.")
    print(f"Output directory: {output_dir}")
    print(f"Skipped because no NPZ match: {skipped_no_npz}")
    print(f"Skipped invalid/no embeddings/label: {skipped_invalid}")


def main():

    csv_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "embeddings/all_with_splits.csv"
    )

    npz_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "embeddings/xlm-roberta-base/vectors.npz"
    )

    output_dir = (
        sys.argv[3]
        if len(sys.argv) > 3
        else "embeddings/json/xlm-roberta-base"
    )

    label_column = (
        sys.argv[4]
        if len(sys.argv) > 4
        else "contribution_label"
    )

    paraphrase_key = (
        sys.argv[5]
        if len(sys.argv) > 5
        else "canonical_paraphrase"
    )

    split_column = (
        sys.argv[6]
        if len(sys.argv) > 6
        else "split_701020"
    )

    prepare_json_dataset(
        csv_path=csv_path,
        npz_path=npz_path,
        output_dir=output_dir,
        label_column=label_column,
        paraphrase_key=paraphrase_key,
        split_column=split_column,
    )


if __name__ == "__main__":
    main()