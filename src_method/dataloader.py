import json
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader


class JSONCompositionDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        task: str,
        label2id: Optional[dict] = None,
        dataset_filter: Optional[str] = None,
        split_filter: Optional[str] = None,
        require_vp: bool = False,
    ):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"Loaded {len(data)} items from {json_path}")
        print("Available datasets:", sorted(set(item.get("dataset") for item in data)))
        print("Available splits:", sorted(set(item.get("split") for item in data)))

        if dataset_filter is not None:
            data = [item for item in data if item.get("dataset") == dataset_filter]

        if split_filter is not None:
            data = [item for item in data if item.get("split") == split_filter]

        if require_vp:
            data = [item for item in data if item.get("vp") is not None]

        self.task = task
        self.label2id = label2id
        self.data = [item for item in data if self._build_label(item) is not None]

        if self.task == "combined_multilabel":
            self.num_labels = 3
            self.task_type = "multilabel"
        else:
            if self.label2id is None:
                raise ValueError(f"label2id is required for task={self.task}")
            self.num_labels = len(self.label2id)
            self.task_type = "singlelabel"

        if len(self.data) == 0:
            raise ValueError(
                "Dataset is empty after filtering/label validation. "
                f"json_path={json_path}, dataset_filter={dataset_filter}, "
                f"split_filter={split_filter}, require_vp={require_vp}, task={task}"
            )

        print(f"Loaded {len(self.data)} valid items after filtering.")
        print(f"Task: {self.task} | task_type: {self.task_type} | num_labels: {self.num_labels}")

    def __len__(self):
        return len(self.data)

    def _label_to_id(self, label):
        if isinstance(label, int):
            return label

        if self.label2id is None:
            raise ValueError(
                f"Label '{label}' is not an integer and no label2id was provided."
            )

        if label not in self.label2id:
            raise ValueError(
                f"Unknown label '{label}'. Available labels: {list(self.label2id.keys())}"
            )

        return self.label2id[label]

    def _build_label(self, item):
        if self.task == "head_modifier":
            label = item.get("label_head_modifier")
            if label not in {"LOW", "HIGH"}:
                return None
            return torch.tensor(self._label_to_id(label), dtype=torch.long)

        if self.task == "idiomaticity":
            label = item.get("label_idiomaticity")
            if label not in {"LITERAL", "IDIOMATIC"}:
                return None
            return torch.tensor(self._label_to_id(label), dtype=torch.long)

        if self.task == "combined_multilabel":
            hm = item.get("label_head_modifier")
            idiom = item.get("label_idiomaticity")

            if idiom == "IDIOMATIC":
                y = [0.0, 0.0, 1.0]
            elif hm == "LOW":
                y = [1.0, 0.0, 0.0]
            elif hm == "HIGHT":
                y = [0.0, 1.0, 0.0]
            elif hm in {"MID", "EQUAL"}:
                y = [1.0, 1.0, 0.0]
            else:
                return None

            return torch.tensor(y, dtype=torch.float)

        raise ValueError(f"Unknown task: {self.task}")

    def __getitem__(self, idx):
        item = self.data[idx]

        vp = item.get("vp")
        has_vp = vp is not None

        output = {
            "id": item.get("id", idx),
            "dataset": item.get("dataset"),
            "lang": item.get("lang"),
            "split": item.get("split"),
            "original_split": item.get("original_split"),
            "w1": item.get("w1"),
            "w2": item.get("w2"),
            "paraphrase": item.get("paraphrase"),

            "v1": torch.tensor(item["v1"], dtype=torch.float),
            "v2": torch.tensor(item["v2"], dtype=torch.float),

            "label": self._build_label(item),
            "has_vp": torch.tensor(has_vp, dtype=torch.bool),
        }

        if has_vp:
            output["vp"] = torch.tensor(vp, dtype=torch.float)
        else:
            output["vp"] = torch.zeros_like(output["v1"])

        return output


def create_json_dataloader(
    json_path: str,
    task: str,
    batch_size: int = 32,
    shuffle: bool = True,
    label2id: Optional[dict] = None,
    dataset_filter: Optional[str] = None,
    split_filter: Optional[str] = None,
    require_vp: bool = False,
):
    dataset = JSONCompositionDataset(
        json_path=json_path,
        task=task,
        label2id=label2id,
        dataset_filter=dataset_filter,
        split_filter=split_filter,
        require_vp=require_vp,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )