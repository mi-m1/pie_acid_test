import json
from itertools import product
from pathlib import Path


DATA_PATH = "embeddings/json/xlm-roberta-base_compounds.json"
OUTPUT_DIR = "experiments"
CONFIG_DIR = Path("configs")
CONFIG_DIR.mkdir(exist_ok=True)


algo1_grid = {
    "composition": ["avg", "add", "mult", "comb"],
    "learning_rate": [0.001, 0.0005, 0.0001],
    "hidden_size": [16, 32, 70],
    "batch_size": [16, 32, 64],
    "num_epochs": [50, 100, 200],
    "num_hidden_layers": [1, 2, 3, 5, 10],
}

tasks = {
    "head_modifier": {
        "label2id": {"LOW": 0, "HIGH": 1}
    },
    "idiomaticity": {
        "label2id": {"LITERAL": 0, "IDIOMATIC": 1}
    },
    "combined_multilabel": {
        "label2id": None
    },
}

corpora = ["nc"]


config_id = 0

keys = list(algo1_grid.keys())

for task_name, task_info in tasks.items():
    for corpus in corpora:
        for values in product(*(algo1_grid[k] for k in keys)):

            params = dict(zip(keys, values))

            experiment_name = (
                f"alg1_{config_id:05d}_"
                f"{corpus}_{task_name}_"
                f"{params['composition']}_"
                f"lr{params['learning_rate']}_"
                f"h{params['hidden_size']}_"
                f"l{params['num_hidden_layers']}_"
                f"b{params['batch_size']}_"
                f"e{params['num_epochs']}"
            )

            config = {
                "experiment_name": experiment_name,
                "output_dir": OUTPUT_DIR,

                "data_path": DATA_PATH,
                "dataset_filter": corpus,

                "train_split": "train",
                "dev_split": "dev",

                "task": task_name,

                "algorithm": "algorithm_1",

                "composition": params["composition"],

                "batch_size": params["batch_size"],
                "num_epochs": params["num_epochs"],
                "learning_rate": params["learning_rate"],
                "hidden_size": params["hidden_size"],
                "num_hidden_layers": params["num_hidden_layers"],

                "device": "cpu",
            }

            if task_info["label2id"] is not None:
                config["label2id"] = task_info["label2id"]

            config_filename = CONFIG_DIR / f"config_algo1_{config_id:05d}.json"

            with open(config_filename, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)

            config_id += 1

print(f"Generated {config_id} config files in {CONFIG_DIR}")