import json
from pathlib import Path
import sys

import torch

from dataloader import create_json_dataloader
from composition_utils import COMPOSITION_FUNCTIONS
from algorithm_1 import train_algorithm_1
from algorithm_2 import train_algorithm_2


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def prepare_output_dir(config: dict) -> Path:
    output_dir = Path(config["output_dir"]) / config["experiment_name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_experiment(config: dict, train_loader, dev_loader, compose_fn):
    algorithm = config.get("algorithm", "algorithm_1")

    num_labels = train_loader.dataset.num_labels
    task_type = train_loader.dataset.task_type

    if algorithm == "algorithm_1":
        return train_algorithm_1(
            train_loader=train_loader,
            dev_loader=dev_loader,
            compose_fn=compose_fn,
            num_labels=num_labels,
            num_epochs=config["num_epochs"],
            lr=config["learning_rate"],
            hidden_size=config["hidden_size"],
            num_hidden_layers=config.get("num_hidden_layers", 3),
            task_type=task_type,
            device=config["device"],
        )

    if algorithm == "algorithm_2":
        return train_algorithm_2(
            train_loader=train_loader,
            dev_loader=dev_loader,
            compose_fn=compose_fn,
            num_labels=num_labels,
            embedding_dim=config["embedding_dim"],
            num_epochs=config["num_epochs"],
            lr=config["learning_rate"],
            hidden_size=config["hidden_size"],
            projection_hidden_size=config.get("projection_hidden_size", 128),
            lambda_aux=config.get("lambda_aux", 0.1),
            task_type=task_type,
            device=config["device"],
        )

    raise ValueError(f"Unknown algorithm: {algorithm}")


def main(config_path: str):
    config = load_config(config_path)
    output_dir = prepare_output_dir(config)

    save_json(config, output_dir / "config.json")

    require_vp = config.get("algorithm", "algorithm_1") == "algorithm_1"

    train_loader = create_json_dataloader(
        json_path=config["data_path"],
        task=config["task"],
        batch_size=config["batch_size"],
        shuffle=True,
        label2id=config.get("label2id"),
        dataset_filter=config.get("dataset_filter"),
        split_filter=config.get("train_split", "train"),
        require_vp=require_vp,
    )

    dev_loader = None
    if config.get("use_dev", True):
        dev_loader = create_json_dataloader(
            json_path=config["data_path"],
            task=config["task"],
            batch_size=config["batch_size"],
            shuffle=False,
            label2id=config.get("label2id"),
            dataset_filter=config.get("dataset_filter"),
            split_filter=config.get("dev_split", "dev"),
            require_vp=require_vp,
        )

    compose_name = config["composition"]

    if compose_name not in COMPOSITION_FUNCTIONS:
        raise ValueError(
            f"Unknown composition function '{compose_name}'. "
            f"Available: {list(COMPOSITION_FUNCTIONS.keys())}"
        )

    compose_fn = COMPOSITION_FUNCTIONS[compose_name]

    results = run_experiment(
        config=config,
        train_loader=train_loader,
        dev_loader=dev_loader,
        compose_fn=compose_fn,
    )

    model_dir = output_dir / "models"
    pred_dir = output_dir / "predictions"
    model_dir.mkdir(exist_ok=True)
    pred_dir.mkdir(exist_ok=True)

    metrics = []

    for epoch_output in results:
        epoch = epoch_output.epoch

        metrics.append({
            "epoch": epoch,
            "train_loss": epoch_output.train_loss,
            "dev_loss": epoch_output.dev_loss,
        })

        torch.save(
            epoch_output.model_state,
            model_dir / f"model_epoch_{epoch}.pt",
        )

        if epoch_output.classifier_state is not None:
            torch.save(
                epoch_output.classifier_state,
                model_dir / f"classifier_epoch_{epoch}.pt",
            )

        if epoch_output.paraphrase_projection_state is not None:
            torch.save(
                epoch_output.paraphrase_projection_state,
                model_dir / f"paraphrase_projection_epoch_{epoch}.pt",
            )

        save_json(
            epoch_output.train_predictions,
            pred_dir / f"train_predictions_epoch_{epoch}.json",
        )

        if epoch_output.dev_predictions is not None:
            save_json(
                epoch_output.dev_predictions,
                pred_dir / f"dev_predictions_epoch_{epoch}.json",
            )

    save_json(metrics, output_dir / "metrics.json")

    print(f"Experiment finished. Results saved to: {output_dir}")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config_algo1.json"
    main(config_path)