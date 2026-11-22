from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from composition_utils import (
    EpochOutput,
    SimilarityMLPClassifier,
    compute_similarity_features,
    save_epoch_output,
)


# ------------------------------------------------------------
# Algorithm 1 model
# ------------------------------------------------------------

class ParaphraseBasedCompositionModel(nn.Module):
    """
    Algorithm 1:
    Uses the gold paraphrase embedding as the semantic reference.
    """

    def __init__(
        self,
        classifier: nn.Module,
        compose_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.classifier = classifier
        self.compose_fn = compose_fn

    def forward(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
        vp: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        z = self.compose_fn(v1, v2)

        r = compute_similarity_features(
            v1=v1,
            v2=v2,
            z=z,
            vref=vp,
        )

        logits = self.classifier(r)

        return {
            "logits": logits,
            "features": r,
            "composed": z,
        }

def compute_loss(logits, labels, task_type: str):
    if task_type == "multilabel":
        return F.binary_cross_entropy_with_logits(logits, labels.float())

    if task_type == "singlelabel":
        return F.cross_entropy(logits, labels.long())

    raise ValueError(f"Unknown task_type: {task_type}")


def compute_predictions(logits, task_type: str):
    if task_type == "multilabel":
        probs = torch.sigmoid(logits.detach())
        preds = (probs >= 0.5).int()
        return probs, preds

    if task_type == "singlelabel":
        probs = torch.softmax(logits.detach(), dim=1)
        preds = torch.argmax(probs, dim=1)
        return probs, preds

    raise ValueError(f"Unknown task_type: {task_type}")
# ------------------------------------------------------------
# Run one epoch
# ------------------------------------------------------------

def run_epoch_algorithm_1(
    model: ParaphraseBasedCompositionModel,
    dataloader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    device: str,
    task_type: str = "singlelabel",
) -> Dict[str, Any]:

    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    total_items = 0
    predictions = []

    for batch in dataloader:

        ids = batch.get("id", None)
        w1 = batch.get("w1", None)
        w2 = batch.get("w2", None)
        paraphrase = batch.get("paraphrase", None)

        v1 = batch["v1"].to(device)
        v2 = batch["v2"].to(device)
        vp = batch["vp"].to(device)
        labels = batch["label"].to(device)

        with torch.set_grad_enabled(is_training):

            output = model(v1, v2, vp)

            logits = output["logits"]
            loss = compute_loss(logits, labels, task_type)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        probs, pred_labels = compute_predictions(logits, task_type)
        pred_labels = torch.argmax(probs, dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size

        for i in range(batch_size):
            item = {
                "gold": labels[i].detach().cpu().tolist()
                        if task_type == "multilabel"
                        else labels[i].item(),
                "pred": pred_labels[i].detach().cpu().tolist()
                        if task_type == "multilabel"
                        else pred_labels[i].item(),
                "probs": probs[i].cpu().tolist(),
                "features": output["features"][i].detach().cpu().tolist(),
            }

            if ids is not None:
                item["id"] = ids[i] if isinstance(ids, list) else ids[i].item()

            if w1 is not None:
                item["w1"] = w1[i]

            if w2 is not None:
                item["w2"] = w2[i]

            if paraphrase is not None:
                item["paraphrase"] = paraphrase[i]

            predictions.append(item)

    return {
        "loss": total_loss / total_items,
        "predictions": predictions,
    }


# ------------------------------------------------------------
# Train Algorithm 1
# ------------------------------------------------------------

def train_algorithm_1(
    train_loader: DataLoader,
    dev_loader: Optional[DataLoader],
    compose_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_labels: int,
    num_epochs: int = 20,
    lr: float = 1e-3,
    hidden_size: int = 32,
    num_hidden_layers: int = 3,
    task_type: str = "singlelabel",
    device: str = "cuda",
) -> list[EpochOutput]:

    classifier = SimilarityMLPClassifier(
        num_labels=num_labels,
        input_size=3,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        dropout=0.0,
    ).to(device)

    model = ParaphraseBasedCompositionModel(
        classifier=classifier,
        compose_fn=compose_fn,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_outputs = []

    for epoch in range(1, num_epochs + 1):

        train_result = run_epoch_algorithm_1(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            task_type=task_type,
            device=device,
        )

        dev_result = None
        if dev_loader is not None:
            dev_result = run_epoch_algorithm_1(
                model=model,
                dataloader=dev_loader,
                optimizer=None,
                task_type=task_type,
                device=device,
            )

        epoch_outputs.append(
            save_epoch_output(
                epoch=epoch,
                model=model,
                train_result=train_result,
                dev_result=dev_result,
            )
        )

    return epoch_outputs