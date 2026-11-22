from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from composition_utils import (
    EpochOutput,
    SimilarityClassifier,
    compute_similarity_features,
    save_epoch_output,
)

import copy

# ------------------------------------------------------------
# Paraphrase projection P
# ------------------------------------------------------------

class ParaphraseProjection(nn.Module):
    """
    Learns a latent paraphrase/reference vector from v1 and v2.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_size: int = 128,
    ):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, embedding_dim),
        )

    def forward(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
    ) -> torch.Tensor:

        x = torch.cat([v1, v2], dim=1)
        return self.projection(x)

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
# Algorithm 2 model
# ------------------------------------------------------------

class LearnedParaphraseCompositionModel(nn.Module):
    """
    Algorithm 2:
    Learns a latent paraphrase representation and uses it as
    the semantic reference for classification.
    """

    def __init__(
        self,
        classifier: nn.Module,
        paraphrase_projection: nn.Module,
        compose_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.classifier = classifier
        self.paraphrase_projection = paraphrase_projection
        self.compose_fn = compose_fn

    def forward(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        vp_hat = self.paraphrase_projection(v1, v2)

        z = self.compose_fn(v1, v2)

        r = compute_similarity_features(
            v1=v1,
            v2=v2,
            z=z,
            vref=vp_hat,
        )

        logits = self.classifier(r)

        return {
            "logits": logits,
            "features": r,
            "composed": z,
            "vp_hat": vp_hat,
        }


# ------------------------------------------------------------
# Run one epoch
# ------------------------------------------------------------

def run_epoch_algorithm_2(
    model: LearnedParaphraseCompositionModel,
    dataloader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    device: str,
    lambda_aux: float = 0.1,
    task_type: str = "singlelabel",
) -> Dict[str, Any]:

    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    total_classification_loss = 0.0
    total_paraphrase_loss = 0.0
    total_items = 0
    predictions = []

    for batch in dataloader:

        ids = batch.get("id", None)
        w1 = batch.get("w1", None)
        w2 = batch.get("w2", None)
        paraphrase = batch.get("paraphrase", None)

        v1 = batch["v1"].to(device)
        v2 = batch["v2"].to(device)
        labels = batch["label"].to(device)

        # has_vp = "vp" in batch and batch["vp"] is not None
        has_vp = batch["has_vp"].to(device)

        with torch.set_grad_enabled(is_training):

            output = model(v1, v2)

            logits = output["logits"]
            vp_hat = output["vp_hat"]

            classification_loss = compute_loss(logits, labels, task_type)

            if has_vp.any():
                vp_ref = batch["vp"].to(device)

                paraphrase_loss_per_item = 1 - F.cosine_similarity(
                    vp_hat,
                    vp_ref,
                    dim=1,
                )

                paraphrase_loss = paraphrase_loss_per_item[has_vp].mean()
            else:
                paraphrase_loss = torch.tensor(0.0, device=device)

            loss = classification_loss + lambda_aux * paraphrase_loss

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        probs, pred_labels = compute_predictions(logits, task_type)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_classification_loss += classification_loss.item() * batch_size
        total_paraphrase_loss += paraphrase_loss.item() * batch_size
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
                "vp_hat": output["vp_hat"][i].detach().cpu().tolist(),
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
        "classification_loss": total_classification_loss / total_items,
        "paraphrase_loss": total_paraphrase_loss / total_items,
        "predictions": predictions,
    }


# ------------------------------------------------------------
# Train Algorithm 2
# ------------------------------------------------------------

def train_algorithm_2(
    train_loader: DataLoader,
    dev_loader: Optional[DataLoader],
    compose_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_labels: int,
    embedding_dim: int,
    num_epochs: int = 20,
    lr: float = 1e-3,
    hidden_size: int = 32,
    projection_hidden_size: int = 128,
    lambda_aux: float = 0.1,
    task_type: str = "singlelabel",
    device: str = "cuda",
) -> list[EpochOutput]:

    classifier = SimilarityClassifier(
        num_labels=num_labels,
        hidden_size=hidden_size,
    ).to(device)

    paraphrase_projection = ParaphraseProjection(
        embedding_dim=embedding_dim,
        hidden_size=projection_hidden_size,
    ).to(device)

    model = LearnedParaphraseCompositionModel(
        classifier=classifier,
        paraphrase_projection=paraphrase_projection,
        compose_fn=compose_fn,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_outputs = []

    for epoch in range(1, num_epochs + 1):

        train_result = run_epoch_algorithm_2(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            lambda_aux=lambda_aux,
            task_type=task_type,
        )

        dev_result = None
        if dev_loader is not None:
            dev_result = run_epoch_algorithm_2(
                    model=model,
                    dataloader=dev_loader,
                    optimizer=None,
                    device=device,
                    lambda_aux=lambda_aux,
                    task_type=task_type,
            )

        epoch_output = save_epoch_output(
            epoch=epoch,
            model=model,
            train_result=train_result,
            dev_result=dev_result,
        )

        epoch_output.classifier_state = copy.deepcopy(
            model.classifier.state_dict()
        )

        epoch_output.paraphrase_projection_state = copy.deepcopy(
            model.paraphrase_projection.state_dict()
        )

        epoch_outputs.append(epoch_output)

    return epoch_outputs