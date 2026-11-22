import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Composition functions
# ------------------------------------------------------------

def compose_add(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    return v1 + v2


def compose_avg(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    return (v1 + v2) / 2


def compose_mult(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    return v1 * v2


def compose_comb(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    return v1 + v2 + (v1 * v2)


COMPOSITION_FUNCTIONS = {
    "add": compose_add,
    "avg": compose_avg,
    "mult": compose_mult,
    "comb": compose_comb,
}


# ------------------------------------------------------------
# Embedding wrapper
# ------------------------------------------------------------

class EmbeddingModel:
    """
    Wrapper for any embedding model.

    The encoder must receive a list of strings and return a tensor
    with shape [batch_size, embedding_dim].
    """

    def __init__(self, encoder: Callable[[List[str]], torch.Tensor], device: str):
        self.encoder = encoder
        self.device = device

    def encode(self, texts: List[str]) -> torch.Tensor:
        vectors = self.encoder(texts)

        if not isinstance(vectors, torch.Tensor):
            vectors = torch.tensor(vectors, dtype=torch.float)

        return vectors.to(self.device)


# ------------------------------------------------------------
# Classifier
# ------------------------------------------------------------

class SimilarityClassifier(nn.Module):
    """
    Classifier over r = [s1, s2, sc].
    """

    def __init__(self, num_labels: int, hidden_size: int = 32):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.classifier(r)

class SimilarityMLPClassifier(nn.Module):
    """
    MLP classifier over r = [s1, s2, sc].

    Inspired by the paper's MLP setup:
    3 hidden layers, 70 neurons per layer.
    """

    def __init__(
        self,
        num_labels: int,
        input_size: int = 3,
        hidden_size: int = 70,
        num_hidden_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()

        layers = []
        current_size = input_size

        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(current_size, hidden_size))
            layers.append(nn.ReLU())

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            current_size = hidden_size

        layers.append(nn.Linear(current_size, num_labels))

        self.classifier = nn.Sequential(*layers)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.classifier(r)
# ------------------------------------------------------------
# Shared outputs
# ------------------------------------------------------------

@dataclass
class EpochOutput:
    epoch: int
    train_loss: float
    dev_loss: Optional[float]
    model_state: Dict[str, Any]
    train_predictions: List[Dict[str, Any]]
    dev_predictions: Optional[List[Dict[str, Any]]]
    classifier_state: Optional[Dict[str, Any]] = None
    paraphrase_projection_state: Optional[Dict[str, Any]] = None


# ------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------

def compute_similarity_features(
    v1: torch.Tensor,
    v2: torch.Tensor,
    z: torch.Tensor,
    vref: torch.Tensor,
) -> torch.Tensor:
    """
    Computes r = [cos(v1, vref), cos(v2, vref), cos(z, vref)].
    """

    s1 = F.cosine_similarity(v1, vref, dim=1)
    s2 = F.cosine_similarity(v2, vref, dim=1)
    sc = F.cosine_similarity(z, vref, dim=1)

    return torch.stack([s1, s2, sc], dim=1)


def save_epoch_output(
    epoch: int,
    model: nn.Module,
    train_result: Dict[str, Any],
    dev_result: Optional[Dict[str, Any]],
) -> EpochOutput:

    return EpochOutput(
        epoch=epoch,
        train_loss=train_result["loss"],
        dev_loss=None if dev_result is None else dev_result["loss"],
        model_state=copy.deepcopy(model.state_dict()),
        train_predictions=train_result["predictions"],
        dev_predictions=None if dev_result is None else dev_result["predictions"],
    )
