"""Prediction and the metrics fixed in the proposal."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.augment import corrupt, normalize
from src.data import NUM_CLASSES


@torch.no_grad()
def predict(model, images, mean, std, device, corruption=None, batch_size: int = 256):
    """Logits (on CPU) for cached uint8 images, optionally corrupted before normalizing."""
    model.eval()
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].to(device).float() / 255.0
        if corruption is not None:
            batch = corrupt(batch, *corruption, start_index=start)
        outputs.append(model(normalize(batch, mean, std)).cpu())
    return torch.cat(outputs)


def classification_metrics(targets, predictions) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=list(range(NUM_CLASSES)),
                                   average="macro", zero_division=0)),
    }


def robustness_summary(clean_accuracy: float, corrupted: dict[str, float]) -> dict[str, float]:
    mca = float(np.mean(list(corrupted.values())))
    return {"mean_corrupted_accuracy": mca, "robustness_gap": clean_accuracy - mca}


def confusion(targets, predictions) -> np.ndarray:
    return confusion_matrix(targets, predictions, labels=list(range(NUM_CLASSES)))


def per_class_recall(matrix: np.ndarray) -> np.ndarray:
    support = matrix.sum(axis=1)
    return np.divide(np.diag(matrix), support, out=np.full(len(matrix), np.nan),
                     where=support > 0)


def epochs_to_reach(values: list[float], threshold: float = 0.95) -> int | None:
    return next((epoch for epoch, v in enumerate(values, start=1) if v >= threshold), None)
