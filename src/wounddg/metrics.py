"""Small, dependency-light binary segmentation metrics."""
from __future__ import annotations

import numpy as np


def _binary_arrays(prediction: np.ndarray, target: np.ndarray, threshold: float = 0.5):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shapes")
    return prediction >= threshold, target.astype(bool)


def dice_score(prediction: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    pred, truth = _binary_arrays(prediction, target, threshold)
    denominator = int(pred.sum()) + int(truth.sum())
    if denominator == 0:
        return 1.0
    return float(2 * np.logical_and(pred, truth).sum() / denominator)


def iou_score(prediction: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    pred, truth = _binary_arrays(prediction, target, threshold)
    union = int(np.logical_or(pred, truth).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, truth).sum() / union)
