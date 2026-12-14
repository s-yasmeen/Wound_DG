"""Binary segmentation and probability-calibration metrics."""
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


def brier_score(probabilities: np.ndarray, target: np.ndarray) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if probabilities.shape != target.shape:
        raise ValueError("Probabilities and target must have identical shapes")
    return float(np.mean((probabilities - target) ** 2))


def binary_entropy(probabilities: np.ndarray, epsilon: float = 1e-7) -> float:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), epsilon, 1 - epsilon)
    entropy = -(probabilities * np.log2(probabilities)
                + (1 - probabilities) * np.log2(1 - probabilities))
    return float(np.mean(entropy))


def expected_calibration_error(probabilities: np.ndarray, target: np.ndarray,
                               bins: int = 15) -> float:
    """Pixel-level ECE for foreground probability; interpret cautiously under class imbalance."""
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    if probabilities.shape != target.shape:
        raise ValueError("Probabilities and target must have identical shapes")
    if bins < 1:
        raise ValueError("bins must be positive")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        selected = ((probabilities >= edges[index]) &
                    (probabilities <= edges[index + 1] if index == bins - 1
                     else probabilities < edges[index + 1]))
        if np.any(selected):
            ece += float(selected.mean()) * abs(
                float(probabilities[selected].mean()) - float(target[selected].mean())
            )
    return float(ece)
