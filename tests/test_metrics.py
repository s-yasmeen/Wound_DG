import numpy as np
import pytest

from wounddg.metrics import (
    binary_entropy, brier_score, dice_score, expected_calibration_error, iou_score,
)


def test_perfect_overlap():
    mask = np.array([[0, 1], [1, 0]])
    assert dice_score(mask, mask) == 1.0
    assert iou_score(mask, mask) == 1.0


def test_no_overlap():
    pred = np.array([[1, 0], [0, 0]])
    target = np.array([[0, 1], [0, 0]])
    assert dice_score(pred, target) == 0.0
    assert iou_score(pred, target) == 0.0


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        dice_score(np.zeros((2, 2)), np.zeros((3, 3)))


def test_brier_perfect_probabilities():
    target = np.array([0.0, 1.0])
    assert brier_score(target, target) == 0.0


def test_entropy_is_low_for_confident_predictions():
    assert binary_entropy(np.array([0.001, 0.999])) < binary_entropy(np.array([0.5, 0.5]))


def test_ece_is_zero_for_perfect_calibration_bins():
    probabilities = np.array([0.0, 1.0])
    target = np.array([0.0, 1.0])
    assert expected_calibration_error(probabilities, target, bins=2) == 0.0
