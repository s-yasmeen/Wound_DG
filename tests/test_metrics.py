import numpy as np
import pytest

from wounddg.metrics import dice_score, iou_score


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
