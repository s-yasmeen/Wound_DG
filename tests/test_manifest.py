import pandas as pd
import pytest

from wounddg.manifest import assert_group_disjoint


def test_group_disjoint_passes():
    frame = pd.DataFrame({
        "patient_id": ["p1", "p2"],
        "episode_id": ["e1", "e2"],
        "split": ["train", "test"],
    })
    assert_group_disjoint(frame)


def test_patient_leakage_fails():
    frame = pd.DataFrame({
        "patient_id": ["p1", "p1"],
        "episode_id": ["e1", "e2"],
        "split": ["train", "test"],
    })
    with pytest.raises(ValueError, match="Leakage detected"):
        assert_group_disjoint(frame)


def test_missing_patient_ids_fails_closed():
    frame = pd.DataFrame({"episode_id": ["e1"], "split": ["train"]})
    with pytest.raises(ValueError, match="missing columns"):
        assert_group_disjoint(frame)
