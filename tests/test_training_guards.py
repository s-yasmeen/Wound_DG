import pandas as pd
import pytest

from wounddg.engine import _check_train_validation_groups


def test_group_split_check_accepts_disjoint_ids(tmp_path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    pd.DataFrame({"patient_id": ["p1"], "episode_id": ["e1"]}).to_csv(train, index=False)
    pd.DataFrame({"patient_id": ["p2"], "episode_id": ["e2"]}).to_csv(val, index=False)
    assert set(_check_train_validation_groups(train, val)) == {"patient_id", "episode_id"}


def test_group_split_check_rejects_patient_leakage(tmp_path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    pd.DataFrame({"patient_id": ["p1"]}).to_csv(train, index=False)
    pd.DataFrame({"patient_id": ["p1"]}).to_csv(val, index=False)
    with pytest.raises(ValueError, match="Data leakage"):
        _check_train_validation_groups(train, val)
