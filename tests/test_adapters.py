from pathlib import Path

from wounddg.adapters import (
    build_fuseg_manifests, build_lower_limb_manifest, build_woundsdb_manifest,
)


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"placeholder")


def test_lower_limb_adapter(tmp_path):
    root = tmp_path / "lower_limb"
    _touch(root / "Wound_Main" / "img001.jpg")
    _touch(root / "Wound_Masked" / "img001.jpg")
    output = tmp_path / "lower.csv"
    frame = build_lower_limb_manifest(root, output)
    assert len(frame) == 1
    assert frame.iloc[0]["dataset"] == "lower_limb_feet_v3"


def test_fuseg_adapter_preserves_official_splits(tmp_path):
    root = tmp_path / "fuseg"
    for split in ("train", "validation"):
        _touch(root / split / "images" / "001.png")
        _touch(root / split / "labels" / "001.png")
    result = build_fuseg_manifests(root, tmp_path / "manifests")
    assert len(result["train"]) == 1
    assert len(result["validation"]) == 1
    assert set(result["train"]["split"]) == {"train"}


def test_woundsdb_adapter_extracts_group_ids(tmp_path):
    root = tmp_path / "woundsdb" / "patients"
    scene = root / "case_3" / "day_2" / "data" / "scene_1"
    _touch(scene / "photo.jpg")
    _touch(scene / "mask.png")
    frame = build_woundsdb_manifest(root, tmp_path / "woundsdb.csv")
    assert frame.iloc[0]["patient_id"] == "case_3"
    assert frame.iloc[0]["episode_id"] == "case_3/day_2"
