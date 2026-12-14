from pathlib import Path

import pandas as pd
import pytest

from wounddg.manifest import build_paired_manifest, load_manifest


def test_build_paired_manifest_matches_by_stem(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    (images / "case_01.jpg").write_bytes(b"image")
    (masks / "case_01.png").write_bytes(b"mask")

    target = tmp_path / "manifests" / "train.csv"
    frame = build_paired_manifest(images, masks, "demo", "train", target)

    assert len(frame) == 1
    loaded = load_manifest(target)
    assert loaded.iloc[0]["dataset"] == "demo"
    assert pd.isna(loaded.iloc[0]["patient_id"])


def test_pairing_mismatch_fails(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    (images / "case_01.jpg").write_bytes(b"image")

    with pytest.raises(ValueError, match="pairing mismatch"):
        build_paired_manifest(images, masks, "demo", "train", tmp_path / "out.csv")


def test_duplicate_stems_fail(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    (images / "case_01.jpg").write_bytes(b"image")
    (images / "case_01.png").write_bytes(b"image")
    (masks / "case_01.png").write_bytes(b"mask")

    with pytest.raises(ValueError, match="Duplicate filename stem"):
        build_paired_manifest(images, masks, "demo", "train", tmp_path / "out.csv")
