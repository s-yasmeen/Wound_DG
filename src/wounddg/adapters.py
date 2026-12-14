"""Dataset-specific manifest builders for published folder layouts."""
from pathlib import Path

import pandas as pd

from wounddg.manifest import build_paired_manifest


def build_lower_limb_manifest(dataset_root, output_csv, split="unspecified"):
    """Pair Wound_Main and Wound_Masked from Mendeley release v3."""
    root = Path(dataset_root)
    images = root / "Wound_Main"
    masks = root / "Wound_Masked"
    if not images.is_dir() or not masks.is_dir():
        raise FileNotFoundError(
            "Expected Wound_Main/ and Wound_Masked/ directories under dataset_root"
        )
    return build_paired_manifest(
        images, masks, "lower_limb_feet_v3", split, output_csv,
        image_extensions=(".jpg", ".jpeg", ".png"),
        mask_extensions=(".jpg", ".jpeg", ".png"),
    )


def build_fuseg_manifests(dataset_root, output_dir):
    """Build official FUSeg train and validation manifests from images/labels folders."""
    root, output = Path(dataset_root), Path(output_dir)
    result = {}
    for split in ("train", "validation"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Expected FUSeg folder layout: {split}/images and {split}/labels"
            )
        target = output / f"fuseg_{split}.csv"
        result[split] = build_paired_manifest(
            image_dir, label_dir, "fuseg", split, target,
            image_extensions=(".png", ".jpg", ".jpeg"),
            mask_extensions=(".png", ".jpg", ".jpeg"),
        )
    return result


def build_woundsdb_manifest(dataset_root, output_csv):
    """Build a photo/mask manifest from WoundsDB patients/case/day/data/scene folders."""
    root = Path(dataset_root)
    records = []
    for photo in sorted(root.rglob("photo.jpg")):
        scene = photo.parent
        mask = scene / "mask.png"
        if not mask.is_file():
            continue
        parts = photo.parts
        case_ids = [part for part in parts if part.startswith("case_")]
        day_ids = [part for part in parts if part.startswith("day_")]
        records.append({
            "image_path": str(photo),
            "mask_path": str(mask),
            "dataset": "woundsdb",
            "split": "unspecified",
            "patient_id": case_ids[-1] if case_ids else "",
            "episode_id": "/".join([case_ids[-1], day_ids[-1]])
                if case_ids and day_ids else "",
        })
    if not records:
        raise FileNotFoundError(
            "No photo.jpg/mask.png pairs found. Point dataset_root to the WoundsDB "
            "unprocessed patients directory and inspect the release layout."
        )
    frame = pd.DataFrame(records)
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
