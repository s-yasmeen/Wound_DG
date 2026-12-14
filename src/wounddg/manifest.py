"""Dataset manifest validation and leakage checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS = {"image_path", "mask_path", "dataset", "split"}
GROUP_COLUMNS = ("patient_id", "episode_id")


@dataclass(frozen=True)
class ManifestAudit:
    rows: int
    datasets: tuple[str, ...]
    splits: tuple[str, ...]
    missing_images: int
    missing_masks: int


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a CSV manifest and validate its minimum schema."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Manifest contains no records")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required manifest fields cannot be null")
    return frame


def audit_manifest(frame: pd.DataFrame, check_files: bool = True) -> ManifestAudit:
    """Summarize manifest coverage and optionally check local file paths."""
    missing_images = missing_masks = 0
    if check_files:
        missing_images = sum(not Path(p).is_file() for p in frame["image_path"])
        missing_masks = sum(not Path(p).is_file() for p in frame["mask_path"])
    return ManifestAudit(
        rows=len(frame),
        datasets=tuple(sorted(frame["dataset"].astype(str).unique())),
        splits=tuple(sorted(frame["split"].astype(str).unique())),
        missing_images=missing_images,
        missing_masks=missing_masks,
    )


def assert_group_disjoint(
    frame: pd.DataFrame,
    group_columns: Iterable[str] = GROUP_COLUMNS,
    split_column: str = "split",
) -> None:
    """Raise on missing group metadata or if a group crosses data splits."""
    columns = list(group_columns)
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f"Cannot verify group leakage; missing columns: {sorted(absent)}")
    if split_column not in frame.columns:
        raise ValueError(f"Missing split column: {split_column}")
    verified = 0
    for column in columns:
        values = frame[column].dropna().astype(str).str.strip()
        values = values[~values.isin(["", "nan", "None"])]
        if values.empty:
            continue
        verified += 1
        subset = frame.loc[values.index, [column, split_column]].copy()
        grouped = subset.groupby(column)[split_column].nunique()
        leaked = grouped[grouped > 1]
        if not leaked.empty:
            raise ValueError(
                f"Leakage detected: {len(leaked)} {column} value(s) occur across splits"
            )
    if verified == 0:
        raise ValueError(
            "Cannot verify group leakage: no valid patient_id or episode_id values are present"
        )


def build_paired_manifest(
    image_dir: str | Path,
    mask_dir: str | Path,
    dataset: str,
    split: str,
    output_path: str | Path,
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff"),
    mask_extensions: tuple[str, ...] = (".png", ".tif", ".tiff", ".jpg", ".jpeg"),
) -> pd.DataFrame:
    """Pair images and masks by exact filename stem and write a CSV manifest."""
    image_root, mask_root = Path(image_dir), Path(mask_dir)
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError("Both image_dir and mask_dir must exist and be directories")

    def index_files(root: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
        indexed: dict[str, Path] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in extensions:
                if path.stem in indexed:
                    raise ValueError(f"Duplicate filename stem '{path.stem}' under {root}")
                indexed[path.stem] = path
        return indexed

    images = index_files(image_root, image_extensions)
    masks = index_files(mask_root, mask_extensions)
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(
            "Image/mask pairing mismatch: "
            f"{len(missing_masks)} image(s) without masks; "
            f"{len(missing_images)} mask(s) without images"
        )
    if not images:
        raise ValueError("No supported image files found")

    frame = pd.DataFrame(
        [
            {
                "image_path": str(images[stem]),
                "mask_path": str(masks[stem]),
                "dataset": dataset,
                "split": split,
                "patient_id": "",
                "episode_id": "",
            }
            for stem in sorted(images)
        ]
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
