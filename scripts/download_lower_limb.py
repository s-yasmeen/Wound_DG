"""Download and audit the public Lower Limb and Feet v3 dataset from Mendeley Data.

The script downloads the dataset ZIP through Mendeley's documented public dataset API,
verifies its SHA-256 when supplied by the API, extracts safely, inventories the wound
image/mask folders, and writes a local manifest plus acquisition log.

Raw clinical images and manifests must remain local and must never be committed to Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests

DATASET_ID = "hsj38fwnvr"
VERSION = 3
API_ROOT = "https://api.data.mendeley.com"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            target = (destination / Path(*name.parts)).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"Archive member escapes extraction directory: {member.filename}")
        zf.extractall(destination)


def find_dataset_root(extraction_dir: Path) -> Path:
    candidates = []
    for image_dir in extraction_dir.rglob("Wound_Main"):
        parent = image_dir.parent
        if (parent / "Wound_Masked").is_dir():
            candidates.append(parent)
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Could not identify exactly one folder containing both Wound_Main/ and "
            f"Wound_Masked/. Found {len(candidates)} candidate(s). Inspect {extraction_dir}."
        )
    return candidates[0]


def get_zip_metadata(session: requests.Session, token: str | None) -> dict:
    url = f"{API_ROOT}/datasets/{DATASET_ID}/zip"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = session.get(url, params={"version": VERSION}, headers=headers, timeout=60)
    if response.status_code in (401, 403):
        raise RuntimeError(
            "Mendeley API requires an access token in this environment. Set "
            "MENDELEY_ACCESS_TOKEN and rerun, or download the ZIP manually from the "
            "official dataset page and use --archive."
        )
    response.raise_for_status()
    metadata = response.json()
    if not isinstance(metadata, dict):
        raise RuntimeError(f"Unexpected Mendeley ZIP metadata response: {metadata!r}")
    return metadata


def download_archive(session: requests.Session, metadata: dict, archive: Path) -> dict:
    status = str(metadata.get("status", "")).upper()
    for _ in range(12):
        url = metadata.get("url") or metadata.get("download_url")
        if url:
            break
        if status not in ("IN_PROGRESS", "PENDING", "PROCESSING"):
            raise RuntimeError(
                "Mendeley did not provide a ZIP download URL. "
                f"API status={status or 'unknown'}; response keys={sorted(metadata)}"
            )
        time.sleep(5)
        raise RuntimeError(
            "Mendeley ZIP archive is still being prepared. Rerun this command shortly."
        )
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise RuntimeError("Refusing non-HTTPS dataset download URL.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with archive.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    expected = metadata.get("sha256_hash")
    actual = sha256_file(archive)
    if expected and actual.lower() != str(expected).lower():
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch: API={expected}, downloaded={actual}. Archive removed."
        )
    return {"sha256": actual, "expected_sha256": expected, "size_bytes": archive.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a ZIP already downloaded from Mendeley")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/lower_limb_feet_v3"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/lower_limb_all.csv"))
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = args.archive or (args.data_dir / f"{DATASET_ID}_v{VERSION}.zip")
    download_info = {"source": "manual_download", "sha256": None, "size_bytes": None}

    if args.archive is None:
        token = os.environ.get("MENDELEY_ACCESS_TOKEN")
        with requests.Session() as session:
            metadata = get_zip_metadata(session, token)
            download_info = download_archive(session, metadata, archive)
            download_info["source"] = "Mendeley Data public ZIP API"
    else:
        if not archive.is_file():
            parser.error(f"Archive does not exist: {archive}")
        download_info.update(
            {"sha256": sha256_file(archive), "size_bytes": archive.stat().st_size}
        )

    extraction_dir = args.data_dir / "extracted"
    safe_extract(archive, extraction_dir)
    dataset_root = find_dataset_root(extraction_dir)

    # Import after extraction so the script can be run from an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from wounddg.adapters import build_lower_limb_manifest

    manifest = build_lower_limb_manifest(
        dataset_root, args.manifest, split="unspecified"
    )
    log = {
        "dataset": "Lower Limb and Feet Wound Image Dataset for Medical Analysis",
        "dataset_id": DATASET_ID,
        "version": VERSION,
        "doi": "10.17632/hsj38fwnvr.3",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive),
        "archive_integrity": download_info,
        "dataset_root": str(dataset_root),
        "wound_image_mask_pairs": int(len(manifest)),
        "patient_identifiers": "not supplied/verified by this script",
        "split_status": "unspecified; do not train until split strategy is reviewed",
        "licence": "CC BY 4.0; cite the dataset and review the record's current terms",
    }
    log_path = args.data_dir / "acquisition_log.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    print(
        "\nNEXT: visually inspect a sample of image-mask pairs, audit duplicates, "
        "and establish a defensible validation split. Patient-independent "
        "generalization cannot be claimed without verified subject identifiers."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
