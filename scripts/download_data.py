"""Download MedMNIST subsets into the local data directory.

A provenance record (download date, source URL, archive size, MD5/SHA256,
medmnist package version) is written to ``<data-dir>/download_provenance.json``
so every experiment can trace its data version.

Note on resolution: the medmnist package downloads the default 28x28 npz
archives; training upsamples them to the configured ``image_size`` (64) with
bilinear interpolation (see ``medcalib.data``). This deviation from the
official 64x64 variants is disclosed in the README.

Usage:
    python scripts/download_data.py --dataset pneumoniamnist --data-dir data
    python scripts/download_data.py --all --data-dir data
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
from pathlib import Path

from medcalib.data import DATASETS, npz_path

LOGGER = logging.getLogger(__name__)

ZENODO_RECORD = "https://zenodo.org/records/10519652"


def _hash_file(path: Path, algorithm: str) -> str:
    """Return the hex digest of a file (streamed)."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(dataset: str, data_dir: str | Path) -> Path:
    """Download one MedMNIST subset and verify the archive exists.

    Args:
        dataset: Key of :data:`medcalib.data.DATASETS`.
        data_dir: Target directory for the ``.npz`` archive.

    Returns:
        Path to the downloaded archive.

    Raises:
        FileNotFoundError: If the download did not produce the archive.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    if dataset == "pneumoniamnist":
        from medmnist import PneumoniaMNIST as data_class
    elif dataset == "dermamnist":
        from medmnist import DermaMNIST as data_class
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    for split in ("train", "val", "test"):
        LOGGER.info("Downloading %s split=%s (skipped if cached)", dataset, split)
        data_class(split=split, download=True, root=str(data_path))
    archive = npz_path(data_path, dataset)
    if not archive.exists():
        raise FileNotFoundError(
            f"Expected archive {archive} was not created by medmnist"
        )
    LOGGER.info("Archive ready: %s", archive)
    _record_provenance(dataset, archive, data_path)
    return archive


def _record_provenance(dataset: str, archive: Path, data_path: Path) -> None:
    """Append a provenance entry (date, URL, size, hashes) to a JSON record."""
    from importlib import metadata

    try:
        medmnist_version = metadata.version("medmnist")
    except metadata.PackageNotFoundError:
        medmnist_version = "unknown"
    provenance_path = data_path / "download_provenance.json"
    try:
        record = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        record = {}
    entry = {
        "downloaded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_url": f"{ZENODO_RECORD}/files/{dataset}.npz",
        "file": archive.name,
        "bytes": archive.stat().st_size,
        "md5": _hash_file(archive, "md5"),
        "sha256": _hash_file(archive, "sha256"),
        "medmnist_version": medmnist_version,
        "native_resolution": "28x28 (upsampled to image_size at load time)",
    }
    record[dataset] = entry
    provenance_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    LOGGER.info("Provenance recorded in %s", provenance_path)


def main() -> None:
    """Parse CLI arguments and download the requested subsets."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Download MedMNIST data")
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), help="Subset to download"
    )
    parser.add_argument(
        "--all", action="store_true", help="Download every supported subset"
    )
    parser.add_argument(
        "--data-dir", default="data", help="Target directory (default: data)"
    )
    args = parser.parse_args()
    if args.all:
        for dataset in sorted(DATASETS):
            download_dataset(dataset, args.data_dir)
    elif args.dataset:
        download_dataset(args.dataset, args.data_dir)
    else:
        parser.error("Provide --dataset <name> or --all")


if __name__ == "__main__":
    main()
