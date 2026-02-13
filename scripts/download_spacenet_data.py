#!/usr/bin/env python
"""
Download SpaceNet Data — Fetch test imagery from public S3 buckets.

Downloads small subsets of SN2, SN4, and SN7 challenge data for local
development and testing.  All downloads use ``--no-sign-request``
(public S3 buckets, no AWS account needed).

Dependencies
------------
awscli

Author
------
Steven Siebert

License
-------
MIT License
Copyright (c) 2025
See LICENSE file for full text.

Created
-------
2026-02-12
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DATA_DIR = Path("C:/tmp/karen/data")

DATASETS: list[dict[str, object]] = [
    {
        "name": "SN2 AOI_5_Khartoum (test set)",
        "s3": (
            "s3://spacenet-dataset/spacenet/SN2_buildings/"
            "tarballs/SN2_buildings_test_AOI_5_Khartoum.tar.gz"
        ),
        "local": DATA_DIR / "sn2",
        "recursive": False,
    },
    {
        "name": "SN4 AOI_6_Atlanta summaryData",
        "s3": (
            "s3://spacenet-dataset/spacenet/SN4_buildings/"
            "AOI_6_Atlanta/summaryData/"
        ),
        "local": DATA_DIR / "sn4",
        "recursive": True,
    },
    {
        "name": "SN7 subset (L15-0331E-1257N)",
        "s3": (
            "s3://spacenet-dataset/spacenet/SN7_buildings/"
            "train/L15-0331E-1257N_1327_3160_13/"
        ),
        "local": DATA_DIR / "sn7",
        "recursive": True,
    },
]


def _is_populated(directory: Path) -> bool:
    """Return True if *directory* exists and contains at least one file."""
    if not directory.exists():
        return False
    return any(directory.iterdir())


def download_dataset(ds: dict[str, object]) -> None:
    """Download a single dataset entry from S3."""
    name: str = ds["name"]  # type: ignore[assignment]
    s3_path: str = ds["s3"]  # type: ignore[assignment]
    local_dir: Path = ds["local"]  # type: ignore[assignment]
    recursive: bool = ds["recursive"]  # type: ignore[assignment]

    if _is_populated(local_dir):
        print(f"[SKIP] {name} — already exists at {local_dir}")
        return

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {name}")
    print(f"  S3:    {s3_path}")
    print(f"  Local: {local_dir}")

    cmd = ["aws", "s3", "cp", "--no-sign-request"]
    if recursive:
        cmd.append("--recursive")
    cmd += [s3_path, str(local_dir) + ("/" if recursive else "")]

    subprocess.run(cmd, check=True)
    print(f"[DONE] {name}\n")


def main() -> None:
    """Download all SpaceNet datasets."""
    print("=" * 60)
    print("SpaceNet Data Downloader")
    print(f"Target directory: {DATA_DIR}")
    print("=" * 60 + "\n")

    for ds in DATASETS:
        try:
            download_dataset(ds)
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] Download failed: {exc}", file=sys.stderr)
            sys.exit(1)

    print("All downloads complete.")


if __name__ == "__main__":
    main()
