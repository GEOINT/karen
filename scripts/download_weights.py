#!/usr/bin/env python
"""
Download Weights — Fetch SpaceNet pretrained model weights from S3.

Downloads SN4 and SN7 competition-winning model weights from the public
SpaceNet S3 bucket.  SN2 has no pretrained weights (requires training
from scratch).  All downloads use ``--no-sign-request``.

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

WEIGHTS_DIR = Path("C:/tmp/karen/weights")

WEIGHT_SETS: list[dict[str, object]] = [
    {
        "name": "SN2 (ResNet34)",
        "s3": None,
        "local": WEIGHTS_DIR / "sn2",
        "note": "No pretrained weights available — train from scratch.",
    },
    {
        "name": "SN4 (DenseNet161 — selim_sef)",
        "s3": (
            "s3://spacenet-dataset/spacenet-model-weights/spacenet-4/"
        ),
        "local": WEIGHTS_DIR / "sn4",
        "note": None,
    },
    {
        "name": "SN7 (HRNet — lxastro0)",
        "s3": (
            "s3://spacenet-dataset/spacenet-model-weights/spacenet-7/"
        ),
        "local": WEIGHTS_DIR / "sn7",
        "note": None,
    },
]


def _is_populated(directory: Path) -> bool:
    """Return True if *directory* exists and contains at least one file."""
    if not directory.exists():
        return False
    return any(directory.iterdir())


def download_weights(ws: dict[str, object]) -> None:
    """Download a single weight set from S3."""
    name: str = ws["name"]  # type: ignore[assignment]
    s3_path: str | None = ws["s3"]  # type: ignore[assignment]
    local_dir: Path = ws["local"]  # type: ignore[assignment]
    note: str | None = ws["note"]  # type: ignore[assignment]

    if s3_path is None:
        print(f"[INFO] {name} — {note}")
        return

    if _is_populated(local_dir):
        print(f"[SKIP] {name} — already exists at {local_dir}")
        return

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {name}")
    print(f"  S3:    {s3_path}")
    print(f"  Local: {local_dir}")

    cmd = [
        "aws", "s3", "cp",
        "--no-sign-request",
        "--recursive",
        s3_path,
        str(local_dir) + "/",
    ]
    subprocess.run(cmd, check=True)
    print(f"[DONE] {name}\n")


def main() -> None:
    """Download all SpaceNet model weights."""
    print("=" * 60)
    print("SpaceNet Weight Downloader")
    print(f"Target directory: {WEIGHTS_DIR}")
    print("=" * 60 + "\n")

    for ws in WEIGHT_SETS:
        try:
            download_weights(ws)
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] Download failed: {exc}", file=sys.stderr)
            sys.exit(1)

    print("All weight downloads complete.")


if __name__ == "__main__":
    main()
