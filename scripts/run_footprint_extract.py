#!/usr/bin/env python
"""
Run Footprint Extraction — Single-image building footprint extraction.

Demonstrates the full Stage A footprint extraction pipeline:

1. Load a GeoTIFF via grdl-runtime
2. Run the CV refinement workflow (normalization + morphological cleanup)
3. Run the SpaceNet detector (SN2 or SN4)
4. Polygonize detections and export to GeoJSON

Usage
-----
    python scripts/run_footprint_extract.py path/to/image.tif
    python scripts/run_footprint_extract.py path/to/image.tif --detector sn4
    python scripts/run_footprint_extract.py path/to/image.tif --output results.geojson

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

import argparse
import sys
from pathlib import Path

import numpy as np
from grdl.IO import GeoTIFFReader
from grdl_rt import Workflow

from karen.config import KarenConfig
from karen.detectors.sn2_footprint import SN2FootprintDetector
from karen.detectors.sn4_offnadir import SN4OffNadirDetector
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.polygonizer import MaskPolygonizer, extract_polygons
from karen.processors.preprocessing import ImageNormalizer
from karen.utils.geojson_io import save_detection_set


def build_workflow() -> Workflow:
    """Build the CV refinement workflow matching footprint_extract.yaml."""
    return (
        Workflow("Building Footprint Extraction", version="1.0.0", modalities=["EO"])
        .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
        .step(MorphologicalCleanup, operation="opening", kernel_size=3)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run building footprint extraction on a single GeoTIFF.",
    )
    parser.add_argument("image", type=Path, help="Path to input GeoTIFF.")
    parser.add_argument(
        "--detector",
        choices=["sn2", "sn4"],
        default="sn4",
        help="SpaceNet detector to use (default: sn4).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GeoJSON path (default: <image>_detections.geojson).",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Prefer GPU for inference.",
    )
    args = parser.parse_args()

    if not args.image.exists():
        print(f"[ERROR] Image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or args.image.with_suffix(".detections.geojson")
    config = KarenConfig()

    # ---- Step 1: Load image via GeoTIFFReader ----
    print(f"[1/4] Loading image: {args.image}")
    reader = GeoTIFFReader(str(args.image))
    image_array = reader.read_full()  # (H, W, C) numpy array
    geolocation = reader.geolocation if hasattr(reader, "geolocation") else None
    print(f"       Shape: {image_array.shape}, dtype: {image_array.dtype}")

    # ---- Step 2: Run CV refinement workflow ----
    print("[2/4] Running CV refinement (normalize + morphological cleanup)...")
    wf = build_workflow()
    wf_result = wf.execute(image_array, prefer_gpu=args.gpu)
    preprocessed = wf_result.result
    print(f"       Preprocessed shape: {preprocessed.shape}")

    # ---- Step 3: Run SpaceNet detector ----
    print(f"[3/4] Running {args.detector.upper()} detector...")
    if args.detector == "sn2":
        detector = SN2FootprintDetector(
            config, confidence_threshold=args.confidence,
        )
    else:
        detector = SN4OffNadirDetector(
            config, confidence_threshold=args.confidence,
        )

    detection_set = detector.detect(preprocessed, geolocation=geolocation)
    print(f"       Detected {len(detection_set)} building footprints")

    # ---- Step 4: Export to GeoJSON ----
    print(f"[4/4] Saving detections to: {output_path}")
    save_detection_set(detection_set, output_path)

    # Print summary
    print("\n" + "=" * 60)
    print("Footprint Extraction Complete")
    print("=" * 60)
    print(f"  Input:       {args.image}")
    print(f"  Detector:    {args.detector.upper()}")
    print(f"  Detections:  {len(detection_set)}")
    print(f"  Output:      {output_path}")

    for i, det in enumerate(detection_set):
        conf = det.confidence or 0.0
        area = det.properties.get("physical.area", 0.0)
        print(f"  [{i+1}] confidence={conf:.3f}  area={area:.1f} px")


if __name__ == "__main__":
    main()
