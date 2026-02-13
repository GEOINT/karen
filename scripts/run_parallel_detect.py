#!/usr/bin/env python
"""
Run Parallel Detection — SN2+SN4 building footprint extraction with OR merge.

Demonstrates the polymorphic dispatch architecture where detectors and
aggregators are first-class workflow steps, enabling a fully declarative
parallel detection DAG.

Usage
-----
    python scripts/run_parallel_detect.py path/to/image.tif
    python scripts/run_parallel_detect.py path/to/image.tif --confidence 0.4
    python scripts/run_parallel_detect.py path/to/image.tif --iou-threshold 0.25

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

from karen.aggregators.or_aggregator import DetectionORAggregator
from karen.config import KarenConfig
from karen.detectors.sn2_footprint import SN2FootprintDetector
from karen.detectors.sn4_offnadir import SN4OffNadirDetector
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.preprocessing import ImageNormalizer
from karen.utils.geojson_io import save_detection_set


def build_parallel_workflow(
    confidence: float = 0.5,
    iou_threshold: float = 0.3,
) -> Workflow:
    """Build the parallel SN2+SN4 detection workflow.

    Parameters
    ----------
    confidence : float
        Detection confidence threshold for both detectors.
    iou_threshold : float
        IoU threshold for the OR aggregator.

    Returns
    -------
    Workflow
    """
    config = KarenConfig()
    return (
        Workflow(
            "Parallel SN2+SN4 Detection",
            version="1.0.0",
            modalities=["EO"],
        )
        .step(
            ImageNormalizer,
            method="percentile", plow=2.0, phigh=98.0,
            id="normalize",
        )
        .step(
            MorphologicalCleanup,
            operation="opening", kernel_size=3,
            id="morph_clean",
        )
        # Parallel branches — both depend on morph_clean
        .step(
            SN4OffNadirDetector(config, confidence_threshold=confidence),
            id="sn4", depends_on=["morph_clean"],
        )
        .step(
            SN2FootprintDetector(config, confidence_threshold=confidence),
            id="sn2", depends_on=["morph_clean"],
        )
        # Fan-in aggregation
        .step(
            DetectionORAggregator(
                iou_threshold=iou_threshold,
                primary_key="sn4",
                secondary_key="sn2",
            ),
            id="aggregate", depends_on=["sn4", "sn2"],
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel SN2+SN4 building footprint detection with OR merge.",
    )
    parser.add_argument("image", type=Path, help="Path to input GeoTIFF.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold for OR aggregation (default: 0.3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GeoJSON path (default: <image>_parallel.geojson).",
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

    output_path = args.output or args.image.with_suffix(".parallel.geojson")

    # ---- Step 1: Load image ----
    print(f"[1/3] Loading image: {args.image}")
    reader = GeoTIFFReader(str(args.image))
    image_array = reader.read()
    print(f"       Shape: {image_array.shape}, dtype: {image_array.dtype}")

    # ---- Step 2: Execute parallel detection workflow ----
    print("[2/3] Running parallel SN2+SN4 detection workflow...")
    wf = build_parallel_workflow(
        confidence=args.confidence,
        iou_threshold=args.iou_threshold,
    )
    result = wf.execute(image_array, prefer_gpu=args.gpu)

    # The result from the aggregate step is a DetectionSet
    detection_set = result.result
    print(f"       Merged detections: {len(detection_set)}")

    # Count by source
    n_primary = sum(
        1 for d in detection_set
        if d.properties.get('source_detector', '').endswith('_primary')
    )
    n_secondary = len(detection_set) - n_primary
    print(f"       Primary (SN4): {n_primary}")
    print(f"       Secondary (SN2): {n_secondary}")

    # ---- Step 3: Export ----
    print(f"[3/3] Saving detections to: {output_path}")
    save_detection_set(detection_set, output_path)

    # Summary
    print("\n" + "=" * 60)
    print("Parallel Detection Complete")
    print("=" * 60)
    print(f"  Input:        {args.image}")
    print(f"  Confidence:   {args.confidence}")
    print(f"  IoU threshold: {args.iou_threshold}")
    print(f"  Total:        {len(detection_set)} detections")
    print(f"  Primary:      {n_primary} (SN4)")
    print(f"  Secondary:    {n_secondary} (SN2, non-overlapping)")
    print(f"  Output:       {output_path}")

    for i, det in enumerate(detection_set):
        conf = det.confidence or 0.0
        source = det.properties.get('source_detector', 'unknown')
        print(f"  [{i+1}] confidence={conf:.3f}  source={source}")


if __name__ == "__main__":
    main()
