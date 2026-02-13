#!/usr/bin/env python
"""
Run Change Detection — Two-image temporal building change detection.

Demonstrates the Stage A change detection pipeline:

1. Load a reference (baseline) and target GeoTIFF
2. Run the CV change detection workflow (normalize, diff, shadow mask,
   edge alignment, morphological cleanup)
3. Polygonize the change mask into detection regions
4. Export change detections to GeoJSON

Usage
-----
    python scripts/run_change_detection.py ref.tif target.tif
    python scripts/run_change_detection.py ref.tif target.tif --threshold 20.0
    python scripts/run_change_detection.py ref.tif target.tif --output changes.geojson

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

from karen.processors.change_diff import PixelChangeDiff
from karen.processors.edge_alignment import EdgeAlignmentFilter
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.polygonizer import MaskPolygonizer, extract_polygons
from karen.processors.preprocessing import ImageNormalizer
from karen.processors.shadow_mask import ShadowProbabilityMask


def build_workflow(
    diff_threshold: float = 15.0,
    shadow_threshold: float = 0.6,
) -> Workflow:
    """Build the change detection workflow matching change_detection.yaml."""
    return (
        Workflow("Building Change Detection", version="1.0.0", modalities=["EO"])
        .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
        .step(PixelChangeDiff, method="absolute", threshold=diff_threshold)
        .step(ShadowProbabilityMask, shadow_threshold=shadow_threshold)
        .step(EdgeAlignmentFilter, method="sobel", alignment_threshold=0.3)
        .step(MorphologicalCleanup, operation="opening", kernel_size=3)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run two-image building change detection.",
    )
    parser.add_argument(
        "reference", type=Path,
        help="Path to the reference (baseline) GeoTIFF.",
    )
    parser.add_argument(
        "target", type=Path,
        help="Path to the target (newer) GeoTIFF.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=15.0,
        help="Pixel change difference threshold (default: 15.0).",
    )
    parser.add_argument(
        "--shadow-threshold",
        type=float,
        default=0.6,
        help="Shadow probability suppression threshold (default: 0.6).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=25,
        help="Minimum change region area in pixels (default: 25).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GeoJSON path (default: <target>_changes.geojson).",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Prefer GPU for processing.",
    )
    args = parser.parse_args()

    for path, label in [(args.reference, "Reference"), (args.target, "Target")]:
        if not path.exists():
            print(f"[ERROR] {label} image not found: {path}", file=sys.stderr)
            sys.exit(1)

    output_path = args.output or args.target.with_suffix(".changes.geojson")

    # ---- Step 1: Load images ----
    print(f"[1/4] Loading reference image: {args.reference}")
    ref_reader = GeoTIFFReader(str(args.reference))
    ref_image = ref_reader.read()
    print(f"       Shape: {ref_image.shape}")

    print(f"       Loading target image: {args.target}")
    tgt_reader = GeoTIFFReader(str(args.target))
    tgt_image = tgt_reader.read()
    print(f"       Shape: {tgt_image.shape}")

    # ---- Step 2: Run change detection workflow ----
    # The PixelChangeDiff step expects the reference image in kwargs.
    print(f"[2/4] Running change detection (threshold={args.threshold})...")
    wf = build_workflow(
        diff_threshold=args.threshold,
        shadow_threshold=args.shadow_threshold,
    )
    wf_result = wf.execute(
        tgt_image,
        reference=ref_image,
        prefer_gpu=args.gpu,
    )
    change_mask = wf_result.result
    print(f"       Change mask shape: {change_mask.shape}")

    # ---- Step 3: Polygonize change regions ----
    print("[3/4] Polygonizing change regions...")
    polygonizer = MaskPolygonizer(min_area_px=args.min_area)
    labeled = polygonizer.apply(change_mask)
    polygons = extract_polygons(labeled)
    print(f"       Found {len(polygons)} change regions")

    # ---- Step 4: Export results ----
    print(f"[4/4] Saving results to: {output_path}")
    import json
    from shapely.geometry import mapping as geom_mapping

    features = []
    for i, poly in enumerate(polygons):
        features.append({
            "type": "Feature",
            "geometry": geom_mapping(poly),
            "properties": {
                "region_id": i + 1,
                "area_px": poly.area,
                "perimeter_px": poly.length,
            },
        })

    fc = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "reference": str(args.reference),
            "target": str(args.target),
            "diff_threshold": args.threshold,
            "shadow_threshold": args.shadow_threshold,
            "min_area_px": args.min_area,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")

    # Print summary
    print("\n" + "=" * 60)
    print("Change Detection Complete")
    print("=" * 60)
    print(f"  Reference:      {args.reference}")
    print(f"  Target:         {args.target}")
    print(f"  Diff threshold: {args.threshold}")
    print(f"  Change regions: {len(polygons)}")
    print(f"  Output:         {output_path}")

    total_change_area = sum(p.area for p in polygons)
    print(f"  Total changed:  {total_change_area:.0f} px")

    for i, poly in enumerate(polygons):
        cx, cy = poly.centroid.x, poly.centroid.y
        print(f"  [{i+1}] area={poly.area:.0f} px  centroid=({cx:.1f}, {cy:.1f})")


if __name__ == "__main__":
    main()
