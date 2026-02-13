#!/usr/bin/env python
"""
Run Full Pipeline — End-to-end building change detection with reporting.

Demonstrates the complete karen pipeline:

1. Stage A: Footprint extraction on baseline image
2. Ingest baseline detections to seed the database
3. Stage A: Change detection between baseline and each subsequent image
4. Stage A: Detector re-run on each subsequent image
5. Stage B: Ingest each detection set for temporal confidence tracking
6. Report: Query the database for confirmed changes and generate a summary

This is the recommended script for production-style batch processing.

Usage
-----
    python scripts/run_full_pipeline.py --baseline base.tif --targets t1.tif t2.tif t3.tif
    python scripts/run_full_pipeline.py --baseline base.tif --targets images/*.tif --dates 2025-01-15 2025-02-15 2025-03-15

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
import json
import sys
from pathlib import Path

import numpy as np
from grdl.IO import GeoTIFFReader
from grdl_rt import Workflow

from karen.config import KarenConfig
from karen.detectors.sn4_offnadir import SN4OffNadirDetector
from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.ingest import DetectionSetIngestor
from karen.processors.change_diff import PixelChangeDiff
from karen.processors.edge_alignment import EdgeAlignmentFilter
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.preprocessing import ImageNormalizer
from karen.processors.shadow_mask import ShadowProbabilityMask
from karen.utils.geojson_io import save_detection_set


def build_extraction_workflow() -> Workflow:
    """CV refinement for single-image footprint extraction."""
    return (
        Workflow("Footprint Extraction", version="1.0.0", modalities=["EO"])
        .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
        .step(MorphologicalCleanup, operation="opening", kernel_size=3)
    )


def build_change_workflow(diff_threshold: float = 15.0) -> Workflow:
    """CV pipeline for two-image change detection."""
    return (
        Workflow("Change Detection", version="1.0.0", modalities=["EO"])
        .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
        .step(PixelChangeDiff, method="absolute", threshold=diff_threshold)
        .step(ShadowProbabilityMask, shadow_threshold=0.6)
        .step(EdgeAlignmentFilter, method="sobel", alignment_threshold=0.3)
        .step(MorphologicalCleanup, operation="opening", kernel_size=3)
    )


def load_image(path: Path) -> tuple[np.ndarray, object | None]:
    """Load a GeoTIFF, returning (array, geolocation)."""
    reader = GeoTIFFReader(str(path))
    image = reader.read()
    geolocation = getattr(reader, "geolocation", None)
    return image, geolocation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end building change detection with persistence.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to the baseline GeoTIFF.",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        nargs="+",
        required=True,
        help="Chronologically ordered target GeoTIFFs.",
    )
    parser.add_argument(
        "--dates",
        nargs="*",
        default=None,
        help=(
            "ISO-8601 dates for each image (baseline + targets). "
            "If omitted, sequential labels are used."
        ),
    )
    parser.add_argument(
        "--source",
        type=str,
        default="unknown_sensor",
        help="Sensor/source identifier (default: unknown_sensor).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=15.0,
        help="Pixel change difference threshold (default: 15.0).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite database path (default: C:/tmp/karen/karen.db).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("C:/tmp/karen/output"),
        help="Directory for output artifacts (default: C:/tmp/karen/output).",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Prefer GPU for inference.",
    )
    args = parser.parse_args()

    # Validate
    all_images = [args.baseline, *args.targets]
    for p in all_images:
        if not p.exists():
            print(f"[ERROR] Image not found: {p}", file=sys.stderr)
            sys.exit(1)

    n_total = len(all_images)
    dates = args.dates or [f"pass:{i}" for i in range(n_total)]
    if len(dates) != n_total:
        print(
            f"[ERROR] Expected {n_total} dates (1 baseline + {len(args.targets)} targets), "
            f"got {len(dates)}.",
            file=sys.stderr,
        )
        sys.exit(1)

    config = KarenConfig(
        database_path=args.db or KarenConfig.database_path,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Karen Full Pipeline")
    print("=" * 60)
    print(f"  Baseline:  {args.baseline.name}")
    print(f"  Targets:   {len(args.targets)} images")
    print(f"  DB:        {config.database_path}")
    print(f"  Output:    {args.output_dir}")
    print()

    # ==================================================================
    # Stage A.1: Baseline footprint extraction
    # ==================================================================
    print("[Stage A.1] Baseline footprint extraction")
    baseline_img, geolocation = load_image(args.baseline)
    print(f"  Loaded baseline: {baseline_img.shape}")

    extract_wf = build_extraction_workflow()
    preprocessed_baseline = extract_wf.execute(
        baseline_img, prefer_gpu=args.gpu,
    ).result

    detector = SN4OffNadirDetector(
        config, confidence_threshold=args.confidence,
    )
    baseline_detections = detector.detect(
        preprocessed_baseline, geolocation=geolocation,
    )
    print(f"  Baseline detections: {len(baseline_detections)}")

    save_detection_set(
        baseline_detections,
        args.output_dir / "baseline_detections.geojson",
    )

    # ==================================================================
    # Stage B.1: Seed database with baseline
    # ==================================================================
    print("\n[Stage B.1] Seeding database with baseline detections")
    with KarenDatabase(config) as db:
        cm = ConfidenceMatrix(config, db)
        ingestor = DetectionSetIngestor(config, db, cm)

        events = ingestor.ingest(baseline_detections, dates[0], args.source)
        buildings = db.get_all_buildings()
        print(f"  Seeded {len(buildings)} buildings from baseline")

        # ==============================================================
        # Stage A.2 + B.2: Process each target image
        # ==============================================================
        change_wf = build_change_workflow(diff_threshold=args.diff_threshold)

        for i, target_path in enumerate(args.targets):
            target_idx = i + 1
            target_date = dates[target_idx]
            print(f"\n[Pass {target_idx}/{len(args.targets)}] {target_path.name} ({target_date})")

            # Load target
            target_img, tgt_geo = load_image(target_path)
            print(f"  Loaded: {target_img.shape}")

            # Stage A: Change detection
            print("  Running change detection...")
            change_result = change_wf.execute(
                target_img,
                reference=baseline_img,
                prefer_gpu=args.gpu,
            )
            change_mask = change_result.result
            changed_pixels = (change_mask > 0).sum()
            total_pixels = change_mask.size
            print(
                f"  Change mask: {changed_pixels}/{total_pixels} pixels "
                f"({changed_pixels / total_pixels * 100:.2f}%)"
            )

            # Stage A: Re-detect footprints on target
            print("  Running footprint extraction...")
            preprocessed_target = extract_wf.execute(
                target_img, prefer_gpu=args.gpu,
            ).result
            target_detections = detector.detect(
                preprocessed_target, geolocation=tgt_geo or geolocation,
            )
            print(f"  Detected {len(target_detections)} footprints")

            # Save per-pass detections
            save_detection_set(
                target_detections,
                args.output_dir / f"pass_{target_idx:03d}_detections.geojson",
            )

            # Stage B: Ingest into persistence
            print("  Ingesting into persistence layer...")
            events = ingestor.ingest(
                target_detections, target_date, args.source,
            )
            n_pending = sum(1 for e in events if e.status == "pending")
            n_confirmed = sum(1 for e in events if e.status == "confirmed")
            print(
                f"  Events: {len(events)} total "
                f"({n_confirmed} confirmed, {n_pending} pending)"
            )

        # ==============================================================
        # Report: Final summary
        # ==============================================================
        print("\n" + "=" * 60)
        print("Pipeline Results")
        print("=" * 60)

        buildings = db.get_all_buildings()
        print(f"\nBuildings tracked: {len(buildings)}")

        confirmed_changes = []
        for b in buildings:
            observations = db.get_observations(b.building_id)
            status = cm.get_status(b.building_id)
            pending = db.get_pending_events(b.building_id)

            print(f"\n  Building {b.building_id[:8]}...")
            print(f"    Location:     ({b.centroid_lon:.6f}, {b.centroid_lat:.6f})")
            print(f"    First seen:   {b.first_seen}")
            print(f"    Last seen:    {b.last_seen}")
            print(f"    Observations: {len(observations)}")

            for metric, rec in status.items():
                state = "CONFIRMED" if rec.consecutive_hits >= config.confirmation_threshold else "tracking"
                print(
                    f"    [{metric}] score={rec.score:.3f} "
                    f"hits={rec.consecutive_hits} ({state})"
                )
                if state == "CONFIRMED":
                    confirmed_changes.append({
                        "building_id": b.building_id,
                        "metric": metric,
                        "score": rec.score,
                        "centroid": [b.centroid_lon, b.centroid_lat],
                    })

        # Write summary report
        report = {
            "pipeline": "karen_full",
            "baseline": str(args.baseline),
            "n_targets": len(args.targets),
            "n_buildings": len(buildings),
            "n_confirmed_changes": len(confirmed_changes),
            "confirmed_changes": confirmed_changes,
        }
        report_path = args.output_dir / "pipeline_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(f"\nConfirmed changes: {len(confirmed_changes)}")
        print(f"Report saved to:   {report_path}")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
