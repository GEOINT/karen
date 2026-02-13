#!/usr/bin/env python
"""
Run Temporal Tracking — Multi-temporal building monitoring with persistence.

Demonstrates the full Stage A + Stage B pipeline:

1. Load a series of GeoTIFFs (chronological order)
2. Run the CV preprocessing workflow (normalize, shadow mask, morph cleanup)
3. Run the SN7 temporal tracker with step-function analysis
4. Ingest detections into the SQLite persistence layer
5. Report confirmed/decayed change events

Usage
-----
    python scripts/run_temporal_tracking.py images/*.tif
    python scripts/run_temporal_tracking.py t1.tif t2.tif t3.tif t4.tif t5.tif
    python scripts/run_temporal_tracking.py images/*.tif --db custom.db
    python scripts/run_temporal_tracking.py images/*.tif --dates 2025-01-01 2025-02-01 2025-03-01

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
from karen.detectors.sn7_temporal import SN7TemporalTracker
from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.ingest import DetectionSetIngestor
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.preprocessing import ImageNormalizer
from karen.processors.shadow_mask import ShadowProbabilityMask
from karen.utils.geojson_io import save_detection_set


def build_workflow() -> Workflow:
    """Build the preprocessing workflow matching temporal_tracking.yaml."""
    return (
        Workflow(
            "Temporal Building Tracking",
            version="1.0.0",
            modalities=["EO"],
        )
        .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
        .step(ShadowProbabilityMask, shadow_threshold=0.6)
        .step(MorphologicalCleanup, operation="closing", kernel_size=5)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-temporal building tracking with persistence.",
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Chronologically ordered GeoTIFF paths.",
    )
    parser.add_argument(
        "--dates",
        nargs="*",
        default=None,
        help="ISO-8601 dates corresponding to each image (e.g. 2025-01-15).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="unknown_sensor",
        help="Image source/sensor identifier (default: unknown_sensor).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite database path (default: C:/tmp/karen/karen.db).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for per-frame GeoJSON outputs.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Prefer GPU for inference.",
    )
    args = parser.parse_args()

    # Validate inputs
    for img_path in args.images:
        if not img_path.exists():
            print(f"[ERROR] Image not found: {img_path}", file=sys.stderr)
            sys.exit(1)

    if args.dates and len(args.dates) != len(args.images):
        print(
            f"[ERROR] Got {len(args.dates)} dates for {len(args.images)} images.",
            file=sys.stderr,
        )
        sys.exit(1)

    dates = args.dates or [f"frame:{i}" for i in range(len(args.images))]
    config = KarenConfig(
        database_path=args.db or KarenConfig.database_path,
    )

    n_images = len(args.images)
    print("=" * 60)
    print("Temporal Building Tracking")
    print("=" * 60)
    print(f"  Images:  {n_images}")
    print(f"  DB:      {config.database_path}")
    print(f"  Source:  {args.source}")
    print()

    # ---- Step 1: Load and preprocess all frames ----
    print("[1/4] Loading and preprocessing image stack...")
    wf = build_workflow()
    preprocessed_frames: list[np.ndarray] = []

    for i, img_path in enumerate(args.images):
        print(f"       [{i+1}/{n_images}] {img_path.name}...", end=" ")
        reader = GeoTIFFReader(str(img_path))
        image = reader.read()
        wf_result = wf.execute(image, prefer_gpu=args.gpu)
        preprocessed_frames.append(wf_result.result)
        print(f"shape={image.shape}")

    geolocation = None
    if hasattr(reader, "geolocation"):
        geolocation = reader.geolocation

    # ---- Step 2: Run SN7 temporal detector ----
    print("\n[2/4] Running SN7 temporal tracker...")
    detector = SN7TemporalTracker(
        config, confidence_threshold=args.confidence,
    )

    # Multi-frame mode: pass entire stack for step-function analysis
    detection_set = detector.detect(
        preprocessed_frames[-1],
        geolocation=geolocation,
        temporal_stack=preprocessed_frames,
        frame_dates=dates,
    )
    print(f"       Detected {len(detection_set)} buildings")

    # Optionally save per-frame detections
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "temporal_detections.geojson"
        save_detection_set(detection_set, out_path)
        print(f"       Saved to {out_path}")

    # ---- Step 3: Ingest into persistence layer ----
    print("\n[3/4] Ingesting detections into database...")
    with KarenDatabase(config) as db:
        cm = ConfidenceMatrix(config, db)
        ingestor = DetectionSetIngestor(config, db, cm)

        all_events = []
        for i, date in enumerate(dates):
            # For multi-frame tracking, ingest the final detection set
            # against each frame date to build temporal confidence.
            # In production, you would run detection per-frame and ingest
            # each result independently.
            events = ingestor.ingest(detection_set, date, args.source)
            all_events.extend(events)
            n_pending = sum(1 for e in events if e.status == "pending")
            n_confirmed = sum(1 for e in events if e.status == "confirmed")
            print(
                f"       [{i+1}/{n_images}] {date}: "
                f"{len(events)} events ({n_confirmed} confirmed, {n_pending} pending)"
            )

        # ---- Step 4: Report final state ----
        print("\n[4/4] Final database state:")
        buildings = db.get_all_buildings()
        print(f"       Buildings tracked: {len(buildings)}")

        for b in buildings:
            confidence_status = cm.get_status(b.building_id)
            pending = db.get_pending_events(b.building_id)
            observations = db.get_observations(b.building_id)

            print(f"\n       Building {b.building_id[:8]}...")
            print(f"         First seen:    {b.first_seen}")
            print(f"         Last seen:     {b.last_seen}")
            print(f"         Status:        {b.status}")
            print(f"         Observations:  {len(observations)}")
            print(f"         Pending events: {len(pending)}")
            for metric, rec in confidence_status.items():
                print(
                    f"         [{metric}] score={rec.score:.3f} "
                    f"hits={rec.consecutive_hits} misses={rec.consecutive_misses}"
                )

    print("\n" + "=" * 60)
    print("Temporal Tracking Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
