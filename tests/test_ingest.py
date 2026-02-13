# -*- coding: utf-8 -*-
"""
tests.test_ingest — Tests for DetectionSetIngestor.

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

import pytest
from grdl.image_processing.detection import Detection, DetectionSet, Fields
from shapely import wkt
from shapely.geometry import box

from karen.config import KarenConfig
from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.ingest import DetectionSetIngestor
from karen.persistence.models import Building


@pytest.fixture()
def setup(tmp_path):
    """Provide config, db, confidence matrix, and ingestor."""
    config = KarenConfig(database_path=tmp_path / "test.db")
    db = KarenDatabase(config)
    cm = ConfidenceMatrix(config, db)
    ingestor = DetectionSetIngestor(config, db, cm)
    yield config, db, cm, ingestor
    db.close()


def _make_detection_set(boxes, confidences=None):
    """Build a DetectionSet from a list of shapely box geometries."""
    if confidences is None:
        confidences = [0.9] * len(boxes)
    detections = []
    for geom, conf in zip(boxes, confidences, strict=True):
        det = Detection(
            pixel_geometry=geom,
            properties={
                Fields.identity.LABEL: "building",
                Fields.physical.AREA: geom.area,
            },
            confidence=conf,
        )
        detections.append(det)
    return DetectionSet(
        detections=detections,
        detector_name="test_detector",
        detector_version="1.0.0",
    )


def test_ingest_new_buildings(setup):
    """DetectionSet with no prior buildings creates new building records."""
    config, db, cm, ingestor = setup

    ds = _make_detection_set([
        box(0, 0, 50, 40),
        box(100, 100, 170, 160),
    ])

    ingestor.ingest(ds, "2025-01-01", "sentinel-2")

    buildings = db.get_all_buildings()
    assert len(buildings) == 2

    for b in buildings:
        obs = db.get_observations(b.building_id)
        assert len(obs) == 1
        assert obs[0].image_date == "2025-01-01"


def test_ingest_match_existing(setup):
    """Detection with high IoU matches an existing building."""
    config, db, cm, ingestor = setup

    original = box(0, 0, 50, 40)
    building = Building(
        building_id="b-exist",
        first_seen="2025-01-01",
        last_seen="2025-01-01",
        baseline_wkt=wkt.dumps(original),
        current_wkt=wkt.dumps(original),
        status="active",
        centroid_lon=original.centroid.x,
        centroid_lat=original.centroid.y,
    )
    db.insert_building(building)

    shifted = box(2, 2, 52, 42)
    ds = _make_detection_set([shifted])

    ingestor.ingest(ds, "2025-02-01", "sentinel-2")

    buildings = db.get_all_buildings()
    assert len(buildings) == 1

    obs = db.get_observations("b-exist")
    assert len(obs) == 1
    assert obs[0].image_date == "2025-02-01"

    updated = db.get_building("b-exist")
    assert updated is not None
    assert updated.last_seen == "2025-02-01"


def test_ingest_below_iou_threshold(setup):
    """Detection with low IoU creates a new building instead of matching."""
    config, db, cm, ingestor = setup

    original = box(0, 0, 50, 40)
    building = Building(
        building_id="b-exist",
        first_seen="2025-01-01",
        last_seen="2025-01-01",
        baseline_wkt=wkt.dumps(original),
        current_wkt=wkt.dumps(original),
        status="active",
        centroid_lon=original.centroid.x,
        centroid_lat=original.centroid.y,
    )
    db.insert_building(building)

    far_away = box(500, 500, 560, 550)
    ds = _make_detection_set([far_away])

    ingestor.ingest(ds, "2025-02-01", "sentinel-2")

    buildings = db.get_all_buildings()
    assert len(buildings) == 2


def test_ingest_confidence_update(setup):
    """Ingestion of a matching detection triggers a confidence hit."""
    config, db, cm, ingestor = setup

    original = box(0, 0, 50, 40)
    building = Building(
        building_id="b-conf",
        first_seen="2025-01-01",
        last_seen="2025-01-01",
        baseline_wkt=wkt.dumps(original),
        current_wkt=wkt.dumps(original),
        status="active",
        centroid_lon=original.centroid.x,
        centroid_lat=original.centroid.y,
    )
    db.insert_building(building)

    expanded = box(0, 0, 60, 40)
    ds = _make_detection_set([expanded])

    ingestor.ingest(ds, "2025-02-01", "sentinel-2")

    records = db.get_all_confidence("b-conf")
    assert len(records) >= 1
    rec = records[0]
    assert rec.consecutive_hits == 1
    assert rec.score > 0.0
