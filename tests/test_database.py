# -*- coding: utf-8 -*-
"""
tests.test_database — Tests for KarenDatabase CRUD operations.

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
from shapely import wkt
from shapely.geometry import box

from karen.config import KarenConfig
from karen.persistence.database import KarenDatabase
from karen.persistence.models import (
    Building,
    ChangeEvent,
    ConfidenceRecord,
    Observation,
)


@pytest.fixture()
def db(tmp_path):
    """Provide a KarenDatabase backed by a temporary SQLite file."""
    config = KarenConfig(database_path=tmp_path / "test.db")
    database = KarenDatabase(config)
    yield database
    database.close()


def _make_building(
    building_id: str = "b-001",
    lon: float = -77.0,
    lat: float = 38.9,
) -> Building:
    poly = box(0, 0, 50, 40)
    return Building(
        building_id=building_id,
        first_seen="2025-01-01",
        last_seen="2025-01-01",
        baseline_wkt=wkt.dumps(poly),
        current_wkt=wkt.dumps(poly),
        status="active",
        centroid_lon=lon,
        centroid_lat=lat,
    )


def test_insert_get_building(db):
    """Round-trip insert and get for a Building."""
    b = _make_building()
    db.insert_building(b)

    result = db.get_building("b-001")
    assert result is not None
    assert result.building_id == "b-001"
    assert result.status == "active"
    assert result.centroid_lon == -77.0
    assert result.centroid_lat == 38.9


def test_find_buildings_near(db):
    """Spatial bounding-box query finds a nearby building."""
    b = _make_building(lon=-77.0, lat=38.9)
    db.insert_building(b)

    near = db.find_buildings_near(lon=-77.0, lat=38.9, radius_deg=0.1)
    assert len(near) == 1
    assert near[0].building_id == "b-001"

    far = db.find_buildings_near(lon=0.0, lat=0.0, radius_deg=0.1)
    assert len(far) == 0


def test_insert_observation(db):
    """Insert and retrieve observations linked to a building."""
    b = _make_building()
    db.insert_building(b)

    obs = Observation(
        observation_id="obs-001",
        building_id="b-001",
        image_date="2025-01-15",
        image_source="sentinel-2",
        footprint_wkt=b.current_wkt,
        confidence=0.9,
        delta_area_m2=5.0,
        delta_type="perimeter_addition",
        raw_geojson=None,
    )
    db.insert_observation(obs)

    results = db.get_observations("b-001")
    assert len(results) == 1
    assert results[0].observation_id == "obs-001"
    assert results[0].confidence == 0.9
    assert results[0].delta_type == "perimeter_addition"


def test_confidence_upsert(db):
    """INSERT then UPDATE a confidence record via upsert."""
    b = _make_building()
    db.insert_building(b)

    rec1 = ConfidenceRecord(
        building_id="b-001",
        metric_name="perimeter_addition",
        score=0.2,
        consecutive_hits=1,
        consecutive_misses=0,
        last_updated="2025-01-01T00:00:00Z",
    )
    db.upsert_confidence(rec1)

    result = db.get_confidence("b-001", "perimeter_addition")
    assert result is not None
    assert result.score == 0.2
    assert result.consecutive_hits == 1

    rec2 = ConfidenceRecord(
        building_id="b-001",
        metric_name="perimeter_addition",
        score=0.4,
        consecutive_hits=2,
        consecutive_misses=0,
        last_updated="2025-01-02T00:00:00Z",
    )
    db.upsert_confidence(rec2)

    result = db.get_confidence("b-001", "perimeter_addition")
    assert result is not None
    assert result.score == 0.4
    assert result.consecutive_hits == 2


def test_change_event_lifecycle(db):
    """Insert a pending event, then update it to confirmed."""
    b = _make_building()
    db.insert_building(b)

    evt = ChangeEvent(
        event_id="evt-001",
        building_id="b-001",
        event_type="perimeter_addition",
        detected_date="2025-01-01",
        confirmed_date=None,
        confidence=0.6,
        status="pending",
        delta_wkt=None,
        description="expansion detected",
    )
    db.insert_change_event(evt)

    pending = db.get_pending_events("b-001")
    assert len(pending) == 1
    assert pending[0].status == "pending"

    db.update_event_status(
        "evt-001", "confirmed", confirmed_date="2025-01-15"
    )

    pending_after = db.get_pending_events("b-001")
    assert len(pending_after) == 0
