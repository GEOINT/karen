# -*- coding: utf-8 -*-
"""
tests.test_confidence — Tests for ConfidenceMatrix scoring logic.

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
from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.models import Building, ChangeEvent


@pytest.fixture()
def setup(tmp_path):
    """Provide a KarenDatabase, ConfidenceMatrix, and a test building."""
    config = KarenConfig(database_path=tmp_path / "test.db")
    db = KarenDatabase(config)
    cm = ConfidenceMatrix(config, db)

    poly = box(0, 0, 50, 40)
    building = Building(
        building_id="b-001",
        first_seen="2025-01-01",
        last_seen="2025-01-01",
        baseline_wkt=wkt.dumps(poly),
        current_wkt=wkt.dumps(poly),
        status="active",
        centroid_lon=-77.0,
        centroid_lat=38.9,
    )
    db.insert_building(building)

    yield config, db, cm, building
    db.close()


def test_record_hit_increments(setup):
    """Score increases and hits increment on each hit."""
    config, db, cm, building = setup

    rec = cm.record_hit("b-001", "perimeter_addition", 10.0)
    assert rec.consecutive_hits == 1
    assert rec.consecutive_misses == 0
    assert rec.score == pytest.approx(config.hit_increment)

    rec2 = cm.record_hit("b-001", "perimeter_addition", 10.0)
    assert rec2.consecutive_hits == 2
    assert rec2.score == pytest.approx(config.hit_increment * 2)


def test_record_miss_decays(setup):
    """Score decreases with multiplicative decay on each miss."""
    config, db, cm, building = setup

    cm.record_hit("b-001", "perimeter_addition", 10.0)
    cm.record_hit("b-001", "perimeter_addition", 10.0)

    rec = cm.record_miss("b-001", "perimeter_addition")
    expected_score = (config.hit_increment * 2) * config.decay_factor
    assert rec.consecutive_misses == 1
    assert rec.consecutive_hits == 0
    assert rec.score == pytest.approx(expected_score)


def test_confirmation_threshold(setup):
    """3 consecutive hits promote a pending event to confirmed."""
    config, db, cm, building = setup

    evt = ChangeEvent(
        event_id="evt-001",
        building_id="b-001",
        event_type="perimeter_addition",
        detected_date="2025-01-01",
        confirmed_date=None,
        confidence=0.5,
        status="pending",
        delta_wkt=None,
        description="test event",
    )
    db.insert_change_event(evt)

    for _ in range(config.confirmation_threshold):
        cm.record_hit("b-001", "perimeter_addition", 10.0)

    pending = db.get_pending_events("b-001")
    assert len(pending) == 0


def test_decay_threshold(setup):
    """5 consecutive misses demote a pending event to decayed."""
    config, db, cm, building = setup

    cm.record_hit("b-001", "perimeter_addition", 10.0)

    evt = ChangeEvent(
        event_id="evt-002",
        building_id="b-001",
        event_type="perimeter_addition",
        detected_date="2025-01-01",
        confirmed_date=None,
        confidence=0.5,
        status="pending",
        delta_wkt=None,
        description="test event",
    )
    db.insert_change_event(evt)

    for _ in range(config.decay_threshold):
        cm.record_miss("b-001", "perimeter_addition")

    pending = db.get_pending_events("b-001")
    assert len(pending) == 0


def test_classify_perimeter(setup):
    """Expanded polygon classifies as perimeter_addition."""
    _, _, cm, _ = setup

    baseline = wkt.dumps(box(0, 0, 50, 40))
    expanded = wkt.dumps(box(0, 0, 70, 40))

    result = cm.classify_change(baseline, expanded)
    assert result == "perimeter_addition"


def test_classify_roof(setup):
    """Same boundary with no net difference classifies as roof_modification."""
    _, _, cm, _ = setup

    baseline = wkt.dumps(box(0, 0, 50, 40))
    same = wkt.dumps(box(0, 0, 50, 40))

    result = cm.classify_change(baseline, same)
    assert result == "roof_modification"
