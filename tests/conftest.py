# -*- coding: utf-8 -*-
"""
tests.conftest — Shared pytest fixtures for the karen test suite.

Provides synthetic imagery, mock metadata, temporary database paths,
and sample detection sets. All data is generated — no real imagery or
network access required.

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

import numpy as np
import pytest
from grdl.image_processing.detection import Detection, DetectionSet, Fields
from shapely.geometry import box


@pytest.fixture()
def synthetic_image_pair():
    """Return two 512x512x3 uint8 arrays with a known difference.

    Image A is uniform mid-grey (128). Image B is identical except for a
    50x50 bright-white block at rows 200-250, cols 200-250.
    """
    rng = np.random.default_rng(42)
    image_a = rng.integers(100, 160, size=(512, 512, 3), dtype=np.uint8)
    image_b = image_a.copy()
    image_b[200:250, 200:250, :] = 255
    return image_a, image_b


@pytest.fixture()
def mock_metadata():
    """Return a metadata dict with realistic solar/geo values."""
    return {
        "sun_azimuth": 180.0,
        "sun_elevation": 45.0,
        "image_datetime": "2025-06-15T10:30:00Z",
        "center_lat": 38.8977,
        "center_lon": -77.0365,
    }


@pytest.fixture()
def tmp_database(tmp_path):
    """Return a Path to a temporary SQLite file in pytest's tmp_path."""
    return tmp_path / "karen_test.db"


@pytest.fixture()
def sample_detection_set():
    """Return a DetectionSet with 5 building polygon detections.

    Each detection uses shapely.geometry.box for simple rectangular
    footprints and populates standard Fields constants.
    """
    boxes = [
        box(10, 10, 60, 50),
        box(100, 20, 180, 90),
        box(200, 200, 250, 250),
        box(300, 100, 370, 160),
        box(400, 300, 480, 380),
    ]
    detections = []
    for i, geom in enumerate(boxes):
        det = Detection(
            pixel_geometry=geom,
            properties={
                Fields.identity.LABEL: "building",
                Fields.identity.LABEL_CONFIDENCE: 0.85 + i * 0.03,
                Fields.identity.MODEL_NAME: "sn2_unet_resnet34",
                Fields.identity.MODEL_VERSION: "1.0.0",
                Fields.physical.AREA: geom.area,
            },
            confidence=0.85 + i * 0.03,
        )
        detections.append(det)
    return DetectionSet(
        detections=detections,
        detector_name="SN2FootprintDetector",
        detector_version="1.0.0",
        output_fields=(
            Fields.identity.LABEL,
            Fields.identity.LABEL_CONFIDENCE,
            Fields.identity.MODEL_NAME,
            Fields.physical.AREA,
        ),
    )
