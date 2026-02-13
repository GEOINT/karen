# -*- coding: utf-8 -*-
"""
tests.test_solar — Unit tests for sun position computation.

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

from karen.utils.solar import compute_sun_position


def test_compute_sun_position(mock_metadata):
    """Direct sun_azimuth/sun_elevation values are returned as-is."""
    az, el = compute_sun_position(mock_metadata)
    assert az == pytest.approx(180.0)
    assert el == pytest.approx(45.0)


def test_compute_sun_position_missing_keys():
    """Raises ValueError when neither direct nor computed keys exist."""
    with pytest.raises(ValueError, match="missing required keys"):
        compute_sun_position({"unrelated_key": 42})


def test_compute_sun_position_pysolar_fallback():
    """Falls back to pysolar when direct keys are absent."""
    metadata = {
        "image_datetime": "2025-06-15T17:00:00Z",  # ~1 PM EDT
        "center_lat": 38.8977,
        "center_lon": -77.0365,
    }
    az, el = compute_sun_position(metadata)
    # Early afternoon in June at DC latitude — sun is high.
    assert isinstance(az, float)
    assert isinstance(el, float)
    assert el > 50.0  # Sun well above horizon around solar noon.
