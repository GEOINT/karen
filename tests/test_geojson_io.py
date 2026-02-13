# -*- coding: utf-8 -*-
"""
tests.test_geojson_io — Tests for GeoJSON DetectionSet serialization.

Verifies round-trip fidelity of :func:`save_detection_set` and
:func:`load_detection_set` using the shared ``sample_detection_set``
fixture.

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

from karen.utils.geojson_io import load_detection_set, save_detection_set


class TestGeoJsonIo:
    """GeoJSON serialization round-trip tests."""

    def test_save_load_roundtrip(self, sample_detection_set, tmp_path):
        """DetectionSet survives GeoJSON serialization round-trip."""
        path = tmp_path / "detections.geojson"
        save_detection_set(sample_detection_set, path)
        loaded = load_detection_set(path)

        assert len(loaded) == len(sample_detection_set)
        assert loaded.detector_name == sample_detection_set.detector_name
        assert loaded.detector_version == sample_detection_set.detector_version
        assert loaded.output_fields == sample_detection_set.output_fields

        for orig, restored in zip(sample_detection_set, loaded, strict=True):
            assert orig.pixel_geometry.equals(restored.pixel_geometry)
            assert orig.confidence == pytest.approx(restored.confidence)

    def test_save_creates_file(self, sample_detection_set, tmp_path):
        """save_detection_set creates the output file at the specified path."""
        path = tmp_path / "output" / "detections.geojson"
        save_detection_set(sample_detection_set, path)
        assert path.exists()
        assert path.stat().st_size > 0
