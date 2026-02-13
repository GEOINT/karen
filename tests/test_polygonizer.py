# -*- coding: utf-8 -*-
"""
tests.test_polygonizer — Unit tests for MaskPolygonizer and extract_polygons.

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

from karen.processors.polygonizer import MaskPolygonizer, extract_polygons


def test_single_blob():
    """One connected component produces exactly 1 polygon."""
    mask = np.zeros((64, 64), dtype=np.float64)
    mask[10:30, 10:30] = 1.0  # 20x20 = 400 pixels

    poly = MaskPolygonizer(min_area_px=25)
    labeled = poly.apply(mask)
    polygons = extract_polygons(labeled)

    assert len(polygons) == 1
    assert polygons[0].area > 0


def test_min_area_filter():
    """Small component below min_area_px is removed from labeled output."""
    mask = np.zeros((64, 64), dtype=np.float64)
    # Large blob: 20x20 = 400 pixels.
    mask[10:30, 10:30] = 1.0
    # Tiny blob: 2x2 = 4 pixels.
    mask[50:52, 50:52] = 1.0

    poly = MaskPolygonizer(min_area_px=25)
    labeled = poly.apply(mask)

    # Only the large blob survives.
    assert labeled.max() == 1
    # Tiny blob region is background.
    assert labeled[51, 51] == 0


def test_multiple_blobs():
    """Two well-separated components produce 2 polygons."""
    mask = np.zeros((100, 100), dtype=np.float64)
    mask[10:30, 10:30] = 1.0
    mask[60:80, 60:80] = 1.0

    poly = MaskPolygonizer(min_area_px=10)
    labeled = poly.apply(mask)
    polygons = extract_polygons(labeled)

    assert len(polygons) == 2


def test_extract_polygons_empty():
    """All-background labeled array produces no polygons."""
    labeled = np.zeros((32, 32), dtype=np.int32)
    polygons = extract_polygons(labeled)
    assert polygons == []
