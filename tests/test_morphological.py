# -*- coding: utf-8 -*-
"""
tests.test_morphological — Unit tests for MorphologicalCleanup.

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

from karen.processors.morphological import MorphologicalCleanup


def test_opening_removes_small():
    """Opening removes isolated single-pixel noise dots."""
    mask = np.zeros((64, 64), dtype=np.float64)
    # Large blob (should survive).
    mask[20:40, 20:40] = 1.0
    # Isolated noise dots (should be removed).
    mask[5, 5] = 1.0
    mask[55, 55] = 1.0

    cleanup = MorphologicalCleanup(operation="opening", kernel_size=3)
    result = cleanup.apply(mask)

    # Noise dots removed.
    assert result[5, 5] == 0.0
    assert result[55, 55] == 0.0
    # Core of large blob preserved.
    assert result[30, 30] > 0.0


def test_closing_fills_holes():
    """Closing fills small holes inside a solid region."""
    mask = np.ones((64, 64), dtype=np.float64)
    # Poke a small 1-pixel hole.
    mask[30, 30] = 0.0

    cleanup = MorphologicalCleanup(operation="closing", kernel_size=3)
    result = cleanup.apply(mask)

    # Hole should be filled.
    assert result[30, 30] > 0.0
