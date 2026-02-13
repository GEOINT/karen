# -*- coding: utf-8 -*-
"""
tests.test_edge_alignment — Unit tests for EdgeAlignmentFilter.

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

from karen.processors.edge_alignment import EdgeAlignmentFilter


def test_aligned_edges_preserved():
    """Sharp block edge produces high alignment, pixels near edge preserved."""
    image = np.zeros((64, 64), dtype=np.float64)
    image[20:44, 20:44] = 200.0  # bright block

    filt = EdgeAlignmentFilter(method="sobel", alignment_threshold=0.2)
    result = filt.apply(image)

    # Pixels right on the edge boundary should be retained.
    edge_region = result[19:21, 20:44]  # top edge of the block
    assert edge_region.max() > 0.0


def test_unaligned_suppressed():
    """Uniform region has no edges; all pixels suppressed."""
    image = np.full((64, 64), 100.0)

    filt = EdgeAlignmentFilter(method="sobel", alignment_threshold=0.3)
    result = filt.apply(image)

    # A perfectly uniform image has zero edge magnitude everywhere.
    assert result.sum() == 0.0
