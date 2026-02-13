# -*- coding: utf-8 -*-
"""
tests.test_change_diff — Unit tests for PixelChangeDiff.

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

from karen.processors.change_diff import PixelChangeDiff


def test_absolute_diff():
    """Known 50-unit difference is detected above threshold=15."""
    ref = np.full((64, 64), 100.0)
    src = ref.copy()
    src[20:30, 20:30] = 150.0  # 50-unit change

    diff = PixelChangeDiff(method="absolute", threshold=15.0)
    result = diff.apply(src, reference=ref)

    # Changed region flagged.
    assert result[25, 25] == 1.0
    # Unchanged region not flagged.
    assert result[0, 0] == 0.0


def test_below_threshold():
    """5-unit difference below threshold=15 produces all-zero mask."""
    ref = np.full((64, 64), 100.0)
    src = np.full((64, 64), 105.0)  # 5-unit change everywhere

    diff = PixelChangeDiff(method="absolute", threshold=15.0)
    result = diff.apply(src, reference=ref)

    assert result.sum() == 0.0


def test_ratio_diff():
    """Ratio mode detects relative change."""
    ref = np.full((64, 64), 100.0)
    src = ref.copy()
    src[10:20, 10:20] = 200.0  # 100% change

    diff = PixelChangeDiff(method="ratio", threshold=0.5)
    result = diff.apply(src, reference=ref)

    assert result[15, 15] == 1.0
    assert result[0, 0] == 0.0
