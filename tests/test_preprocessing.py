# -*- coding: utf-8 -*-
"""
tests.test_preprocessing — Unit tests for ImageNormalizer and BandSelector.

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

from karen.processors.preprocessing import BandSelector, ImageNormalizer


def test_normalizer_percentile():
    """Percentile normalization produces values approximately in [0, 1]."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(100, 100), dtype=np.uint8)

    norm = ImageNormalizer(method="percentile")
    result = norm.apply(image)

    assert result.dtype == np.float64
    assert result.min() >= 0.0 - 1e-9
    assert result.max() <= 1.0 + 1e-9


def test_normalizer_zscore():
    """Z-score normalization produces mean ~ 0, std ~ 1."""
    rng = np.random.default_rng(1)
    image = rng.normal(100, 30, size=(200, 200)).astype(np.float64)

    norm = ImageNormalizer(method="zscore")
    result = norm.apply(image)

    assert result.mean() == pytest.approx(0.0, abs=1e-6)
    assert result.std() == pytest.approx(1.0, abs=1e-6)


def test_normalizer_minmax():
    """Min-max normalization maps to [0, 1]."""
    image = np.array([[10.0, 50.0], [30.0, 90.0]])
    norm = ImageNormalizer(method="minmax")
    result = norm.apply(image)

    assert result.min() == pytest.approx(0.0)
    assert result.max() == pytest.approx(1.0)


def test_band_selector():
    """BandSelector extracts requested bands from a 3-D array."""
    rng = np.random.default_rng(2)
    image = rng.random((3, 100, 100))

    selector = BandSelector(bands=(0, 2))
    result = selector.apply(image)

    assert result.shape == (2, 100, 100)
    np.testing.assert_array_equal(result[0], image[0])
    np.testing.assert_array_equal(result[1], image[2])


def test_band_selector_rejects_2d():
    """BandSelector raises ValueError on 2-D input."""
    image = np.zeros((100, 100))
    selector = BandSelector()
    with pytest.raises(ValueError, match="3-D"):
        selector.apply(image)
