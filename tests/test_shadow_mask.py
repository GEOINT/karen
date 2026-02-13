# -*- coding: utf-8 -*-
"""
tests.test_shadow_mask — Unit tests for ShadowProbabilityMask.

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

from karen.processors.shadow_mask import ShadowProbabilityMask


def test_shadow_high_sun():
    """High sun elevation produces minimal shadow suppression."""
    metadata = {"sun_azimuth": 180.0, "sun_elevation": 80.0}
    mask = ShadowProbabilityMask(metadata=metadata, shadow_threshold=0.6)
    image = np.full((64, 64), 128.0)
    result = mask.apply(image)

    # With high elevation, shadow_prob = (1-brightness)*(1-sin(80°)) is small.
    # Most values should be preserved.
    assert result.mean() == pytest.approx(image.mean(), rel=0.3)


def test_shadow_low_sun():
    """Low sun elevation causes stronger suppression on dark pixels."""
    metadata = {"sun_azimuth": 180.0, "sun_elevation": 10.0}
    mask = ShadowProbabilityMask(metadata=metadata, shadow_threshold=0.3)

    # Create image with dark and bright regions.
    image = np.zeros((64, 64))
    image[:32, :] = 200.0  # bright half
    image[32:, :] = 20.0   # dark half

    result = mask.apply(image)

    # Dark region under low sun should be suppressed more.
    bright_ratio = result[:32, :].mean() / max(image[:32, :].mean(), 1e-9)
    dark_ratio = result[32:, :].mean() / max(image[32:, :].mean(), 1e-9)
    assert dark_ratio < bright_ratio


def test_metadata_injection():
    """ShadowProbabilityMask.__init__ accepts a metadata parameter."""
    meta = {"sun_azimuth": 180.0, "sun_elevation": 45.0}
    mask = ShadowProbabilityMask(metadata=meta)
    assert mask.metadata is meta
    assert mask.shadow_threshold == pytest.approx(0.6)


def test_shadow_no_metadata_raises():
    """Raises ValueError when metadata is not provided."""
    mask = ShadowProbabilityMask()
    image = np.ones((16, 16))
    with pytest.raises(ValueError, match="requires metadata"):
        mask.apply(image)
