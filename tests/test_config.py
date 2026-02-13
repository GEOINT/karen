# -*- coding: utf-8 -*-
"""
tests.test_config — Unit tests for KarenConfig.

Verifies default values, constructor overrides, and immutability of the
frozen dataclass.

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

import dataclasses
from pathlib import Path

import pytest

from karen.config import KarenConfig


class TestKarenConfig:
    """Tests for the KarenConfig frozen dataclass."""

    def test_default_config(self):
        """All default values match the specification."""
        cfg = KarenConfig()
        assert cfg.data_dir == Path("C:/tmp/karen/data")
        assert cfg.weights_dir == Path("C:/tmp/karen/weights")
        assert cfg.database_path == Path("C:/tmp/karen/karen.db")
        assert cfg.confirmation_threshold == 3
        assert cfg.decay_threshold == 5
        assert cfg.hit_increment == pytest.approx(0.2)
        assert cfg.decay_factor == pytest.approx(0.7)
        assert cfg.min_building_area_m2 == pytest.approx(10.0)
        assert cfg.iou_match_threshold == pytest.approx(0.3)
        assert cfg.detection_confidence_floor == pytest.approx(0.3)
        assert cfg.shadow_probability_threshold == pytest.approx(0.6)
        assert cfg.inference_tile_size == 512
        assert cfg.inference_batch_size == 4

    def test_config_override(self):
        """Constructor kwargs override defaults."""
        cfg = KarenConfig(confirmation_threshold=5)
        assert cfg.confirmation_threshold == 5
        # Other fields retain defaults.
        assert cfg.decay_threshold == 5
        assert cfg.inference_tile_size == 512

    def test_config_frozen(self):
        """Assigning to a field raises FrozenInstanceError."""
        cfg = KarenConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.confirmation_threshold = 99  # type: ignore[misc]
