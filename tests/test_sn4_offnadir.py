# -*- coding: utf-8 -*-
"""
tests.test_sn4_offnadir — Unit tests for SN4OffNadirDetector.

Validates 3-channel output handling and watershed instance segmentation
using mocked model weights.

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
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import DetectionSet

from karen.config import KarenConfig
from karen.detectors.sn4_offnadir import SN4OffNadirDetector
from karen.models.architectures import build_sn4_model
from karen.models.registry import ModelRegistry


@pytest.fixture()
def mock_config(tmp_path):
    """KarenConfig with small tile size for fast tests."""
    return KarenConfig(
        weights_dir=tmp_path / "weights",
        inference_tile_size=64,
        inference_batch_size=2,
    )


@pytest.fixture()
def mock_model():
    """SN4 model with random weights (3-channel output)."""
    model = build_sn4_model(encoder_weights=None)
    model.eval()
    return model


@pytest.fixture()
def sn4_detector(mock_config, monkeypatch, mock_model):
    """SN4OffNadirDetector with mocked model loading."""
    monkeypatch.setattr(
        ModelRegistry, "load", lambda self, name: mock_model,
    )
    return SN4OffNadirDetector(mock_config)


class TestSN4OffNadirDetector:
    def test_detect_3mask(self, sn4_detector):
        """3-channel output is handled correctly, returns DetectionSet."""
        source = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        ds = sn4_detector.detect(source)
        assert isinstance(ds, DetectionSet)
        for det in ds:
            assert Fields.identity.LABEL in det.properties
            assert Fields.identity.CATEGORY in det.properties
            assert det.properties[Fields.identity.MODEL_NAME] == (
                "sn4_densenet161"
            )

    def test_watershed_postprocess(self, sn4_detector):
        """Watershed separates two distinct bright blobs."""
        body = np.zeros((64, 64), dtype=np.float32)
        body[5:20, 5:20] = 0.9  # building A
        body[35:50, 35:50] = 0.9  # building B

        sep = np.zeros((64, 64), dtype=np.float32)
        # Separation stripe between the two buildings
        sep[20:35, :] = 0.9

        seeds = body * (1.0 - sep) * (1.0 - 0.1 * np.zeros_like(body))

        polygons = sn4_detector._watershed_postprocess(
            seeds, body, threshold=0.5,
        )
        # Should find at least 2 distinct polygons
        assert len(polygons) >= 2
