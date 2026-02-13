# -*- coding: utf-8 -*-
"""
tests.test_sn2_footprint — Unit tests for SN2FootprintDetector.

Validates end-to-end detection on synthetic imagery with mocked model
weights.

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
from karen.detectors.sn2_footprint import SN2FootprintDetector
from karen.models.architectures import build_sn2_model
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
    """SN2 model with random weights."""
    model = build_sn2_model(encoder_weights=None)
    model.eval()
    return model


@pytest.fixture()
def sn2_detector(mock_config, monkeypatch, mock_model):
    """SN2FootprintDetector with mocked model loading."""
    monkeypatch.setattr(
        ModelRegistry, "load", lambda self, name: mock_model,
    )
    return SN2FootprintDetector(mock_config)


class TestSN2FootprintDetector:
    def test_detect_returns_detection_set(self, sn2_detector):
        """Synthetic 512x512 RGB image produces a valid DetectionSet."""
        source = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        ds = sn2_detector.detect(source)
        assert isinstance(ds, DetectionSet)
        # Random weights may or may not detect anything, but the
        # return type and structure must be correct.
        for det in ds:
            assert Fields.identity.LABEL in det.properties
            assert Fields.identity.MODEL_NAME in det.properties
            assert det.properties[Fields.identity.MODEL_NAME] == "sn2_resnet34"

    def test_output_fields(self, sn2_detector):
        """output_fields tuple contains expected field constants."""
        fields = sn2_detector.output_fields
        assert Fields.identity.LABEL in fields
        assert Fields.identity.LABEL_CONFIDENCE in fields
        assert Fields.identity.MODEL_NAME in fields
        assert Fields.identity.MODEL_VERSION in fields
        assert Fields.physical.AREA in fields
        assert Fields.physical.PERIMETER in fields
