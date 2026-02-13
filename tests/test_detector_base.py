# -*- coding: utf-8 -*-
"""
tests.test_detector_base — Unit tests for SpaceNetDetectorBase.

Validates preprocessing, postprocessing, and detection set construction
using a minimal concrete subclass and mock models.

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

from typing import Any

import numpy as np
import pytest
import torch
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import DetectionSet
from grdl.image_processing.versioning import processor_version

from karen.config import KarenConfig
from karen.detectors.base import SpaceNetDetectorBase
from karen.models.architectures import build_sn2_model
from karen.models.registry import ModelRegistry

# ------------------------------------------------------------------
# Minimal concrete subclass for testing abstract base
# ------------------------------------------------------------------


@processor_version("0.0.1")
class _TestDetector(SpaceNetDetectorBase):
    """Concrete detector stub for testing the base class."""

    _out_channels = 1

    def __init__(self, config: KarenConfig, **kwargs: Any) -> None:
        super().__init__(config, model_name="sn2_resnet34", **kwargs)

    @property
    def output_fields(self) -> tuple[str, ...]:
        return (Fields.identity.LABEL, Fields.physical.AREA)

    def detect(
        self,
        source: np.ndarray,
        geolocation: Any | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        params = self._resolve_params(kwargs)
        tensor = self._preprocess(source, in_channels=3)
        raw = self._tile_inference(tensor)
        mask = torch.sigmoid(raw[0]).numpy()
        polys = self._postprocess_mask(mask, params["confidence_threshold"])
        return self._build_detection_set(polys, geolocation, **kwargs)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture()
def mock_config(tmp_path):
    """KarenConfig with a small tile size for fast tests."""
    return KarenConfig(
        weights_dir=tmp_path / "weights",
        inference_tile_size=64,
        inference_batch_size=2,
    )


@pytest.fixture()
def mock_model():
    """SN2 model with random weights (no imagenet download)."""
    model = build_sn2_model(encoder_weights=None)
    model.eval()
    return model


@pytest.fixture()
def detector(mock_config, monkeypatch, mock_model):
    """_TestDetector with mocked model loading."""
    monkeypatch.setattr(
        ModelRegistry, "load", lambda self, name: mock_model,
    )
    return _TestDetector(mock_config)


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestPreprocess:
    def test_preprocess_shape(self, detector):
        """(512, 512, 3) uint8 -> (3, 512, 512) float32 tensor."""
        source = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        tensor = detector._preprocess(source, in_channels=3)
        assert tensor.shape == (3, 512, 512)
        assert tensor.dtype == torch.float32

    def test_preprocess_normalization(self, detector):
        """Output tensor values are in [0, 1]."""
        source = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        tensor = detector._preprocess(source, in_channels=3)
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0

    def test_preprocess_wrong_channels(self, detector):
        """Mismatched channels raise ValueError (non-1 mismatch)."""
        source = np.zeros((64, 64, 2), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected 3 channels"):
            detector._preprocess(source, in_channels=3)

    def test_preprocess_grayscale_2d_to_3ch(self, detector):
        """2-D (H, W) grayscale → (3, H, W) float32 tensor, all channels identical."""
        source = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        tensor = detector._preprocess(source, in_channels=3)
        assert tensor.shape == (3, 64, 64)
        assert tensor.dtype == torch.float32
        # All 3 channels should be identical
        np.testing.assert_array_equal(
            tensor[0].numpy(), tensor[1].numpy(),
        )
        np.testing.assert_array_equal(
            tensor[0].numpy(), tensor[2].numpy(),
        )

    def test_preprocess_grayscale_hwc1_to_3ch(self, detector):
        """(H, W, 1) grayscale → (3, H, W) float32 tensor."""
        source = np.random.randint(0, 256, (64, 64, 1), dtype=np.uint8)
        tensor = detector._preprocess(source, in_channels=3)
        assert tensor.shape == (3, 64, 64)
        np.testing.assert_array_equal(
            tensor[0].numpy(), tensor[1].numpy(),
        )

    def test_preprocess_grayscale_to_4ch(self, detector):
        """2-D (H, W) → (4, H, W) for SN7 case."""
        source = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        tensor = detector._preprocess(source, in_channels=4)
        assert tensor.shape == (4, 64, 64)
        # All 4 channels should be identical (broadcast from 1)
        for c in range(1, 4):
            np.testing.assert_array_equal(
                tensor[0].numpy(), tensor[c].numpy(),
            )

    def test_preprocess_2ch_to_3ch_raises(self, detector):
        """2-channel → 3-channel still raises ValueError (non-trivial mismatch)."""
        source = np.zeros((64, 64, 2), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected 3 channels"):
            detector._preprocess(source, in_channels=3)


class TestPostprocess:
    def test_postprocess_threshold(self, detector):
        """Mask with high-value region produces at least one polygon."""
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[10:30, 10:30] = 0.9  # 20x20 block
        polygons = detector._postprocess_mask(mask, threshold=0.5)
        assert len(polygons) >= 1
        poly, conf = polygons[0]
        assert conf > 0.5
        assert poly.area > 0

    def test_postprocess_empty(self, detector):
        """All-zero mask returns no polygons."""
        mask = np.zeros((64, 64), dtype=np.float32)
        polygons = detector._postprocess_mask(mask, threshold=0.5)
        assert len(polygons) == 0


class TestMetadataInjection:
    def test_metadata_injection(self, mock_config):
        """metadata kwarg is stored as _metadata on the instance."""
        meta = {"sun_azimuth": 180.0}
        det = _TestDetector(mock_config, metadata=meta)
        assert det._metadata == {"sun_azimuth": 180.0}

    def test_metadata_default_none(self, mock_config):
        """metadata defaults to None when not provided."""
        det = _TestDetector(mock_config)
        assert det._metadata is None


class TestBuildDetectionSet:
    def test_build_detection_set(self, detector):
        """DetectionSet has correct fields and structure."""
        from shapely.geometry import box

        polygons_and_scores = [
            (box(10, 10, 50, 50), 0.8),
            (box(100, 100, 150, 150), 0.6),
        ]
        ds = detector._build_detection_set(polygons_and_scores, None)
        assert isinstance(ds, DetectionSet)
        assert len(ds) == 2
        for det in ds:
            assert Fields.identity.LABEL in det.properties
            assert Fields.physical.AREA in det.properties
            assert det.confidence > 0
            assert det.geo_geometry is None  # no geolocation provided
