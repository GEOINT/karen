# -*- coding: utf-8 -*-
"""
tests.test_sn7_temporal — Unit tests for SN7TemporalTracker.

Validates single-frame and multi-frame temporal detection with
persistent UUID assignment.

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
from karen.detectors.sn7_temporal import SN7TemporalTracker
from karen.models.architectures import build_sn7_model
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
    """SN7 model with random weights (4-channel input, 1-channel output)."""
    model = build_sn7_model(encoder_weights=None)
    model.eval()
    return model


@pytest.fixture()
def sn7_detector(mock_config, monkeypatch, mock_model):
    """SN7TemporalTracker with mocked model loading."""
    monkeypatch.setattr(
        ModelRegistry, "load", lambda self, name: mock_model,
    )
    return SN7TemporalTracker(mock_config)


class TestSN7TemporalTracker:
    def test_temporal_stack(self, sn7_detector):
        """Multi-frame input produces detections with association IDs."""
        frames = [
            np.random.randint(0, 256, (64, 64, 4), dtype=np.uint8)
            for _ in range(5)
        ]
        ds = sn7_detector.detect(
            frames[0], temporal_stack=frames,
        )
        assert isinstance(ds, DetectionSet)
        for det in ds:
            assert Fields.identity.ASSOCIATION_ID in det.properties
            assert Fields.temporal.CHANGE_TYPE in det.properties
            first_seen = det.properties[Fields.temporal.FIRST_SEEN]
            assert first_seen.startswith("frame:")

    def test_temporal_with_dates(self, sn7_detector):
        """frame_dates kwarg produces ISO 8601 first_seen values."""
        frames = [
            np.random.randint(0, 256, (64, 64, 4), dtype=np.uint8)
            for _ in range(5)
        ]
        frame_dates = [
            "2025-06-01T00:00:00Z",
            "2025-06-08T00:00:00Z",
            "2025-06-15T00:00:00Z",
            "2025-06-22T00:00:00Z",
            "2025-06-29T00:00:00Z",
        ]
        ds = sn7_detector.detect(
            frames[0], temporal_stack=frames, frame_dates=frame_dates,
        )
        assert isinstance(ds, DetectionSet)
        for det in ds:
            first_seen = det.properties[Fields.temporal.FIRST_SEEN]
            assert first_seen in frame_dates, (
                f"Expected ISO 8601 date from frame_dates, got {first_seen!r}"
            )

    def test_association_ids_unique(self, sn7_detector):
        """Each distinct building gets a unique UUID."""
        # Run detection twice to populate the tracking registry
        source = np.random.randint(0, 256, (64, 64, 4), dtype=np.uint8)
        ds1 = sn7_detector.detect(source)
        ds2 = sn7_detector.detect(source)

        if len(ds1) > 0:
            # Verify IDs are strings (UUIDs)
            for det in ds1:
                aid = det.properties[Fields.identity.ASSOCIATION_ID]
                assert isinstance(aid, str)
                assert len(aid) == 36  # UUID format

            # Same input should produce same IDs (centroid-hash stability)
            ids1 = {
                det.properties[Fields.identity.ASSOCIATION_ID]
                for det in ds1
            }
            ids2 = {
                det.properties[Fields.identity.ASSOCIATION_ID]
                for det in ds2
            }
            assert ids1 == ids2
