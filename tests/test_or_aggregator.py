# -*- coding: utf-8 -*-
"""
DetectionORAggregator Tests.

All tests use synthetic shapely.geometry.box() polygons — no model loading.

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

import pytest
from shapely.geometry import box

from grdl.IO.models.base import ImageMetadata
from grdl.image_processing.base import ImageProcessor
from grdl.image_processing.detection.models import Detection, DetectionSet
from grdl_rt.execution.operators import DetectionAggregator
from karen.aggregators.or_aggregator import DetectionORAggregator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _det(x0, y0, x1, y1, confidence=0.9, **props):
    """Create a Detection with a box polygon."""
    return Detection(
        pixel_geometry=box(x0, y0, x1, y1),
        properties=dict(props),
        confidence=confidence,
    )


def _ds(detections, name='test'):
    """Create a DetectionSet."""
    return DetectionSet(
        detections=detections,
        detector_name=name,
        detector_version='1.0.0',
    )


@pytest.fixture
def meta():
    return ImageMetadata(
        format='test', rows=100, cols=100, dtype='float32',
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDetectionORAggregator:

    def test_no_overlap_all_kept(self, meta):
        """Non-overlapping polygons from both detectors are all kept."""
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(50, 50, 60, 60)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 2

    def test_full_overlap_secondary_dropped(self, meta):
        """Identical polygons → only primary kept."""
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(0, 0, 10, 10)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 1
        assert result.detections[0].properties['source_detector'] == 'sn4_primary'

    def test_partial_overlap_above_threshold(self, meta):
        """Secondary overlapping above IoU threshold is dropped."""
        # Two boxes with significant overlap
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(2, 2, 12, 12)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        # IoU of these two boxes is ~0.52 > 0.3 → secondary dropped
        assert len(result) == 1

    def test_partial_overlap_below_threshold(self, meta):
        """Secondary with IoU below threshold is kept."""
        # Two boxes with small overlap
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(8, 8, 20, 20)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.5)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        # IoU is ~(2*2)/(10*10 + 12*12 - 2*2) ≈ 0.015 < 0.5 → kept
        assert len(result) == 2

    def test_empty_primary(self, meta):
        """No primary detections → all secondary included."""
        primary = _ds([], 'sn4')
        secondary = _ds([_det(0, 0, 10, 10), _det(20, 20, 30, 30)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 2
        for d in result:
            assert d.properties['source_detector'] == 'sn2_secondary'

    def test_empty_secondary(self, meta):
        """No secondary detections → all primary kept."""
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 1

    def test_both_empty(self, meta):
        """Both empty → empty result."""
        primary = _ds([], 'sn4')
        secondary = _ds([], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 0

    def test_source_property_tagged(self, meta):
        """source_detector property is set on each detection."""
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(50, 50, 60, 60)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        sources = [d.properties['source_detector'] for d in result]
        assert 'sn4_primary' in sources
        assert 'sn2_secondary' in sources

    def test_custom_iou_threshold(self, meta):
        """Custom iou_threshold=0.8 changes behavior."""
        # Overlapping boxes with IoU ~0.52
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(2, 2, 12, 12)], 'sn2')
        # With threshold 0.8, the secondary is kept (0.52 < 0.8)
        agg = DetectionORAggregator(iou_threshold=0.8)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert len(result) == 2

    def test_merged_metadata(self, meta):
        """Merged DetectionSet has correct detector_name."""
        primary = _ds([_det(0, 0, 10, 10)], 'sn4')
        secondary = _ds([_det(50, 50, 60, 60)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        assert result.detector_name == 'DetectionORAggregator'

    def test_many_to_one_overlap(self, meta):
        """Multiple secondary overlapping one primary → all dropped."""
        primary = _ds([_det(0, 0, 20, 20)], 'sn4')
        secondary = _ds([
            _det(0, 0, 10, 10),
            _det(5, 5, 15, 15),
            _det(10, 10, 20, 20),
        ], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.2)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        # All secondary boxes have significant IoU with the primary
        assert len(result) == 1

    def test_confidence_preserved(self, meta):
        """Original confidence scores are unchanged after merge."""
        primary = _ds([_det(0, 0, 10, 10, confidence=0.95)], 'sn4')
        secondary = _ds([_det(50, 50, 60, 60, confidence=0.72)], 'sn2')
        agg = DetectionORAggregator(iou_threshold=0.3)
        result, _ = agg.execute(meta, {'sn4': primary, 'sn2': secondary})
        confs = sorted([d.confidence for d in result])
        assert confs == [0.72, 0.95]

    def test_is_image_processor(self):
        """DetectionORAggregator is an ImageProcessor."""
        agg = DetectionORAggregator()
        assert isinstance(agg, ImageProcessor)
        assert isinstance(agg, DetectionAggregator)
