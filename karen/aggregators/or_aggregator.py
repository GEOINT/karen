# -*- coding: utf-8 -*-
"""
Detection OR Aggregator — Merge detections from parallel detectors.

Implements OR-merge logic: keep all primary detections, include
secondary detections only if they don't overlap with any primary
above an IoU threshold. This fills coverage gaps without duplicating
detections in overlapping regions.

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

from typing import Any, Dict, List, Optional

from shapely.geometry import Polygon
from shapely import STRtree

from grdl.image_processing.detection.models import Detection, DetectionSet
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import DetectionType as DT
from grdl.vocabulary import ImageModality as IM
from grdl.vocabulary import ProcessorCategory as PC
from grdl_rt.execution.operators import DetectionAggregator


@processor_tags(
    modalities=[IM.EO, IM.SAR],
    category=PC.FUSION,
    detection_types=[DT.PHENOMENON_SIGNATURE],
    description="Merge primary detections with non-overlapping secondary detections",
)
@processor_version("1.0.0")
class DetectionORAggregator(DetectionAggregator):
    """OR-merge: prefer primary detections, include non-overlapping secondary.

    Designed for parallel detector workflows where one detector is primary
    (e.g., SN4 off-nadir) and another is secondary (e.g., SN2 nadir).
    Primary detections are always kept. Secondary detections are included
    only if their maximum IoU with any primary detection is below the
    threshold.

    Parameters
    ----------
    iou_threshold : float
        Maximum IoU with any primary detection for a secondary detection
        to be included. Default 0.3.
    primary_key : str
        Step ID or dict key for the primary detection set.
        Default ``'sn4'``.
    secondary_key : str
        Step ID or dict key for the secondary detection set.
        Default ``'sn2'``.

    Examples
    --------
    >>> agg = DetectionORAggregator(iou_threshold=0.3)
    >>> merged = agg.aggregate({'sn4': sn4_detections, 'sn2': sn2_detections})
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        primary_key: str = 'sn4',
        secondary_key: str = 'sn2',
    ) -> None:
        self.iou_threshold = iou_threshold
        self.primary_key = primary_key
        self.secondary_key = secondary_key

    def aggregate(
        self,
        inputs: Dict[str, Any],
        **kwargs: Any,
    ) -> DetectionSet:
        """Merge primary and secondary detection sets via OR logic.

        Parameters
        ----------
        inputs : Dict[str, DetectionSet]
            ``{step_id: DetectionSet}`` from DAG fan-in. Must contain
            at least one of the configured primary/secondary keys.

        Returns
        -------
        DetectionSet
            Merged detection set with source tagging.
        """
        primary_ds = self._find_set(inputs, self.primary_key)
        secondary_ds = self._find_set(inputs, self.secondary_key)

        merged: List[Detection] = []

        # Include all primary detections, tagged
        if primary_ds is not None:
            for det in primary_ds:
                det.properties['source_detector'] = f'{self.primary_key}_primary'
                merged.append(det)

        # Include non-overlapping secondary detections
        if secondary_ds is not None:
            primary_polys = self._extract_polygons(merged)
            if primary_polys:
                tree = STRtree(primary_polys)
                for det in secondary_ds:
                    poly = self._get_polygon(det)
                    if poly is None or poly.is_empty:
                        continue
                    max_iou = self._max_iou_against_tree(
                        poly, primary_polys, tree,
                    )
                    if max_iou < self.iou_threshold:
                        det.properties['source_detector'] = (
                            f'{self.secondary_key}_secondary'
                        )
                        merged.append(det)
            else:
                # No primary detections — include all secondary
                for det in secondary_ds:
                    det.properties['source_detector'] = (
                        f'{self.secondary_key}_secondary'
                    )
                    merged.append(det)

        return DetectionSet(
            detections=merged,
            detector_name='DetectionORAggregator',
            detector_version='1.0.0',
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_set(
        inputs: Dict[str, Any],
        key: str,
    ) -> Optional[DetectionSet]:
        """Find a DetectionSet in inputs by key, with fallback aliases."""
        if key in inputs:
            return inputs[key]
        # Try 'primary'/'secondary' as aliases
        for alias in ('primary', 'secondary'):
            if alias in inputs:
                return inputs[alias]
        return None

    @staticmethod
    def _get_polygon(det: Detection) -> Optional[Polygon]:
        """Extract a shapely Polygon from a Detection."""
        geom = det.geo_geometry or det.pixel_geometry
        if geom is None:
            return None
        if isinstance(geom, Polygon):
            return geom
        # Try convex hull for non-polygon geometries
        hull = geom.convex_hull
        if isinstance(hull, Polygon):
            return hull
        return None

    @staticmethod
    def _extract_polygons(detections: List[Detection]) -> List[Polygon]:
        """Extract valid polygons from a list of detections."""
        polys = []
        for det in detections:
            geom = det.geo_geometry or det.pixel_geometry
            if geom is not None and isinstance(geom, Polygon) and not geom.is_empty:
                polys.append(geom)
        return polys

    @staticmethod
    def _compute_iou(poly_a: Polygon, poly_b: Polygon) -> float:
        """Compute Intersection over Union for two polygons."""
        if poly_a.is_empty or poly_b.is_empty:
            return 0.0
        intersection = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
        if union == 0.0:
            return 0.0
        return intersection / union

    @classmethod
    def _max_iou_against_tree(
        cls,
        query_poly: Polygon,
        primary_polys: List[Polygon],
        tree: STRtree,
    ) -> float:
        """Find the maximum IoU between a query polygon and primary polygons."""
        # Query the spatial index for candidate overlaps
        candidates = tree.query(query_poly)
        if len(candidates) == 0:
            return 0.0
        max_iou = 0.0
        for idx in candidates:
            iou = cls._compute_iou(query_poly, primary_polys[idx])
            if iou > max_iou:
                max_iou = iou
        return max_iou
