# -*- coding: utf-8 -*-
"""
karen.detectors.sn7_temporal — SpaceNet-7 multi-temporal building tracker.

Wraps the SN7 U-Net/HRNet-W48 model as a GRDL ImageDetector. Supports
single-frame detection and multi-frame temporal tracking via step-function
analysis to detect building origins and assign persistent UUIDs.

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

import uuid as uuid_module
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import structlog
import torch
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import Detection, DetectionSet
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import (
    DetectionType as DT,
)
from grdl.vocabulary import (
    GpuCapability,
)
from grdl.vocabulary import (
    ImageModality as IM,
)

from karen.config import KarenConfig
from karen.detectors.base import SpaceNetDetectorBase

if TYPE_CHECKING:
    from grdl.geolocation.base import Geolocation

log = structlog.get_logger()


@processor_tags(
    modalities=[IM.EO, IM.MSI],
    detection_types=[DT.PHENOMENON_SIGNATURE, DT.CHARACTERIZATION],
    description=(
        "Multi-temporal building tracking via SpaceNet-7 U-Net/HRNet-W48"
    ),
    gpu_capability=GpuCapability.PREFERRED,
    required_bands=4,
)
@processor_version("1.0.0")
class SN7TemporalTracker(SpaceNetDetectorBase):
    """SpaceNet-7 multi-temporal building detector and tracker.

    Supports two modes:

    - **Single-frame**: Standard detect on a single 4-channel RGBA image.
    - **Multi-frame**: Accepts ``temporal_stack`` kwarg with a list of
      RGBA frames, runs inference on each, then performs step-function
      analysis to detect building appearance events and assign persistent
      UUIDs.
    """

    _out_channels = 1

    step_threshold: Annotated[
        float, Range(min=0.0, max=1.0),
        Desc('Threshold for step-function origin detection'),
    ] = 0.3
    temporal_window: Annotated[
        int, Range(min=2, max=100),
        Desc('Minimum frames for step-function analysis'),
    ] = 3

    def __init__(
        self,
        config: KarenConfig,
        *,
        metadata: dict | None = None,
        confidence_threshold: float = 0.5,
        min_area_pixels: int = 25,
        step_threshold: float = 0.3,
        temporal_window: int = 3,
    ) -> None:
        super().__init__(
            config,
            model_name="sn7_hrnet",
            metadata=metadata,
            confidence_threshold=confidence_threshold,
            min_area_pixels=min_area_pixels,
        )
        self.step_threshold = step_threshold
        self.temporal_window = temporal_window
        self._tracking_registry: dict[str, str] = {}

    @property
    def output_fields(self) -> tuple[str, ...]:
        """Declare output field names."""
        return (
            Fields.identity.LABEL,
            Fields.identity.LABEL_CONFIDENCE,
            Fields.identity.MODEL_NAME,
            Fields.identity.MODEL_VERSION,
            Fields.identity.ASSOCIATION_ID,
            Fields.physical.AREA,
            Fields.physical.PERIMETER,
            Fields.temporal.FIRST_SEEN,
            Fields.temporal.CHANGE_TYPE,
        )

    def detect(
        self,
        source: np.ndarray,
        geolocation: Geolocation | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        """Run SN7 detection, optionally with temporal tracking.

        Parameters
        ----------
        source : np.ndarray
            RGBA image of shape ``(H, W, 4)``, uint8.
        geolocation : Geolocation or None
            Optional coordinate transformer for geo-registration.
        **kwargs
            Runtime parameter overrides. Pass ``temporal_stack`` as a
            list of ``(H, W, 4)`` arrays for multi-frame mode.

        Returns
        -------
        DetectionSet
            Detected buildings with optional temporal metadata.
        """
        params = self._resolve_params(kwargs)
        temporal_stack = kwargs.get("temporal_stack")

        if temporal_stack is not None:
            return self._detect_temporal(
                temporal_stack, geolocation, params, kwargs,
            )

        return self._detect_single(source, geolocation, params, kwargs)

    # ------------------------------------------------------------------
    # Single-frame detection
    # ------------------------------------------------------------------

    def _detect_single(
        self,
        source: np.ndarray,
        geolocation: Geolocation | None,
        params: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> DetectionSet:
        """Run standard single-frame detection."""
        self._report_progress(kwargs, 0.0)

        tensor = self._preprocess(source, in_channels=4)
        self._report_progress(kwargs, 0.1)

        raw_output = self._tile_inference(tensor)  # (1, H, W)
        self._report_progress(kwargs, 0.7)

        mask = torch.sigmoid(raw_output[0]).numpy()
        polygons_and_scores = self._postprocess_mask(
            mask, params["confidence_threshold"],
        )
        self._report_progress(kwargs, 0.9)

        polys_with_ids = self._assign_uuids(polygons_and_scores)
        result = self._build_temporal_detection_set(
            polys_with_ids,
            geolocation,
            frame_index=0,
            is_new_flags=None,
            **kwargs,
        )
        self._report_progress(kwargs, 1.0)
        return result

    # ------------------------------------------------------------------
    # Multi-frame temporal detection
    # ------------------------------------------------------------------

    def _detect_temporal(
        self,
        temporal_stack: list[np.ndarray],
        geolocation: Geolocation | None,
        params: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> DetectionSet:
        """Process a temporal stack of RGBA frames.

        Parameters
        ----------
        temporal_stack : list[np.ndarray]
            Chronologically ordered list of RGBA frames.
        geolocation : Geolocation or None
            Coordinate transformer.
        params : dict
            Resolved tunable parameters.
        kwargs : dict
            Runtime keyword arguments for callbacks.

        Returns
        -------
        DetectionSet
            Detections with temporal origin metadata.
        """
        T = len(temporal_stack)
        per_frame_masks: list[np.ndarray] = []

        for i, frame in enumerate(temporal_stack):
            self._report_progress(kwargs, i / T * 0.7)
            tensor = self._preprocess(frame, in_channels=4)
            raw_output = self._tile_inference(tensor)
            mask = torch.sigmoid(raw_output[0]).numpy()
            per_frame_masks.append(mask)

        self._report_progress(kwargs, 0.7)

        masks_3d = np.stack(per_frame_masks, axis=0)  # (T, H, W)

        if params["temporal_window"] > T:
            polygons_and_scores = self._postprocess_mask(
                per_frame_masks[-1], params["confidence_threshold"],
            )
            polys_with_ids = self._assign_uuids(polygons_and_scores)
            return self._build_temporal_detection_set(
                polys_with_ids, geolocation, frame_index=T - 1,
                is_new_flags=None, **kwargs,
            )

        # Step-function analysis
        diffs = masks_3d[1:] - masks_3d[:-1]  # (T-1, H, W)
        step_magnitude = np.max(diffs, axis=0)  # (H, W)
        origin_frame_map = np.argmax(diffs, axis=0) + 1
        step_binary = step_magnitude >= params["step_threshold"]

        # Detect buildings on the last frame
        polygons_and_scores = self._postprocess_mask(
            per_frame_masks[-1], params["confidence_threshold"],
        )
        self._report_progress(kwargs, 0.85)

        # Classify each detection as new or existing
        is_new_flags: list[tuple[bool, int]] = []
        for poly, _conf in polygons_and_scores:
            centroid = poly.centroid
            cr = int(np.clip(centroid.y, 0, masks_3d.shape[1] - 1))
            cc = int(np.clip(centroid.x, 0, masks_3d.shape[2] - 1))
            is_new = bool(step_binary[cr, cc])
            origin = int(origin_frame_map[cr, cc]) if is_new else 0
            is_new_flags.append((is_new, origin))

        polys_with_ids = self._assign_uuids(polygons_and_scores)
        self._report_progress(kwargs, 0.9)

        result = self._build_temporal_detection_set(
            polys_with_ids, geolocation, frame_index=T - 1,
            is_new_flags=is_new_flags, **kwargs,
        )
        self._report_progress(kwargs, 1.0)
        return result

    # ------------------------------------------------------------------
    # UUID tracking
    # ------------------------------------------------------------------

    def _assign_uuids(
        self,
        polygons_and_scores: list[tuple[Any, float]],
    ) -> list[tuple[Any, float, str]]:
        """Assign persistent UUIDs based on centroid proximity.

        Parameters
        ----------
        polygons_and_scores : list[tuple[Polygon, float]]
            Detected polygons with confidence.

        Returns
        -------
        list[tuple[Polygon, float, str]]
            Same polygons with an association UUID appended.
        """
        results = []
        for poly, score in polygons_and_scores:
            centroid = poly.centroid
            key = f"{round(centroid.x, 1)}_{round(centroid.y, 1)}"
            if key not in self._tracking_registry:
                self._tracking_registry[key] = str(uuid_module.uuid4())
            results.append((poly, score, self._tracking_registry[key]))
        return results

    # ------------------------------------------------------------------
    # Temporal detection set construction
    # ------------------------------------------------------------------

    def _build_temporal_detection_set(
        self,
        polys_with_ids: list[tuple[Any, float, str]],
        geolocation: Geolocation | None,
        frame_index: int,
        is_new_flags: list[tuple[bool, int]] | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        """Build a DetectionSet with temporal and association metadata.

        Parameters
        ----------
        polys_with_ids : list[tuple[Polygon, float, str]]
            Polygons with confidence and association UUIDs.
        geolocation : Geolocation or None
            Coordinate transformer.
        frame_index : int
            Zero-based frame index for ``temporal.first_seen``.
        is_new_flags : list[tuple[bool, int]] or None
            Per-detection ``(is_new_construction, origin_frame)`` flags.
            If None, all buildings are assumed existing.
        **kwargs
            Runtime keyword arguments.

        Returns
        -------
        DetectionSet
            Complete detection set with temporal properties.
        """
        params = self._resolve_params(kwargs)
        frame_dates: list[str] | None = kwargs.get("frame_dates")
        detections: list[Detection] = []

        for i, (poly, confidence, assoc_id) in enumerate(polys_with_ids):
            if confidence < params["confidence_threshold"]:
                continue

            if is_new_flags is not None and i < len(is_new_flags):
                is_new, origin = is_new_flags[i]
            else:
                is_new, origin = False, 0

            change_type = "new_construction" if is_new else "existing"
            seen_idx = origin if is_new else frame_index
            if frame_dates is not None and seen_idx < len(frame_dates):
                first_seen = frame_dates[seen_idx]
            else:
                first_seen = f"frame:{seen_idx}"

            properties: dict[str, Any] = {
                Fields.identity.LABEL: "building",
                Fields.identity.LABEL_CONFIDENCE: confidence,
                Fields.identity.MODEL_NAME: self._model_name,
                Fields.identity.MODEL_VERSION: getattr(
                    type(self), "__processor_version__", "unknown"
                ),
                Fields.identity.ASSOCIATION_ID: assoc_id,
                Fields.physical.AREA: poly.area,
                Fields.physical.PERIMETER: poly.length,
                Fields.temporal.FIRST_SEEN: first_seen,
                Fields.temporal.CHANGE_TYPE: change_type,
            }

            geo_geometry = None
            if geolocation is not None:
                geo_geometry = self._geo_register_polygon(
                    poly, geolocation,
                )

            detections.append(
                Detection(
                    pixel_geometry=poly,
                    properties=properties,
                    confidence=confidence,
                    geo_geometry=geo_geometry,
                )
            )

        return DetectionSet(
            detections=detections,
            detector_name=type(self).__name__,
            detector_version=getattr(
                type(self), "__processor_version__", "unknown"
            ),
            output_fields=self.output_fields,
        )
