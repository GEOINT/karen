# -*- coding: utf-8 -*-
"""
karen.detectors.sn4_offnadir — SpaceNet-4 off-nadir building detector.

Wraps the SN4 U-Net/DenseNet161 model as a GRDL ImageDetector. Produces
3-channel output (body, separation, contour) and uses seed-based instance
segmentation to separate touching buildings.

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

from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import torch
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import DetectionSet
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
from scipy.ndimage import label as ndimage_label
from shapely.geometry import Polygon

from karen.config import KarenConfig
from karen.detectors.base import SpaceNetDetectorBase

if TYPE_CHECKING:
    from grdl.geolocation.base import Geolocation


@processor_tags(
    modalities=[IM.EO],
    detection_types=[DT.PHENOMENON_SIGNATURE],
    description=(
        "Off-nadir building footprint extraction via "
        "SpaceNet-4 U-Net/DenseNet161"
    ),
    gpu_capability=GpuCapability.PREFERRED,
    required_bands=3,
)
@processor_version("1.0.0")
class SN4OffNadirDetector(SpaceNetDetectorBase):
    """SpaceNet-4 off-nadir building detector.

    Three-channel output (body, separation, contour) from U-Net with
    DenseNet161 encoder. Uses seed-based instance segmentation:
    ``seeds = body * (1 - separation) * (1 - 0.1 * contour)``.
    """

    _out_channels = 3

    nadir_angle: Annotated[
        float, Range(min=0.0, max=60.0),
        Desc('Off-nadir viewing angle in degrees'),
    ] = 0.0

    def __init__(
        self,
        config: KarenConfig,
        *,
        metadata: dict | None = None,
        confidence_threshold: float = 0.5,
        min_area_pixels: int = 25,
        nadir_angle: float = 0.0,
    ) -> None:
        super().__init__(
            config,
            model_name="sn4_densenet161",
            metadata=metadata,
            confidence_threshold=confidence_threshold,
            min_area_pixels=min_area_pixels,
        )
        self.nadir_angle = nadir_angle

    @property
    def output_fields(self) -> tuple[str, ...]:
        """Declare output field names."""
        return (
            Fields.identity.LABEL,
            Fields.identity.LABEL_CONFIDENCE,
            Fields.identity.MODEL_NAME,
            Fields.identity.MODEL_VERSION,
            Fields.identity.CATEGORY,
            Fields.physical.AREA,
            Fields.physical.PERIMETER,
        )

    def detect(
        self,
        source: np.ndarray,
        geolocation: Geolocation | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        """Run SN4 building detection with watershed instance separation.

        Parameters
        ----------
        source : np.ndarray
            RGB image of shape ``(H, W, 3)``, uint8.
        geolocation : Geolocation or None
            Optional coordinate transformer for geo-registration.
        **kwargs
            Runtime parameter overrides and callbacks.

        Returns
        -------
        DetectionSet
            Detected building footprint polygons with instance separation.
        """
        params = self._resolve_params(kwargs)
        self._report_progress(kwargs, 0.0)

        tensor = self._preprocess(source, in_channels=3)
        self._report_progress(kwargs, 0.1)

        raw_output = self._tile_inference(tensor)  # (3, H, W)
        self._report_progress(kwargs, 0.6)

        body = torch.sigmoid(raw_output[0]).numpy()
        separation = torch.sigmoid(raw_output[1]).numpy()
        contour = torch.sigmoid(raw_output[2]).numpy()

        # Seed-based instance segmentation
        seeds = body * (1.0 - separation) * (1.0 - 0.1 * contour)

        polygons_and_scores = self._watershed_postprocess(
            seeds, body, params["confidence_threshold"],
        )
        self._report_progress(kwargs, 0.9)

        nadir = params.get("nadir_angle", self.nadir_angle)
        category = "off-nadir" if nadir > 10.0 else "nadir"
        extra = {Fields.identity.CATEGORY: category}

        result = self._build_detection_set(
            polygons_and_scores, geolocation,
            extra_properties=extra, **kwargs,
        )
        self._report_progress(kwargs, 1.0)
        return result

    def _watershed_postprocess(
        self,
        seeds: np.ndarray,
        body: np.ndarray,
        threshold: float,
    ) -> list[tuple[Polygon, float]]:
        """Segment buildings using seed mask and body probability.

        Parameters
        ----------
        seeds : np.ndarray
            Seed probability mask ``(H, W)`` after instance separation.
        body : np.ndarray
            Body probability mask ``(H, W)``.
        threshold : float
            Binary threshold for seed detection.

        Returns
        -------
        list[tuple[Polygon, float]]
            Polygons with confidence scores.
        """
        seed_binary = (seeds >= threshold).astype(np.uint8)
        labels, num_features = ndimage_label(seed_binary)

        results: list[tuple[Polygon, float]] = []
        for label_id in range(1, num_features + 1):
            component_mask = labels == label_id
            area_pixels = int(component_mask.sum())
            if area_pixels < self.min_area_pixels:
                continue

            mean_conf = float(body[component_mask].mean())
            poly = self._mask_to_polygon(component_mask)
            if poly is not None and poly.is_valid and not poly.is_empty:
                results.append((poly, mean_conf))

        return results
