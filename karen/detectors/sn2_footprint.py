# -*- coding: utf-8 -*-
"""
karen.detectors.sn2_footprint — SpaceNet-2 building footprint detector.

Wraps the SN2 U-Net/ResNet34 model as a GRDL ImageDetector. Produces
binary building masks from 3-channel RGB imagery, then polygonizes via
connected-component labeling.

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

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import DetectionSet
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


@processor_tags(
    modalities=[IM.EO],
    detection_types=[DT.PHENOMENON_SIGNATURE],
    description="Building footprint extraction via SpaceNet-2 U-Net/ResNet34",
    gpu_capability=GpuCapability.PREFERRED,
    required_bands=3,
)
@processor_version("1.0.0")
class SN2FootprintDetector(SpaceNetDetectorBase):
    """SpaceNet-2 building footprint detector.

    Single-channel sigmoid output from U-Net with ResNet34 encoder.
    Input: 3-channel RGB imagery. Output: building footprint polygons.
    """

    _out_channels = 1

    def __init__(
        self, config: KarenConfig, **kwargs: Any,
    ) -> None:
        super().__init__(config, model_name="sn2_resnet34", **kwargs)

    @property
    def output_fields(self) -> tuple[str, ...]:
        """Declare output field names."""
        return (
            Fields.identity.LABEL,
            Fields.identity.LABEL_CONFIDENCE,
            Fields.identity.MODEL_NAME,
            Fields.identity.MODEL_VERSION,
            Fields.physical.AREA,
            Fields.physical.PERIMETER,
        )

    def detect(
        self,
        source: np.ndarray,
        geolocation: Geolocation | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        """Run SN2 building detection on an RGB image.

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
            Detected building footprint polygons.
        """
        params = self._resolve_params(kwargs)
        self._report_progress(kwargs, 0.0)

        tensor = self._preprocess(source, in_channels=3)
        self._report_progress(kwargs, 0.1)

        raw_output = self._tile_inference(tensor)  # (1, H, W)
        self._report_progress(kwargs, 0.7)

        mask = torch.sigmoid(raw_output[0]).numpy()  # (H, W)

        polygons_and_scores = self._postprocess_mask(
            mask, params["confidence_threshold"],
        )
        self._report_progress(kwargs, 0.9)

        result = self._build_detection_set(
            polygons_and_scores, geolocation, **kwargs,
        )
        self._report_progress(kwargs, 1.0)
        return result
