# -*- coding: utf-8 -*-
"""
karen.processors.shadow_mask — Shadow probability suppression filter.

Generates a per-pixel shadow probability from local brightness and solar
geometry, then attenuates source pixels in probable shadow regions.  The
``metadata`` parameter is automatically injected by grdl-runtime when the
processor is constructed inside a workflow.

Dependencies
------------
pysolar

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

import math
from typing import Annotated, Any

import numpy as np
from grdl.image_processing.base import ImageTransform
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality as IM
from grdl.vocabulary import ProcessorCategory as PC

from karen.utils.solar import compute_sun_position


@processor_tags(
    modalities=[IM.EO],
    category=PC.FILTERS,
    description="Suppress shadow regions using brightness and solar geometry",
)
@processor_version("1.0.0")
class ShadowProbabilityMask(ImageTransform):
    """Attenuate pixels that are likely in shadow.

    Shadow probability is computed as:

        shadow_prob = (1 - brightness) * (1 - sin(elevation))

    where *brightness* is the normalized mean intensity per pixel and
    *elevation* is the sun elevation angle in radians.  Pixels whose
    shadow probability exceeds *shadow_threshold* are scaled by
    ``(1 - shadow_prob)``.

    Parameters
    ----------
    metadata : dict or None
        Image metadata dict injected by grdl-runtime.  Must contain
        sun position keys (see :func:`karen.utils.solar.compute_sun_position`).
    shadow_threshold : float
        Probability threshold above which pixels are suppressed.

    Examples
    --------
    >>> mask = ShadowProbabilityMask(metadata=meta, shadow_threshold=0.6)
    >>> result = mask.apply(image)
    """

    shadow_threshold: Annotated[
        float,
        Range(min=0.0, max=1.0),
        Desc("Shadow probability threshold for suppression"),
    ] = 0.6

    def __init__(
        self,
        metadata: dict | None = None,
        shadow_threshold: float = 0.6,
    ):
        self.metadata = metadata
        self.shadow_threshold = shadow_threshold

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply shadow suppression to an image.

        Parameters
        ----------
        source : np.ndarray
            Input image.  2-D ``(rows, cols)`` or 3-D ``(rows, cols, bands)``.
        **kwargs : Any
            Runtime overrides.  Supports ``shadow_threshold``.

        Returns
        -------
        np.ndarray
            Shadow-attenuated image, dtype float64, same shape as input.

        Raises
        ------
        ValueError
            If *metadata* was not provided at construction or via kwargs.
        """
        params = self._resolve_params(kwargs)
        threshold = params["shadow_threshold"]
        metadata = kwargs.get("metadata", self.metadata)

        if metadata is None:
            raise ValueError(
                "ShadowProbabilityMask requires metadata with sun position. "
                "Provide metadata at construction or via kwargs."
            )

        _, elevation_deg = compute_sun_position(metadata)
        elevation_rad = math.radians(max(0.0, elevation_deg))

        image = source.astype(np.float64)

        # Compute per-pixel brightness in [0, 1].
        if image.ndim == 3:
            brightness = np.mean(image, axis=-1)
        else:
            brightness = image.copy()

        b_min, b_max = brightness.min(), brightness.max()
        if b_max > b_min:
            brightness = (brightness - b_min) / (b_max - b_min)
        else:
            brightness = np.zeros_like(brightness)

        # Shadow probability: dark pixels under low sun -> high probability.
        shadow_prob = (1.0 - brightness) * (1.0 - math.sin(elevation_rad))

        # Build suppression mask.
        suppression = np.ones_like(shadow_prob)
        mask = shadow_prob > threshold
        suppression[mask] = 1.0 - shadow_prob[mask]

        # Apply suppression to all bands.
        if image.ndim == 3:
            result = image * suppression[:, :, np.newaxis]
        else:
            result = image * suppression

        return result
