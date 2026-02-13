# -*- coding: utf-8 -*-
"""
karen.processors.change_diff — Pixel-wise temporal change detection.

Computes per-pixel difference between a source image and a reference image,
producing a binary change mask where the difference exceeds a threshold.
Supports absolute and ratio-based differencing.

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

from typing import Annotated, Any

import numpy as np
from grdl.image_processing.base import ImageTransform
from grdl.image_processing.params import Desc, Options, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality as IM
from grdl.vocabulary import ProcessorCategory as PC


@processor_tags(
    modalities=[IM.EO, IM.SAR],
    category=PC.SEGMENTATION,
    description="Binary change mask from pixel-wise temporal differencing",
)
@processor_version("1.0.0")
class PixelChangeDiff(ImageTransform):
    """Produce a binary change mask from two co-registered images.

    The reference image is passed via ``kwargs['reference']``.

    Parameters
    ----------
    method : str
        ``'absolute'``: ``|source - reference|``.
        ``'ratio'``: ``|source - reference| / (|reference| + eps)``.
    threshold : float
        Difference magnitude above which a pixel is flagged as changed.

    Examples
    --------
    >>> diff = PixelChangeDiff(method='absolute', threshold=15.0)
    >>> mask = diff.apply(image_t1, reference=image_t0)
    """

    method: Annotated[
        str,
        Options("absolute", "ratio"),
        Desc("Differencing method"),
    ] = "absolute"
    threshold: Annotated[
        float,
        Range(min=0.0, max=255.0),
        Desc("Change detection threshold"),
    ] = 15.0

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Compute binary change mask.

        Parameters
        ----------
        source : np.ndarray
            Current-time image.
        **kwargs : Any
            Must include ``reference`` (np.ndarray) — the baseline image.
            Also accepts runtime parameter overrides.

        Returns
        -------
        np.ndarray
            Binary mask (0/1), dtype float64, same shape as *source*.

        Raises
        ------
        KeyError
            If ``reference`` is not provided in *kwargs*.
        """
        params = self._resolve_params(kwargs)
        method = params["method"]
        threshold = params["threshold"]

        reference = kwargs["reference"]
        src = source.astype(np.float64)
        ref = reference.astype(np.float64)

        if method == "absolute":
            diff = np.abs(src - ref)
        else:  # ratio
            diff = np.abs(src - ref) / (np.abs(ref) + 1e-8)

        return (diff > threshold).astype(np.float64)
