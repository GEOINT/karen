# -*- coding: utf-8 -*-
"""
karen.processors.edge_alignment — Structural edge alignment filter.

Suppresses change-detection pixels that do not align with structural edges
in the source image.  Runs edge detection via grdl-imagej, normalises the
magnitude map, and uses it as a structural alignment score to gate the
input signal.

Dependencies
------------
grdl-imagej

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
from grdl_imagej import EdgeDetector

# Map EdgeAlignmentFilter method names to grdl-imagej EdgeDetector methods.
_EDGE_METHOD_MAP = {
    "sobel": "sobel",
    "canny": "log",  # grdl-imagej has no canny; LoG is the closest.
}


@processor_tags(
    modalities=[IM.EO],
    category=PC.FILTERS,
    description="Suppress change pixels that lack structural edge support",
)
@processor_version("1.0.0")
class EdgeAlignmentFilter(ImageTransform):
    """Gate input pixels by their alignment with structural edges.

    Edge magnitude is computed on the source image, normalised to [0, 1],
    and treated as an alignment score.  Source pixels where the alignment
    score falls below *alignment_threshold* are suppressed (zeroed).

    Parameters
    ----------
    method : str
        Edge detection operator: ``'sobel'`` or ``'canny'`` (internally
        mapped to Laplacian of Gaussian via grdl-imagej).
    alignment_threshold : float
        Minimum normalised edge magnitude to retain a pixel.

    Examples
    --------
    >>> filt = EdgeAlignmentFilter(method='sobel', alignment_threshold=0.3)
    >>> result = filt.apply(change_mask)
    """

    method: Annotated[
        str,
        Options("sobel", "canny"),
        Desc("Edge detection operator"),
    ] = "sobel"
    alignment_threshold: Annotated[
        float,
        Range(min=0.0, max=1.0),
        Desc("Minimum edge magnitude to retain a pixel"),
    ] = 0.3

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply edge-alignment gating.

        Parameters
        ----------
        source : np.ndarray
            2-D input image or change mask.
        **kwargs : Any
            Runtime parameter overrides.

        Returns
        -------
        np.ndarray
            Gated image, dtype float64, same shape as *source*.
        """
        params = self._resolve_params(kwargs)
        method = params["method"]
        threshold = params["alignment_threshold"]

        image = source.astype(np.float64)

        # Compute edge magnitude.
        ij_method = _EDGE_METHOD_MAP[method]
        detector = EdgeDetector(method=ij_method)
        edges = detector.apply(image if image.ndim == 2 else np.mean(image, axis=-1))

        # Normalise to [0, 1].
        e_max = edges.max()
        if e_max > 0:
            alignment = edges / e_max
        else:
            alignment = np.zeros_like(edges)

        # Gate: zero out pixels below threshold.
        mask = alignment >= threshold
        if image.ndim == 3:
            result = image * mask[:, :, np.newaxis].astype(np.float64)
        else:
            result = image * mask.astype(np.float64)

        return result
