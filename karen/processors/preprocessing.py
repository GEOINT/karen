# -*- coding: utf-8 -*-
"""
karen.processors.preprocessing — Radiometric normalization and band selection.

Provides ``ImageNormalizer`` for per-pixel intensity normalization (percentile
clip, z-score, min-max) and ``BandSelector`` for extracting / reordering bands
from multi-band imagery.  Both follow the GRDL ``ImageTransform`` pattern.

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
    category=PC.ENHANCE,
    description="Normalize pixel intensities via percentile, z-score, or min-max",
)
@processor_version("1.0.0")
class ImageNormalizer(ImageTransform):
    """Normalize image intensities to a standard range.

    Parameters
    ----------
    method : str
        Normalization strategy: ``'percentile'`` clips at *plow*/*phigh*
        then scales to [0, 1]; ``'zscore'`` subtracts the mean and
        divides by standard deviation; ``'minmax'`` scales to [0, 1].
    plow : float
        Low percentile for percentile normalization.
    phigh : float
        High percentile for percentile normalization.

    Examples
    --------
    >>> norm = ImageNormalizer(method='percentile')
    >>> result = norm.apply(image)
    """

    method: Annotated[
        str,
        Options("percentile", "zscore", "minmax"),
        Desc("Normalization strategy"),
    ] = "percentile"
    plow: Annotated[
        float,
        Range(min=0.0, max=100.0),
        Desc("Low percentile for clipping"),
    ] = 2.0
    phigh: Annotated[
        float,
        Range(min=0.0, max=100.0),
        Desc("High percentile for clipping"),
    ] = 98.0

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply intensity normalization.

        Parameters
        ----------
        source : np.ndarray
            Input image array (2-D or 3-D).
        **kwargs : Any
            Runtime parameter overrides.

        Returns
        -------
        np.ndarray
            Normalized image, dtype float64.
        """
        params = self._resolve_params(kwargs)
        method = params["method"]
        image = source.astype(np.float64)

        if method == "percentile":
            lo = np.percentile(image, params["plow"])
            hi = np.percentile(image, params["phigh"])
            image = np.clip(image, lo, hi)
            denom = hi - lo
            if denom > 0:
                image = (image - lo) / denom
            else:
                image = np.zeros_like(image)
        elif method == "zscore":
            mean = np.mean(image)
            std = np.std(image)
            if std > 0:
                image = (image - mean) / std
            else:
                image = image - mean
        elif method == "minmax":
            lo = np.min(image)
            hi = np.max(image)
            denom = hi - lo
            if denom > 0:
                image = (image - lo) / denom
            else:
                image = np.zeros_like(image)

        return image


@processor_tags(
    modalities=[IM.EO, IM.MSI],
    category=PC.ENHANCE,
    description="Select and reorder spectral bands from multi-band imagery",
)
@processor_version("1.0.0")
class BandSelector(ImageTransform):
    """Extract or reorder bands from a multi-band image.

    Parameters
    ----------
    bands : tuple[int, ...]
        Indices of bands to select from the first axis of a
        ``(bands, rows, cols)`` array.

    Examples
    --------
    >>> selector = BandSelector(bands=(0, 2))
    >>> rgb_to_rb = selector.apply(image_3band)
    """

    bands: Annotated[
        tuple,
        Desc("Band indices to select from (bands, rows, cols) array"),
    ] = (0, 1, 2)

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Select bands from a 3-D array.

        Parameters
        ----------
        source : np.ndarray
            Input array with shape ``(bands, rows, cols)``.
        **kwargs : Any
            Runtime parameter overrides.  Supports ``bands`` override.

        Returns
        -------
        np.ndarray
            Array with shape ``(len(bands), rows, cols)``.

        Raises
        ------
        ValueError
            If *source* is not 3-D.
        """
        params = self._resolve_params(kwargs)
        bands = params["bands"]
        if source.ndim != 3:
            raise ValueError(
                f"BandSelector requires a 3-D (bands, rows, cols) array, "
                f"got shape {source.shape}"
            )
        return source[list(bands), :, :]
