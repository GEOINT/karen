# -*- coding: utf-8 -*-
"""
karen.processors.morphological — Morphological cleanup for binary masks.

Wraps grdl-imagej ``MorphologicalFilter`` to perform opening (noise removal)
or closing (hole filling) on binary detection masks.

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
from grdl_imagej import MorphologicalFilter

# Map friendly names to grdl-imagej operation names.
_OP_MAP = {
    "opening": "open",
    "closing": "close",
}


@processor_tags(
    modalities=[IM.EO, IM.SAR],
    category=PC.FILTERS,
    description="Morphological opening/closing for binary mask cleanup",
)
@processor_version("1.0.0")
class MorphologicalCleanup(ImageTransform):
    """Apply morphological opening or closing to a binary mask.

    Opening (erode then dilate) removes small noise blobs.
    Closing (dilate then erode) fills small holes.

    Parameters
    ----------
    operation : str
        ``'opening'`` or ``'closing'``.
    kernel_size : int
        Side length of the structuring element in pixels (must be odd).

    Examples
    --------
    >>> cleanup = MorphologicalCleanup(operation='opening', kernel_size=3)
    >>> clean_mask = cleanup.apply(noisy_binary)
    """

    operation: Annotated[
        str,
        Options("opening", "closing"),
        Desc("Morphological operation"),
    ] = "opening"
    kernel_size: Annotated[
        int,
        Range(min=1, max=15),
        Desc("Structuring element side length in pixels"),
    ] = 3

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply morphological cleanup.

        Parameters
        ----------
        source : np.ndarray
            2-D binary mask (values 0 or 1).
        **kwargs : Any
            Runtime parameter overrides.

        Returns
        -------
        np.ndarray
            Cleaned binary mask, dtype float64, same shape as *source*.
        """
        params = self._resolve_params(kwargs)
        operation = params["operation"]
        kernel_size = params["kernel_size"]

        ij_op = _OP_MAP[operation]
        radius = max(1, kernel_size // 2)

        morph = MorphologicalFilter(operation=ij_op, radius=radius)
        return morph.apply(source.astype(np.float64))
