# -*- coding: utf-8 -*-
"""
karen.processors.polygonizer — Connected-component labeling and polygon extraction.

``MaskPolygonizer`` labels connected components in a binary mask, filters by
area, and returns the labeled array.  The standalone ``extract_polygons``
function converts a labeled array into shapely ``Polygon`` objects.

Dependencies
------------
scipy
shapely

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
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality as IM
from grdl.vocabulary import ProcessorCategory as PC
from scipy.ndimage import label as ndlabel
from shapely.geometry import MultiPoint, Polygon


@processor_tags(
    modalities=[IM.EO],
    category=PC.SEGMENTATION,
    description="Label connected components and filter by area",
)
@processor_version("1.0.0")
class MaskPolygonizer(ImageTransform):
    """Label connected components in a binary mask.

    Small components (fewer pixels than *min_area_px*) are removed.
    The output is a labeled integer array suitable for
    :func:`extract_polygons`.

    Parameters
    ----------
    min_area_px : int
        Minimum connected-component area in pixels.
    simplify_tolerance : float
        Simplification tolerance passed through to ``extract_polygons``.
        Not used directly by ``apply()`` but stored for downstream use.

    Examples
    --------
    >>> poly = MaskPolygonizer(min_area_px=25)
    >>> labeled = poly.apply(binary_mask)
    >>> polygons = extract_polygons(labeled)
    """

    min_area_px: Annotated[
        int,
        Range(min=1, max=10000),
        Desc("Minimum component area in pixels"),
    ] = 25
    simplify_tolerance: Annotated[
        float,
        Range(min=0.0, max=10.0),
        Desc("Polygon simplification tolerance"),
    ] = 1.0

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Label and filter connected components.

        Parameters
        ----------
        source : np.ndarray
            2-D binary mask (nonzero = foreground).
        **kwargs : Any
            Runtime parameter overrides.

        Returns
        -------
        np.ndarray
            Integer-labeled array.  Background is 0; each surviving
            component has a unique positive label.
        """
        params = self._resolve_params(kwargs)
        min_area = params["min_area_px"]

        binary = (source > 0).astype(np.int32)
        labeled, n_features = ndlabel(binary)

        # Remove small components.
        for i in range(1, n_features + 1):
            component = labeled == i
            if component.sum() < min_area:
                labeled[component] = 0

        # Re-label so IDs are contiguous.
        unique_labels = np.unique(labeled)
        unique_labels = unique_labels[unique_labels != 0]
        relabeled = np.zeros_like(labeled)
        for new_id, old_id in enumerate(unique_labels, start=1):
            relabeled[labeled == old_id] = new_id

        return relabeled


def extract_polygons(
    labeled: np.ndarray,
    simplify_tolerance: float = 1.0,
) -> list[Polygon]:
    """Convert labeled regions to shapely Polygon objects.

    For each unique label, pixel coordinates are collected and the convex
    hull is computed.  The result is optionally simplified.

    Parameters
    ----------
    labeled : np.ndarray
        Integer-labeled 2-D array (0 = background).
    simplify_tolerance : float
        Simplification tolerance in pixel units.

    Returns
    -------
    list[Polygon]
        One polygon per labeled region, in label order.
    """
    unique_labels = np.unique(labeled)
    unique_labels = unique_labels[unique_labels != 0]

    polygons: list[Polygon] = []
    for lbl in unique_labels:
        coords = np.argwhere(labeled == lbl)  # (N, 2) — row, col
        if len(coords) < 3:
            continue
        # Convert (row, col) to (x=col, y=row) for shapely.
        points = [(int(c), int(r)) for r, c in coords]
        hull = MultiPoint(points).convex_hull
        if isinstance(hull, Polygon):
            poly = hull.simplify(simplify_tolerance, preserve_topology=True)
            if not poly.is_empty:
                polygons.append(poly)

    return polygons
