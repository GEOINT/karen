# -*- coding: utf-8 -*-
"""
karen.detectors.base — Abstract base class for SpaceNet building detectors.

Encapsulates the common PyTorch inference pipeline: lazy model loading,
preprocessing (normalization, transpose), tiled inference with overlap
averaging, connected-component postprocessing, polygonization, and
optional geo-registration.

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
import structlog
import torch
import torch.nn as nn
from grdl.data_prep.tiler import Tiler
from grdl.image_processing.detection.base import ImageDetector
from grdl.image_processing.detection.fields import Fields
from grdl.image_processing.detection.models import Detection, DetectionSet
from grdl.image_processing.params import Desc, Range
from scipy.ndimage import label as ndimage_label
from shapely.geometry import Polygon

from karen.config import KarenConfig
from karen.models.registry import ModelRegistry

if TYPE_CHECKING:
    from grdl.geolocation.base import Geolocation

log = structlog.get_logger()


class SpaceNetDetectorBase(ImageDetector):
    """Abstract base for SpaceNet model-backed building detectors.

    Handles lazy model loading, preprocessing, tiled inference, and
    postprocessing. Concrete subclasses set ``_out_channels`` and
    implement ``detect()`` and ``output_fields``.

    Parameters
    ----------
    config : KarenConfig
        Pipeline configuration (tile size, batch size, weights dir).
    model_name : str
        Model identifier for ``ModelRegistry.load()``.
    metadata : dict or None
        Reader metadata dict injected by grdl-runtime (sun position,
        image datetime, sensor info, etc.). ``None`` if not provided.
    confidence_threshold : float
        Minimum sigmoid probability to retain a detection.
    min_area_pixels : int
        Minimum polygon area in pixels to retain.
    """

    #: Number of output channels produced by the model. Set by subclasses.
    _out_channels: int = 1

    # Annotated tunable parameters for GRDL introspection.
    confidence_threshold: Annotated[
        float, Range(min=0.0, max=1.0),
        Desc('Minimum sigmoid probability to retain a detection'),
    ] = 0.5
    min_area_pixels: Annotated[
        int, Range(min=1, max=100000),
        Desc('Minimum polygon area in pixels to retain'),
    ] = 25

    def __init__(
        self,
        config: KarenConfig,
        model_name: str,
        *,
        metadata: dict | None = None,
        confidence_threshold: float = 0.5,
        min_area_pixels: int = 25,
    ) -> None:
        self._config = config
        self._model_name = model_name
        self._metadata = metadata
        self.confidence_threshold = confidence_threshold
        self.min_area_pixels = min_area_pixels
        self._model: nn.Module | None = None
        self._registry = ModelRegistry(config)

    # ------------------------------------------------------------------
    # Device management
    # ------------------------------------------------------------------

    @property
    def _device(self) -> torch.device:
        """Return the best available compute device."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> nn.Module:
        """Lazy-load the model on first call, move to device, eval mode.

        Returns
        -------
        nn.Module
            The loaded model ready for inference.
        """
        if self._model is None:
            log.info(
                "loading_detector_model",
                model_name=self._model_name,
                device=str(self._device),
            )
            self._model = self._registry.load(self._model_name)
            self._model.to(self._device)
            self._model.eval()
        return self._model

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, source: np.ndarray, in_channels: int) -> torch.Tensor:
        """Convert HWC uint8/float image to CHW float32 tensor in [0, 1].

        Parameters
        ----------
        source : np.ndarray
            Input image of shape ``(H, W)`` or ``(H, W, C)``.
        in_channels : int
            Expected number of input channels.

        Returns
        -------
        torch.Tensor
            Float32 tensor of shape ``(C, H, W)`` with values in [0, 1].

        Raises
        ------
        ValueError
            If the channel count does not match ``in_channels``.
        """
        if source.ndim == 2:
            source = np.expand_dims(source, axis=-1)

        # Safety net: broadcast 1-band grayscale to N channels
        if source.shape[2] == 1 and in_channels > 1:
            log.warning(
                "channel_coercion",
                actual=1,
                expected=in_channels,
                action="broadcast_grayscale",
            )
            source = np.repeat(source, in_channels, axis=2)

        if source.shape[2] != in_channels:
            msg = (
                f"Expected {in_channels} channels, "
                f"got {source.shape[2]}"
            )
            raise ValueError(msg)

        arr = source.astype(np.float32)
        if source.dtype == np.uint8 or arr.max() > 1.0:
            arr = arr / 255.0

        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(arr).float()

    # ------------------------------------------------------------------
    # Tiled inference
    # ------------------------------------------------------------------

    def _tile_inference(self, tensor: torch.Tensor) -> torch.Tensor:
        """Run tiled inference with overlap averaging.

        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor of shape ``(C, H, W)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(_out_channels, H, W)``.
        """
        C, H, W = tensor.shape
        tile_size = self._config.inference_tile_size
        batch_size = self._config.inference_batch_size
        overlap = tile_size // 8
        stride = max(1, tile_size - overlap)
        model = self._ensure_model_loaded()

        # Pad small images to at least tile_size
        pad_h = max(0, tile_size - H)
        pad_w = max(0, tile_size - W)
        if pad_h > 0 or pad_w > 0:
            tensor = torch.nn.functional.pad(
                tensor.unsqueeze(0), (0, pad_w, 0, pad_h)
            ).squeeze(0)

        _, H_pad, W_pad = tensor.shape

        tiler = Tiler(
            nrows=H_pad, ncols=W_pad, tile_size=tile_size, stride=stride,
        )
        regions = tiler.tile_positions()

        accumulator = torch.zeros(
            (self._out_channels, H_pad, W_pad), dtype=torch.float32,
        )
        weight_map = torch.zeros(
            (1, H_pad, W_pad), dtype=torch.float32,
        )

        for batch_start in range(0, len(regions), batch_size):
            batch_regions = regions[batch_start:batch_start + batch_size]
            tiles = []
            for r in batch_regions:
                tile = tensor[
                    :, r.row_start:r.row_end, r.col_start:r.col_end
                ]
                tiles.append(tile)

            batch_tensor = torch.stack(tiles).to(self._device)

            with torch.no_grad():
                preds = model(batch_tensor)
            preds = preds.cpu()

            for i, r in enumerate(batch_regions):
                accumulator[
                    :, r.row_start:r.row_end, r.col_start:r.col_end
                ] += preds[i]
                weight_map[
                    :, r.row_start:r.row_end, r.col_start:r.col_end
                ] += 1.0

        weight_map = torch.clamp(weight_map, min=1.0)
        result = accumulator / weight_map

        # Remove padding
        return result[:, :H, :W]

    # ------------------------------------------------------------------
    # Postprocessing
    # ------------------------------------------------------------------

    def _postprocess_mask(
        self, mask: np.ndarray, threshold: float,
    ) -> list[tuple[Polygon, float]]:
        """Convert a probability mask to polygons with confidence scores.

        Parameters
        ----------
        mask : np.ndarray
            2-D probability mask of shape ``(H, W)``, values in [0, 1].
        threshold : float
            Binary threshold for component detection.

        Returns
        -------
        list[tuple[Polygon, float]]
            List of ``(polygon, mean_confidence)`` tuples. Polygons use
            the shapely ``(x=col, y=row)`` convention.
        """
        binary = (mask >= threshold).astype(np.uint8)
        labels, num_features = ndimage_label(binary)

        results: list[tuple[Polygon, float]] = []
        for label_id in range(1, num_features + 1):
            component_mask = labels == label_id
            area_pixels = int(component_mask.sum())
            if area_pixels < self.min_area_pixels:
                continue

            mean_conf = float(mask[component_mask].mean())
            poly = self._mask_to_polygon(component_mask)
            if poly is not None and poly.is_valid and not poly.is_empty:
                results.append((poly, mean_conf))

        return results

    @staticmethod
    def _mask_to_polygon(component_mask: np.ndarray) -> Polygon | None:
        """Convert a binary component mask to a shapely Polygon.

        Uses pixel-center coordinates in ``(x=col, y=row)`` convention.
        Each True pixel is expanded to a unit square and the union is
        taken, preserving concavities. For large components, falls back
        to convex hull for performance.

        Parameters
        ----------
        component_mask : np.ndarray
            Boolean 2-D mask for a single connected component.

        Returns
        -------
        Polygon or None
            The component boundary as a polygon.
        """
        from shapely.geometry import MultiPoint
        from shapely.geometry import box as shapely_box
        from shapely.ops import unary_union

        rows, cols = np.where(component_mask)
        if len(rows) == 0:
            return None

        n_pixels = len(rows)
        if n_pixels > 2000:
            # For large components, use convex hull of pixel centers
            points = MultiPoint(list(zip(cols.tolist(), rows.tolist(), strict=True)))
            hull = points.convex_hull
            if hull.geom_type == "Polygon":
                return hull
            return None

        # For smaller components, build precise polygon from pixel squares
        boxes = [
            shapely_box(c, r, c + 1, r + 1)
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
        ]
        poly = unary_union(boxes)
        if poly.geom_type == "MultiPolygon":
            # Take the largest polygon
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type == "Polygon":
            return poly
        return None

    # ------------------------------------------------------------------
    # Detection set construction
    # ------------------------------------------------------------------

    def _build_detection_set(
        self,
        polygons_and_scores: list[tuple[Polygon, float]],
        geolocation: Geolocation | None,
        extra_properties: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> DetectionSet:
        """Build a DetectionSet from polygon/confidence pairs.

        Parameters
        ----------
        polygons_and_scores : list[tuple[Polygon, float]]
            Detected polygons with confidence scores.
        geolocation : Geolocation or None
            For geo-registering pixel polygons to geographic coordinates.
        extra_properties : dict or None
            Additional properties to merge into each detection.
        **kwargs
            Runtime keyword arguments (for ``_resolve_params``).

        Returns
        -------
        DetectionSet
            Complete detection set with populated properties.
        """
        threshold = kwargs.get(
            "confidence_threshold", self.confidence_threshold,
        )

        detections: list[Detection] = []
        for poly, confidence in polygons_and_scores:
            if confidence < threshold:
                continue

            properties: dict[str, Any] = {
                Fields.identity.LABEL: "building",
                Fields.identity.LABEL_CONFIDENCE: confidence,
                Fields.identity.MODEL_NAME: self._model_name,
                Fields.identity.MODEL_VERSION: getattr(
                    type(self), "__processor_version__", "unknown"
                ),
                Fields.physical.AREA: poly.area,
                Fields.physical.PERIMETER: poly.length,
            }

            if extra_properties:
                properties.update(extra_properties)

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

    # ------------------------------------------------------------------
    # Geo-registration
    # ------------------------------------------------------------------

    def _geo_register_polygon(
        self, pixel_poly: Polygon, geolocation: Geolocation,
    ) -> Polygon | None:
        """Convert a pixel-space polygon to geographic coordinates.

        Parameters
        ----------
        pixel_poly : Polygon
            Polygon in ``(x=col, y=row)`` pixel space.
        geolocation : Geolocation
            Coordinate transformer.

        Returns
        -------
        Polygon or None
            Geographic polygon in ``(x=lon, y=lat)`` WGS84, or None
            on failure.
        """
        try:
            coords = np.array(pixel_poly.exterior.coords)
            cols = coords[:, 0]
            rows = coords[:, 1]
            lats, lons, _ = geolocation.image_to_latlon(rows, cols)
            geo_coords = list(zip(
                np.asarray(lons).tolist(), np.asarray(lats).tolist(),
                strict=True,
            ))
            return Polygon(geo_coords)
        except Exception:
            log.debug(
                "geo_registration_failed",
                model=self._model_name,
                exc_info=True,
            )
            return None
