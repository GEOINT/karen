# -*- coding: utf-8 -*-
"""
karen.utils.geojson_io — GeoJSON serialization for DetectionSets.

Provides round-trip serialization of GRDL ``DetectionSet`` objects to and
from GeoJSON FeatureCollection files.  Handles both pixel-only and
geo-registered detection sets by preserving both coordinate spaces.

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

import json
from pathlib import Path
from typing import Any

from grdl.image_processing.detection import Detection, DetectionSet
from shapely.geometry import mapping as geom_mapping
from shapely.geometry import shape as geom_shape


def save_detection_set(detection_set: DetectionSet, path: Path) -> None:
    """Serialize a DetectionSet to a GeoJSON FeatureCollection file.

    The ``geometry`` field of each Feature holds the pixel-space geometry.
    If the detection also carries a geo-registered geometry it is stored
    in the ``_geo_geometry`` property so that the round-trip is lossless.

    Parameters
    ----------
    detection_set : DetectionSet
        Detection collection to serialize.
    path : Path
        Output file path (parent directories are created automatically).
    """
    features: list[dict[str, Any]] = []
    for det in detection_set:
        props = dict(det.properties)
        if det.confidence is not None:
            props["confidence"] = det.confidence
        if det.geo_geometry is not None:
            props["_geo_geometry"] = geom_mapping(det.geo_geometry)

        features.append({
            "type": "Feature",
            "geometry": geom_mapping(det.pixel_geometry),
            "properties": props,
        })

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "detector_name": detection_set.detector_name,
            "detector_version": detection_set.detector_version,
            "output_fields": list(detection_set.output_fields),
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2), encoding="utf-8")


def load_detection_set(path: Path) -> DetectionSet:
    """Deserialize a GeoJSON FeatureCollection file to a DetectionSet.

    Reconstructs ``Detection`` objects with pixel and (optionally) geo
    geometries from the GeoJSON produced by :func:`save_detection_set`.

    Parameters
    ----------
    path : Path
        Input GeoJSON file path.

    Returns
    -------
    DetectionSet
        Reconstructed detection collection.
    """
    data = json.loads(path.read_text(encoding="utf-8"))

    fc_props = data.get("properties", {})
    detector_name = fc_props.get("detector_name", "")
    detector_version = fc_props.get("detector_version", "")
    output_fields = tuple(fc_props.get("output_fields", ()))

    detections: list[Detection] = []
    for feature in data.get("features", []):
        pixel_geometry = geom_shape(feature["geometry"])
        props: dict[str, Any] = dict(feature.get("properties", {}))

        confidence = props.pop("confidence", None)

        geo_geom_dict = props.pop("_geo_geometry", None)
        geo_geometry = geom_shape(geo_geom_dict) if geo_geom_dict else None

        detections.append(Detection(
            pixel_geometry=pixel_geometry,
            properties=props,
            confidence=confidence,
            geo_geometry=geo_geometry,
        ))

    return DetectionSet(
        detections=detections,
        detector_name=detector_name,
        detector_version=detector_version,
        output_fields=output_fields,
    )
