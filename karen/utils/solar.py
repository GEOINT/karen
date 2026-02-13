# -*- coding: utf-8 -*-
"""
karen.utils.solar — Sun position computation from image metadata.

Extracts or computes solar azimuth and elevation for shadow analysis.
Supports direct metadata values or pysolar-based computation from
image datetime and geographic coordinates.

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

from datetime import UTC, datetime


def compute_sun_position(metadata: dict) -> tuple[float, float]:
    """Compute sun azimuth and elevation from image metadata.

    Checks for direct ``sun_azimuth`` / ``sun_elevation`` keys first.
    Falls back to pysolar computation using ``image_datetime``,
    ``center_lat``, and ``center_lon``.

    Parameters
    ----------
    metadata : dict
        Image metadata dictionary. Must contain either:
        - ``sun_azimuth`` and ``sun_elevation`` (degrees), or
        - ``image_datetime`` (ISO 8601 string), ``center_lat``,
          and ``center_lon`` (decimal degrees).

    Returns
    -------
    tuple[float, float]
        ``(azimuth_deg, elevation_deg)`` where azimuth is measured
        clockwise from north and elevation is angle above horizon.

    Raises
    ------
    ValueError
        If required metadata keys are missing.
    """
    if "sun_azimuth" in metadata and "sun_elevation" in metadata:
        return float(metadata["sun_azimuth"]), float(metadata["sun_elevation"])

    required = ("image_datetime", "center_lat", "center_lon")
    missing = [k for k in required if k not in metadata]
    if missing:
        raise ValueError(
            f"Metadata missing required keys for sun position: {missing}. "
            "Provide either sun_azimuth/sun_elevation or "
            "image_datetime/center_lat/center_lon."
        )

    from pysolar.solar import get_altitude, get_azimuth

    dt_str = metadata["image_datetime"]
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)

    lat = float(metadata["center_lat"])
    lon = float(metadata["center_lon"])

    elevation = get_altitude(lat, lon, dt)
    azimuth = get_azimuth(lat, lon, dt)

    return float(azimuth), float(elevation)
