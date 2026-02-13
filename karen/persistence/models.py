# -*- coding: utf-8 -*-
"""
karen.persistence.models — Frozen dataclasses for persistence records.

Immutable data models representing buildings, observations, confidence
scores, and change events stored in the SQLite database.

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

from dataclasses import dataclass


@dataclass(frozen=True)
class Building:
    """A tracked building entity with baseline and current footprint.

    Parameters
    ----------
    building_id : str
        Persistent UUID for this building.
    first_seen : str
        ISO-8601 date when the building was first detected.
    last_seen : str
        ISO-8601 date of the most recent observation.
    baseline_wkt : str
        WKT representation of the original baseline footprint.
    current_wkt : str
        WKT representation of the most recent observed footprint.
    status : str
        Lifecycle status: 'active', 'demolished', etc.
    centroid_lon : float
        Longitude of the building centroid (WGS84).
    centroid_lat : float
        Latitude of the building centroid (WGS84).
    """

    building_id: str
    first_seen: str
    last_seen: str
    baseline_wkt: str
    current_wkt: str
    status: str
    centroid_lon: float
    centroid_lat: float


@dataclass(frozen=True)
class Observation:
    """A single detection of a building in one image capture.

    Parameters
    ----------
    observation_id : str
        Unique identifier for this observation.
    building_id : str
        Foreign key to the associated building.
    image_date : str
        ISO-8601 date of the source image.
    image_source : str or None
        Identifier for the image source/sensor.
    footprint_wkt : str
        WKT representation of the detected footprint.
    confidence : float
        Model confidence score for this detection.
    delta_area_m2 : float or None
        Change in area from the baseline footprint (m^2).
    delta_type : str or None
        Classification of the change type.
    raw_geojson : str or None
        Original GeoJSON feature string, if available.
    """

    observation_id: str
    building_id: str
    image_date: str
    image_source: str | None
    footprint_wkt: str
    confidence: float
    delta_area_m2: float | None
    delta_type: str | None
    raw_geojson: str | None


@dataclass(frozen=True)
class ChangeEvent:
    """A detected change progressing through confirmation lifecycle.

    Parameters
    ----------
    event_id : str
        Unique identifier for this change event.
    building_id : str
        Foreign key to the associated building.
    event_type : str
        Type of change: 'perimeter_addition', 'perimeter_removal',
        or 'roof_modification'.
    detected_date : str
        ISO-8601 date when the change was first detected.
    confirmed_date : str or None
        ISO-8601 date when the change was confirmed, if applicable.
    confidence : float
        Current confidence score for this change event.
    status : str
        Lifecycle status: 'pending', 'confirmed', or 'decayed'.
    delta_wkt : str or None
        WKT of the geometry difference, if applicable.
    description : str or None
        Human-readable description of the change.
    """

    event_id: str
    building_id: str
    event_type: str
    detected_date: str
    confirmed_date: str | None
    confidence: float
    status: str
    delta_wkt: str | None
    description: str | None


@dataclass(frozen=True)
class ConfidenceRecord:
    """Per-building, per-metric running confidence score.

    Parameters
    ----------
    building_id : str
        Foreign key to the associated building.
    metric_name : str
        Name of the confidence metric (e.g. 'perimeter_addition').
    score : float
        Current confidence score in [0.0, 1.0].
    consecutive_hits : int
        Number of consecutive detections confirming this metric.
    consecutive_misses : int
        Number of consecutive passes without detection.
    last_updated : str
        ISO-8601 timestamp of the last update.
    """

    building_id: str
    metric_name: str
    score: float
    consecutive_hits: int
    consecutive_misses: int
    last_updated: str
