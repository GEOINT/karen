# -*- coding: utf-8 -*-
"""
karen.persistence.ingest — DetectionSet ingestion into persistence layer.

Consumes stateless DetectionSets from GRDL Stage A and updates the
stateful building tracking database (Stage B). Handles spatial matching,
observation recording, change classification, and confidence updates.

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
import uuid
from typing import TYPE_CHECKING

from shapely import wkt
from shapely.geometry import Polygon

from karen.config import KarenConfig
from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.models import Building, ChangeEvent, Observation

if TYPE_CHECKING:
    from grdl.image_processing.detection import DetectionSet


class DetectionSetIngestor:
    """Ingests DetectionSets into the karen persistence layer.

    Parameters
    ----------
    config : KarenConfig
        Configuration with matching thresholds and scoring params.
    db : KarenDatabase
        Database handle for persistence.
    confidence : ConfidenceMatrix
        Confidence scoring engine.
    """

    def __init__(
        self,
        config: KarenConfig,
        db: KarenDatabase,
        confidence: ConfidenceMatrix,
    ) -> None:
        self._config = config
        self._db = db
        self._confidence = confidence

    def ingest(
        self,
        detection_set: DetectionSet,
        image_date: str,
        image_source: str,
    ) -> list[ChangeEvent]:
        """Ingest a DetectionSet and return new/updated change events.

        Parameters
        ----------
        detection_set : DetectionSet
            Collection of detections from GRDL Stage A.
        image_date : str
            ISO-8601 date of the source image.
        image_source : str
            Identifier for the image source/sensor.

        Returns
        -------
        list[ChangeEvent]
            Change events created or updated during ingestion.
        """
        buildings = self._db.get_all_buildings()
        matched_ids: set[str] = set()
        events: list[ChangeEvent] = []

        for detection in detection_set:
            if detection.confidence is not None and \
               detection.confidence < self._config.detection_confidence_floor:
                continue

            polygon = self._get_polygon(detection)
            if polygon is None:
                continue

            match = self._match_to_buildings(polygon, buildings)

            if match is not None:
                matched_ids.add(match.building_id)
                new_events = self._update_existing(
                    match, polygon, detection, image_date, image_source
                )
                events.extend(new_events)
            else:
                if polygon.area >= self._config.min_building_area_m2:
                    new_building = self._create_new(
                        polygon, detection, image_date, image_source
                    )
                    buildings.append(new_building)

        for b in buildings:
            if b.building_id not in matched_ids:
                self._record_miss_for_building(b)

        return events

    def _match_to_buildings(
        self, polygon: Polygon, buildings: list[Building]
    ) -> Building | None:
        """Find the best IoU match above threshold.

        Parameters
        ----------
        polygon : Polygon
            Detection polygon to match.
        buildings : list[Building]
            Existing buildings to match against.

        Returns
        -------
        Building or None
            Best matching building, or None if no match above threshold.
        """
        best_match: Building | None = None
        best_iou = 0.0

        for b in buildings:
            b_poly = wkt.loads(b.current_wkt)
            iou = self._compute_iou(polygon, b_poly)
            if iou >= self._config.iou_match_threshold and iou > best_iou:
                best_iou = iou
                best_match = b

        return best_match

    @staticmethod
    def _compute_iou(poly_a: Polygon, poly_b: Polygon) -> float:
        """Compute Intersection over Union for two polygons.

        Parameters
        ----------
        poly_a : Polygon
            First polygon.
        poly_b : Polygon
            Second polygon.

        Returns
        -------
        float
            IoU value in [0.0, 1.0].
        """
        if poly_a.is_empty or poly_b.is_empty:
            return 0.0
        intersection = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
        if union == 0.0:
            return 0.0
        return intersection / union

    def _get_polygon(self, detection: object) -> Polygon | None:
        """Extract a shapely Polygon from a Detection.

        Parameters
        ----------
        detection : Detection
            GRDL detection object.

        Returns
        -------
        Polygon or None
            Extracted polygon, or None if not available.
        """
        geom = getattr(detection, "geo_geometry", None)
        if geom is None:
            geom = getattr(detection, "pixel_geometry", None)
        if geom is None:
            return None
        if isinstance(geom, Polygon):
            return geom
        return None

    def _update_existing(
        self,
        building: Building,
        polygon: Polygon,
        detection: object,
        image_date: str,
        image_source: str,
    ) -> list[ChangeEvent]:
        """Update an existing building with a new detection.

        Returns any new change events created.
        """
        polygon_wkt = wkt.dumps(polygon)
        delta_area = polygon.area - wkt.loads(building.baseline_wkt).area
        change_type = self._confidence.classify_change(
            building.baseline_wkt, polygon_wkt
        )

        self._db.update_building(
            building.building_id,
            last_seen=image_date,
            current_wkt=polygon_wkt,
        )

        confidence_val = getattr(detection, "confidence", 0.0) or 0.0
        raw_geojson = None
        if hasattr(detection, "to_geojson_feature"):
            try:
                raw_geojson = json.dumps(detection.to_geojson_feature())
            except Exception:
                pass

        obs = Observation(
            observation_id=str(uuid.uuid4()),
            building_id=building.building_id,
            image_date=image_date,
            image_source=image_source,
            footprint_wkt=polygon_wkt,
            confidence=confidence_val,
            delta_area_m2=delta_area,
            delta_type=change_type,
            raw_geojson=raw_geojson,
        )
        self._db.insert_observation(obs)

        pending = self._db.get_pending_events(building.building_id)
        matching_pending = [
            e for e in pending if e.event_type == change_type
        ]
        if not matching_pending:
            evt = ChangeEvent(
                event_id=str(uuid.uuid4()),
                building_id=building.building_id,
                event_type=change_type,
                detected_date=image_date,
                confirmed_date=None,
                confidence=confidence_val,
                status="pending",
                delta_wkt=wkt.dumps(polygon.difference(
                    wkt.loads(building.baseline_wkt)
                )),
                description=f"{change_type}: delta_area={delta_area:.2f} m^2",
            )
            self._db.insert_change_event(evt)

        self._confidence.record_hit(
            building.building_id, change_type, abs(delta_area)
        )

        return self._db.get_pending_events(building.building_id)

    def _create_new(
        self,
        polygon: Polygon,
        detection: object,
        image_date: str,
        image_source: str,
    ) -> Building:
        """Create a new building and observation from a detection."""
        polygon_wkt = wkt.dumps(polygon)
        centroid = polygon.centroid
        building_id = str(uuid.uuid4())
        confidence_val = getattr(detection, "confidence", 0.0) or 0.0

        building = Building(
            building_id=building_id,
            first_seen=image_date,
            last_seen=image_date,
            baseline_wkt=polygon_wkt,
            current_wkt=polygon_wkt,
            status="active",
            centroid_lon=centroid.x,
            centroid_lat=centroid.y,
        )
        self._db.insert_building(building)

        obs = Observation(
            observation_id=str(uuid.uuid4()),
            building_id=building_id,
            image_date=image_date,
            image_source=image_source,
            footprint_wkt=polygon_wkt,
            confidence=confidence_val,
            delta_area_m2=None,
            delta_type=None,
            raw_geojson=None,
        )
        self._db.insert_observation(obs)

        return building

    def _record_miss_for_building(self, building: Building) -> None:
        """Record a miss on all active confidence metrics for a building."""
        metrics = self._confidence.get_status(building.building_id)
        for metric_name in metrics:
            self._confidence.record_miss(building.building_id, metric_name)
