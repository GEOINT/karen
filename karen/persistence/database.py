# -*- coding: utf-8 -*-
"""
karen.persistence.database — SQLite persistence layer for karen.

Provides the ``KarenDatabase`` class that wraps all CRUD operations
for buildings, observations, confidence records, and change events.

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

import sqlite3
from typing import Any

from karen.config import KarenConfig
from karen.persistence.models import (
    Building,
    ChangeEvent,
    ConfidenceRecord,
    Observation,
)
from karen.persistence.schema import initialize_database


class KarenDatabase:
    """SQLite-backed persistence for karen building change detection.

    Parameters
    ----------
    config : KarenConfig
        Configuration holding the database path and thresholds.
    """

    def __init__(self, config: KarenConfig) -> None:
        initialize_database(config.database_path)
        self._conn = sqlite3.connect(str(config.database_path))
        self._conn.execute("PRAGMA foreign_keys = ON;")

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> KarenDatabase:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Buildings
    # ------------------------------------------------------------------

    def insert_building(self, b: Building) -> None:
        """Insert a new building record.

        Parameters
        ----------
        b : Building
            Building dataclass to persist.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO buildings "
                "(building_id, first_seen, last_seen, baseline_wkt, "
                "current_wkt, status, centroid_lon, centroid_lat) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    b.building_id, b.first_seen, b.last_seen,
                    b.baseline_wkt, b.current_wkt, b.status,
                    b.centroid_lon, b.centroid_lat,
                ),
            )

    def get_building(self, building_id: str) -> Building | None:
        """Retrieve a building by its ID.

        Parameters
        ----------
        building_id : str
            UUID of the building.

        Returns
        -------
        Building or None
            The building record, or None if not found.
        """
        cursor = self._conn.execute(
            "SELECT building_id, first_seen, last_seen, baseline_wkt, "
            "current_wkt, status, centroid_lon, centroid_lat "
            "FROM buildings WHERE building_id = ?",
            (building_id,),
        )
        row = cursor.fetchone()
        return Building(*row) if row else None

    def get_all_buildings(self) -> list[Building]:
        """Retrieve all building records.

        Returns
        -------
        list[Building]
            All buildings in the database.
        """
        cursor = self._conn.execute(
            "SELECT building_id, first_seen, last_seen, baseline_wkt, "
            "current_wkt, status, centroid_lon, centroid_lat "
            "FROM buildings"
        )
        return [Building(*row) for row in cursor.fetchall()]

    def find_buildings_near(
        self, lon: float, lat: float, radius_deg: float
    ) -> list[Building]:
        """Find buildings within a bounding-box of the given point.

        Parameters
        ----------
        lon : float
            Longitude of the search center.
        lat : float
            Latitude of the search center.
        radius_deg : float
            Half-width of the bounding box in degrees.

        Returns
        -------
        list[Building]
            Buildings whose centroid falls within the box.
        """
        cursor = self._conn.execute(
            "SELECT building_id, first_seen, last_seen, baseline_wkt, "
            "current_wkt, status, centroid_lon, centroid_lat "
            "FROM buildings "
            "WHERE centroid_lon BETWEEN ? AND ? "
            "AND centroid_lat BETWEEN ? AND ?",
            (lon - radius_deg, lon + radius_deg,
             lat - radius_deg, lat + radius_deg),
        )
        return [Building(*row) for row in cursor.fetchall()]

    def update_building(self, building_id: str, **fields: Any) -> None:
        """Update specific fields on an existing building.

        Parameters
        ----------
        building_id : str
            UUID of the building to update.
        **fields
            Keyword arguments mapping column names to new values.
            Supported: last_seen, current_wkt, status.
        """
        allowed = {"last_seen", "current_wkt", "status"}
        to_set = {k: v for k, v in fields.items() if k in allowed}
        if not to_set:
            return
        set_clause = ", ".join(f"{k} = ?" for k in to_set)
        values = list(to_set.values()) + [building_id]
        with self._conn:
            self._conn.execute(
                f"UPDATE buildings SET {set_clause} "  # noqa: S608
                "WHERE building_id = ?",
                values,
            )

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def insert_observation(self, obs: Observation) -> None:
        """Insert a new observation record.

        Parameters
        ----------
        obs : Observation
            Observation dataclass to persist.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO observations "
                "(observation_id, building_id, image_date, image_source, "
                "footprint_wkt, confidence, delta_area_m2, delta_type, "
                "raw_geojson) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    obs.observation_id, obs.building_id, obs.image_date,
                    obs.image_source, obs.footprint_wkt, obs.confidence,
                    obs.delta_area_m2, obs.delta_type, obs.raw_geojson,
                ),
            )

    def get_observations(self, building_id: str) -> list[Observation]:
        """Retrieve all observations for a building.

        Parameters
        ----------
        building_id : str
            UUID of the building.

        Returns
        -------
        list[Observation]
            All observations linked to the building.
        """
        cursor = self._conn.execute(
            "SELECT observation_id, building_id, image_date, "
            "image_source, footprint_wkt, confidence, delta_area_m2, "
            "delta_type, raw_geojson "
            "FROM observations WHERE building_id = ?",
            (building_id,),
        )
        return [Observation(*row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Confidence matrix
    # ------------------------------------------------------------------

    def upsert_confidence(self, rec: ConfidenceRecord) -> None:
        """Insert or replace a confidence record.

        Parameters
        ----------
        rec : ConfidenceRecord
            Confidence record to upsert.
        """
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO confidence_matrix "
                "(building_id, metric_name, score, consecutive_hits, "
                "consecutive_misses, last_updated) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rec.building_id, rec.metric_name, rec.score,
                    rec.consecutive_hits, rec.consecutive_misses,
                    rec.last_updated,
                ),
            )

    def get_confidence(
        self, building_id: str, metric_name: str
    ) -> ConfidenceRecord | None:
        """Retrieve a single confidence record.

        Parameters
        ----------
        building_id : str
            UUID of the building.
        metric_name : str
            Name of the metric.

        Returns
        -------
        ConfidenceRecord or None
            The record, or None if not found.
        """
        cursor = self._conn.execute(
            "SELECT building_id, metric_name, score, "
            "consecutive_hits, consecutive_misses, last_updated "
            "FROM confidence_matrix "
            "WHERE building_id = ? AND metric_name = ?",
            (building_id, metric_name),
        )
        row = cursor.fetchone()
        return ConfidenceRecord(*row) if row else None

    def get_all_confidence(
        self, building_id: str
    ) -> list[ConfidenceRecord]:
        """Retrieve all confidence records for a building.

        Parameters
        ----------
        building_id : str
            UUID of the building.

        Returns
        -------
        list[ConfidenceRecord]
            All confidence metric records for the building.
        """
        cursor = self._conn.execute(
            "SELECT building_id, metric_name, score, "
            "consecutive_hits, consecutive_misses, last_updated "
            "FROM confidence_matrix WHERE building_id = ?",
            (building_id,),
        )
        return [ConfidenceRecord(*row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Change events
    # ------------------------------------------------------------------

    def insert_change_event(self, evt: ChangeEvent) -> None:
        """Insert a new change event record.

        Parameters
        ----------
        evt : ChangeEvent
            Change event dataclass to persist.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO change_events "
                "(event_id, building_id, event_type, detected_date, "
                "confirmed_date, confidence, status, delta_wkt, "
                "description) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    evt.event_id, evt.building_id, evt.event_type,
                    evt.detected_date, evt.confirmed_date,
                    evt.confidence, evt.status, evt.delta_wkt,
                    evt.description,
                ),
            )

    def get_pending_events(
        self, building_id: str
    ) -> list[ChangeEvent]:
        """Retrieve all pending change events for a building.

        Parameters
        ----------
        building_id : str
            UUID of the building.

        Returns
        -------
        list[ChangeEvent]
            Pending change events for the building.
        """
        cursor = self._conn.execute(
            "SELECT event_id, building_id, event_type, detected_date, "
            "confirmed_date, confidence, status, delta_wkt, description "
            "FROM change_events "
            "WHERE building_id = ? AND status = 'pending'",
            (building_id,),
        )
        return [ChangeEvent(*row) for row in cursor.fetchall()]

    def update_event_status(
        self,
        event_id: str,
        status: str,
        confirmed_date: str | None = None,
    ) -> None:
        """Update the status of a change event.

        Parameters
        ----------
        event_id : str
            UUID of the change event.
        status : str
            New status ('confirmed', 'decayed', 'dismissed').
        confirmed_date : str or None
            ISO-8601 confirmation date, if promoting to confirmed.
        """
        with self._conn:
            self._conn.execute(
                "UPDATE change_events "
                "SET status = ?, confirmed_date = ? "
                "WHERE event_id = ?",
                (status, confirmed_date, event_id),
            )
