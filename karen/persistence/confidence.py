# -*- coding: utf-8 -*-
"""
karen.persistence.confidence — Confidence scoring with decay and confirmation.

Manages per-building, per-metric running confidence scores. Tracks
consecutive hits/misses and promotes or demotes change events when
thresholds are reached.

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

from shapely import wkt

from karen.config import KarenConfig
from karen.persistence.database import KarenDatabase
from karen.persistence.models import ConfidenceRecord


class ConfidenceMatrix:
    """Per-building, per-metric confidence tracker.

    Parameters
    ----------
    config : KarenConfig
        Configuration with scoring thresholds.
    db : KarenDatabase
        Database handle for persistence.
    """

    def __init__(self, config: KarenConfig, db: KarenDatabase) -> None:
        self._config = config
        self._db = db

    def record_hit(
        self,
        building_id: str,
        metric_name: str,
        delta_area: float,
    ) -> ConfidenceRecord:
        """Record a detection hit for a building metric.

        Increments consecutive hits, resets misses, and increases the
        score. If the confirmation threshold is reached, promotes any
        pending change event of the matching type to 'confirmed'.

        Parameters
        ----------
        building_id : str
            UUID of the building.
        metric_name : str
            Confidence metric name (e.g. 'perimeter_addition').
        delta_area : float
            Absolute area change in m^2 for this detection.

        Returns
        -------
        ConfidenceRecord
            Updated confidence record after the hit.
        """
        now = datetime.now(UTC).isoformat()
        existing = self._db.get_confidence(building_id, metric_name)

        if existing:
            new_hits = existing.consecutive_hits + 1
            new_score = min(1.0, existing.score + self._config.hit_increment)
        else:
            new_hits = 1
            new_score = min(1.0, self._config.hit_increment)

        rec = ConfidenceRecord(
            building_id=building_id,
            metric_name=metric_name,
            score=new_score,
            consecutive_hits=new_hits,
            consecutive_misses=0,
            last_updated=now,
        )
        self._db.upsert_confidence(rec)

        if new_hits >= self._config.confirmation_threshold:
            self._promote_events(building_id, metric_name, now)

        return rec

    def record_miss(
        self, building_id: str, metric_name: str
    ) -> ConfidenceRecord:
        """Record a detection miss for a building metric.

        Increments consecutive misses, resets hits, and applies
        multiplicative decay. If the decay threshold is reached,
        demotes pending change events to 'decayed'.

        Parameters
        ----------
        building_id : str
            UUID of the building.
        metric_name : str
            Confidence metric name.

        Returns
        -------
        ConfidenceRecord
            Updated confidence record after the miss.
        """
        now = datetime.now(UTC).isoformat()
        existing = self._db.get_confidence(building_id, metric_name)

        if existing:
            new_misses = existing.consecutive_misses + 1
            new_score = max(0.0, existing.score * self._config.decay_factor)
        else:
            new_misses = 1
            new_score = 0.0

        rec = ConfidenceRecord(
            building_id=building_id,
            metric_name=metric_name,
            score=new_score,
            consecutive_hits=0,
            consecutive_misses=new_misses,
            last_updated=now,
        )
        self._db.upsert_confidence(rec)

        if new_misses >= self._config.decay_threshold:
            self._demote_events(building_id, metric_name, now)

        return rec

    def classify_change(
        self, baseline_wkt: str, current_wkt: str
    ) -> str:
        """Classify the type of change between two polygons.

        Parameters
        ----------
        baseline_wkt : str
            WKT of the baseline footprint.
        current_wkt : str
            WKT of the current observed footprint.

        Returns
        -------
        str
            One of 'perimeter_addition', 'perimeter_removal', or
            'roof_modification'.
        """
        baseline = wkt.loads(baseline_wkt)
        current = wkt.loads(current_wkt)

        expansion = current.difference(baseline)
        shrinkage = baseline.difference(current)

        expansion_area = expansion.area if not expansion.is_empty else 0.0
        shrinkage_area = shrinkage.area if not shrinkage.is_empty else 0.0

        if expansion_area > shrinkage_area:
            return "perimeter_addition"
        elif shrinkage_area > expansion_area:
            return "perimeter_removal"
        else:
            return "roof_modification"

    def get_status(
        self, building_id: str
    ) -> dict[str, ConfidenceRecord]:
        """Get all confidence metrics for a building.

        Parameters
        ----------
        building_id : str
            UUID of the building.

        Returns
        -------
        dict[str, ConfidenceRecord]
            Mapping of metric name to confidence record.
        """
        records = self._db.get_all_confidence(building_id)
        return {rec.metric_name: rec for rec in records}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _promote_events(
        self, building_id: str, event_type: str, now: str
    ) -> None:
        """Promote pending events matching the type to confirmed."""
        pending = self._db.get_pending_events(building_id)
        for evt in pending:
            if evt.event_type == event_type:
                self._db.update_event_status(
                    evt.event_id, "confirmed", confirmed_date=now
                )

    def _demote_events(
        self, building_id: str, event_type: str, now: str
    ) -> None:
        """Demote pending events matching the type to decayed."""
        pending = self._db.get_pending_events(building_id)
        for evt in pending:
            if evt.event_type == event_type:
                self._db.update_event_status(evt.event_id, "decayed")
