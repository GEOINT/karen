# -*- coding: utf-8 -*-
"""
karen.persistence — Detection persistence and temporal tracking.

SQLite-backed storage for building detections with probabilistic
confirmation, decay, and multi-pass temporal association.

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

from karen.persistence.confidence import ConfidenceMatrix
from karen.persistence.database import KarenDatabase
from karen.persistence.ingest import DetectionSetIngestor
from karen.persistence.models import (
    Building,
    ChangeEvent,
    ConfidenceRecord,
    Observation,
)

__all__ = [
    "Building",
    "ChangeEvent",
    "ConfidenceMatrix",
    "ConfidenceRecord",
    "DetectionSetIngestor",
    "KarenDatabase",
    "Observation",
]
