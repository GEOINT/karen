# -*- coding: utf-8 -*-
"""
karen.persistence.schema — SQLite DDL and schema management.

Defines table schemas and provides initialization and versioning
functions for the karen persistence database.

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
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1

DDL_SCHEMA_VERSION = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL,
    applied_at TEXT NOT NULL
);
"""

DDL_BUILDINGS = """
CREATE TABLE IF NOT EXISTS buildings (
    building_id TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    baseline_wkt TEXT NOT NULL,
    current_wkt TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    centroid_lon REAL NOT NULL,
    centroid_lat REAL NOT NULL
);
"""

DDL_OBSERVATIONS = """
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL REFERENCES buildings(building_id),
    image_date TEXT NOT NULL,
    image_source TEXT,
    footprint_wkt TEXT NOT NULL,
    confidence REAL NOT NULL,
    delta_area_m2 REAL,
    delta_type TEXT,
    raw_geojson TEXT
);
"""

DDL_CONFIDENCE_MATRIX = """
CREATE TABLE IF NOT EXISTS confidence_matrix (
    building_id TEXT NOT NULL REFERENCES buildings(building_id),
    metric_name TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0.0,
    consecutive_hits INTEGER NOT NULL DEFAULT 0,
    consecutive_misses INTEGER NOT NULL DEFAULT 0,
    last_updated TEXT NOT NULL,
    PRIMARY KEY (building_id, metric_name)
);
"""

DDL_CHANGE_EVENTS = """
CREATE TABLE IF NOT EXISTS change_events (
    event_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL REFERENCES buildings(building_id),
    event_type TEXT NOT NULL,
    detected_date TEXT NOT NULL,
    confirmed_date TEXT,
    confidence REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    delta_wkt TEXT,
    description TEXT
);
"""

ALL_DDL = [
    DDL_SCHEMA_VERSION,
    DDL_BUILDINGS,
    DDL_OBSERVATIONS,
    DDL_CONFIDENCE_MATRIX,
    DDL_CHANGE_EVENTS,
]


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Read the current schema version from the database.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.

    Returns
    -------
    int
        Current schema version, or 0 if no version has been set.
    """
    cursor = conn.execute(
        "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
    )
    row = cursor.fetchone()
    return row[0] if row else 0


def set_schema_version(conn: sqlite3.Connection, version: int) -> None:
    """Record a schema version in the database.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    version : int
        Schema version number to record.
    """
    now = datetime.now(UTC).isoformat()
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
        (version, now),
    )


def initialize_database(db_path: Path) -> None:
    """Create all tables if they do not exist and set schema version.

    Parameters
    ----------
    db_path : Path
        Path to the SQLite database file. Parent directories are
        created if they do not exist.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            for ddl in ALL_DDL:
                conn.execute(ddl)
            if get_schema_version(conn) == 0:
                set_schema_version(conn, SCHEMA_VERSION)
    finally:
        conn.close()
