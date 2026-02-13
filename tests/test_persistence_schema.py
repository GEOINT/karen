# -*- coding: utf-8 -*-
"""
tests.test_persistence_schema — Tests for schema initialization and versioning.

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

from karen.persistence.schema import (
    SCHEMA_VERSION,
    get_schema_version,
    initialize_database,
)


def test_initialize_creates_tables(tmp_path):
    """All 5 tables exist after initialization."""
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    conn = sqlite3.connect(str(db_path))
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = sorted(row[0] for row in cursor.fetchall())
    conn.close()

    expected = sorted([
        "buildings",
        "change_events",
        "confidence_matrix",
        "observations",
        "schema_version",
    ])
    assert tables == expected


def test_schema_version(tmp_path):
    """Schema version is set to SCHEMA_VERSION after initialization."""
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    conn = sqlite3.connect(str(db_path))
    version = get_schema_version(conn)
    conn.close()

    assert version == SCHEMA_VERSION
