# -*- coding: utf-8 -*-
"""
tests.test_workflows — Integration tests for karen workflow definitions.

Validates YAML workflow loading, programmatic workflow execution,
multi-step CV pipelines, and end-to-end persistence ingestion.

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

from pathlib import Path

import numpy as np
import yaml

from karen.config import KarenConfig
from karen.persistence import (
    ConfidenceMatrix,
    DetectionSetIngestor,
    KarenDatabase,
)
from karen.processors.change_diff import PixelChangeDiff
from karen.processors.morphological import MorphologicalCleanup
from karen.processors.preprocessing import ImageNormalizer

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows"


class TestWorkflowYaml:
    """Validate that YAML workflow definitions parse correctly."""

    def test_workflow_yaml_loadable(self):
        """All three YAML workflow files load and contain required keys."""
        yaml_files = [
            WORKFLOWS_DIR / "footprint_extract.yaml",
            WORKFLOWS_DIR / "change_detection.yaml",
            WORKFLOWS_DIR / "temporal_tracking.yaml",
        ]
        required_keys = {"name", "version", "steps"}

        for yaml_path in yaml_files:
            assert yaml_path.exists(), f"Missing workflow: {yaml_path.name}"
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            missing = required_keys - set(data.keys())
            assert not missing, (
                f"{yaml_path.name} missing keys: {missing}"
            )
            assert isinstance(data["steps"], list)
            assert len(data["steps"]) > 0


class TestProgrammaticWorkflows:
    """Validate programmatic workflow execution."""

    def test_footprint_workflow_programmatic(self, synthetic_image_pair):
        """Programmatic workflow with ImageNormalizer produces valid output."""
        from grdl_rt import Workflow

        image_a, _ = synthetic_image_pair

        wf = Workflow("Footprint Test").step(
            ImageNormalizer, method="percentile", plow=2.0, phigh=98.0,
        )
        result = wf.execute(image_a)

        assert result.result.shape == image_a.shape
        assert result.result.dtype == np.float64
        assert result.result.min() >= -0.01
        assert result.result.max() <= 1.01

    def test_change_detection_pipeline(self, synthetic_image_pair):
        """CV pipeline produces a non-trivial binary change mask."""
        image_a, image_b = synthetic_image_pair

        normalizer = ImageNormalizer(method="percentile", plow=2.0, phigh=98.0)
        norm_a = normalizer.apply(image_a)
        norm_b = normalizer.apply(image_b)

        diff = PixelChangeDiff(method="absolute", threshold=0.1)
        change_mask = diff.apply(norm_b, reference=norm_a)

        assert change_mask.shape == norm_b.shape
        assert change_mask.dtype == np.float64

        # MorphologicalCleanup expects 2-D input
        mask_2d = np.max(change_mask, axis=-1)
        morph = MorphologicalCleanup(operation="opening", kernel_size=3)
        clean_mask = morph.apply(mask_2d)

        # The synthetic pair differs at [200:250, 200:250]
        assert clean_mask.sum() > 0, "Expected non-zero change detection"


class TestEndToEnd:
    """End-to-end pipeline through persistence."""

    def test_end_to_end_persistence(self, sample_detection_set, tmp_path):
        """DetectionSet ingested into DB creates building and observation records."""
        config = KarenConfig(database_path=tmp_path / "e2e_test.db")

        with KarenDatabase(config) as db:
            cm = ConfidenceMatrix(config, db)
            ingestor = DetectionSetIngestor(config, db, cm)

            ingestor.ingest(
                sample_detection_set,
                image_date="2025-06-15",
                image_source="test-sensor",
            )

            buildings = db.get_all_buildings()
            assert len(buildings) == 5, (
                f"Expected 5 buildings from 5 detections, got {len(buildings)}"
            )

            for b in buildings:
                obs = db.get_observations(b.building_id)
                assert len(obs) >= 1, (
                    f"Building {b.building_id} has no observations"
                )
