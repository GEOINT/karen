# -*- coding: utf-8 -*-
"""
karen.config — Central configuration for the karen pipeline.

Frozen dataclass holding all tuneable parameters: file paths, probabilistic
thresholds, inference settings, and detection geometry constraints.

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
from pathlib import Path


@dataclass(frozen=True)
class KarenConfig:
    """Immutable configuration for the karen building change detection pipeline.

    Parameters
    ----------
    data_dir : Path
        Root directory for input imagery and intermediate artifacts.
    weights_dir : Path
        Directory containing pre-trained model weights.
    database_path : Path
        Path to the SQLite persistence database.
    confirmation_threshold : int
        Number of consecutive detections required to confirm a building.
    decay_threshold : int
        Number of consecutive misses before a building record decays.
    hit_increment : float
        Probability increment applied on each detection hit.
    decay_factor : float
        Multiplicative decay factor applied on each miss.
    min_building_area_m2 : float
        Minimum footprint area (m^2) to retain a detection.
    iou_match_threshold : float
        IoU threshold for associating detections across passes.
    detection_confidence_floor : float
        Minimum model confidence to accept a detection.
    shadow_probability_threshold : float
        Threshold for shadow-based confirmation signals.
    inference_tile_size : int
        Tile side length in pixels for model inference.
    inference_batch_size : int
        Number of tiles per inference batch.
    """

    data_dir: Path = Path("C:/tmp/karen/data")
    weights_dir: Path = Path("C:/tmp/karen/weights")
    database_path: Path = Path("C:/tmp/karen/karen.db")
    confirmation_threshold: int = 3
    decay_threshold: int = 5
    hit_increment: float = 0.2
    decay_factor: float = 0.7
    min_building_area_m2: float = 10.0
    iou_match_threshold: float = 0.3
    detection_confidence_floor: float = 0.3
    shadow_probability_threshold: float = 0.6
    inference_tile_size: int = 512
    inference_batch_size: int = 4
