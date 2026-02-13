# -*- coding: utf-8 -*-
"""
karen.detectors — Building detection model wrappers.

Detectors that extend grdl ImageDetector for segmentation-based building
footprint extraction across SpaceNet model variants.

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

from karen.detectors.base import SpaceNetDetectorBase
from karen.detectors.sn2_footprint import SN2FootprintDetector
from karen.detectors.sn4_offnadir import SN4OffNadirDetector
from karen.detectors.sn7_temporal import SN7TemporalTracker

__all__ = [
    "SN2FootprintDetector",
    "SN4OffNadirDetector",
    "SN7TemporalTracker",
    "SpaceNetDetectorBase",
]
