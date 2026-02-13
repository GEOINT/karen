# karen — Multi-Modal Probabilistic Building Change Detector

## Overview

karen (K.A.R.E.N. — Kinetic Analysis & Regional Enforcement Network) is a **grdl-runtime workflow implementation** for detecting building changes across multi-modal geospatial imagery (SAR, EO, MSI, thermal) using probabilistic methods.

This project builds on the GRDX ecosystem:
- **grdl** provides the image processing primitives and I/O
- **grdl-runtime** provides the workflow engine, metadata injection, and execution framework
- **grdl-imagej** provides edge detection, morphological filters, and thresholding
- **karen** defines the domain-specific processors, detectors, and workflows for building change detection

See [architecture.md](architecture.md) for the full technical architecture.

## Project Structure

```
karen/
├── karen/
│   ├── __init__.py              # Package metadata
│   ├── config.py                # KarenConfig frozen dataclass
│   ├── processors/              # CV refinement processors (ImageTransform)
│   ├── detectors/               # SpaceNet ML detectors (ImageDetector)
│   ├── persistence/             # SQLite temporal tracking engine
│   ├── models/                  # PyTorch model registry and architectures
│   └── utils/                   # Solar position, GeoJSON I/O
├── tests/                       # Test suite
├── workflows/                   # YAML workflow definitions
├── scripts/                     # Data/weight download scripts
├── pyproject.toml
├── architecture.md
├── GEMINI.md                    # Original vision document
└── CLAUDE.md                    # This file
```

## Development Environment

Use the `starlight` conda environment.

```bash
conda activate starlight
pip install -e ".[dev]"
pip install torch torchvision  # For SpaceNet detectors
pytest tests/ -x -q
```

## Standards

Follow GRDL/grdl-runtime conventions:
- PEP 8/257/484 — naming, docstrings, type hints
- NumPy-style docstrings
- Standard file headers (encoding, title, author, license, dates)
- Ruff for linting, line-length 100
- `structlog` for logging (not stdlib `logging`)
- No GUI dependencies — headless execution only

### File Header Template

```python
# -*- coding: utf-8 -*-
"""
Module Title — One-line description.

Extended description if needed.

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
YYYY-MM-DD

Modified
--------
YYYY-MM-DD
"""
```

## Module Guide

### processors/ — CV Refinement (ImageTransform)

All CV processors inherit from `grdl.image_processing.base.ImageTransform` and follow this pattern:

```python
from grdl.image_processing.base import ImageTransform
from grdl.image_processing.versioning import processor_version, processor_tags
from grdl.image_processing.params import Range, Options, Desc
from grdl.vocabulary import ImageModality as IM, ProcessorCategory as PC
from typing import Annotated, Any
import numpy as np

@processor_tags(modalities=[IM.EO], category=PC.FILTERS)
@processor_version('1.0.0')
class MyProcessor(ImageTransform):
    """One-line summary.

    Extended description.

    Parameters
    ----------
    my_param : float
        Description of param.
    """

    my_param: Annotated[float, Range(min=0, max=1), Desc('Description')] = 0.5

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        params = self._resolve_params(kwargs)
        # Use params['my_param'], NOT self.my_param
        return result
```

Key rules:
- Always use `_resolve_params(kwargs)` to access parameters at runtime
- Use `Annotated` type hints with `Range`, `Options`, `Desc` constraints
- The `apply()` signature is always `(self, source: np.ndarray, **kwargs: Any) -> np.ndarray`
- If the processor needs image metadata (e.g., sun position), accept `metadata` in `__init__`

### detectors/ — SpaceNet ML Detectors (ImageDetector)

ML detectors inherit from `grdl.image_processing.detection.base.ImageDetector`:

```python
from grdl.image_processing.detection.base import ImageDetector
from grdl.image_processing.detection.models import Detection, DetectionSet
from grdl.image_processing.detection.fields import Fields

class MyDetector(ImageDetector):
    @property
    def output_fields(self) -> tuple[str, ...]:
        return (Fields.identity.LABEL, Fields.physical.AREA)

    def detect(self, source, geolocation=None, **kwargs):
        # Run inference, create Detection objects
        return DetectionSet(detections=[...], ...)
```

Key rules:
- Always use `Fields.*` constants for property names (never raw strings)
- Lazy-load PyTorch models on first `detect()` call (not at construction)
- Must work on CPU — use `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`
- Use `ModelRegistry` for weight management

### persistence/ — SQLite Temporal Engine

Key rules:
- Pure Python — no ML dependencies in this package
- Use stdlib `sqlite3` (no SQLAlchemy)
- All DB operations must be transaction-safe (use context managers)
- Use `shapely.wkt.loads/dumps` for geometry serialization
- Model classes are frozen dataclasses
- Confidence thresholds are configurable via `KarenConfig`

### models/ — PyTorch Model Management

- `registry.py` — `ModelRegistry` handles weight download, caching, loading
- `architectures.py` — Model definitions using `segmentation-models-pytorch`
- Weights cache at `KarenConfig.weights_dir` (default `C:\tmp\karen\weights\`)

### utils/ — Shared Utilities

- `solar.py` — `compute_sun_position(metadata)` for shadow masking
- `geojson_io.py` — `save_detection_set()` / `load_detection_set()` for GeoJSON

## Configuration

All configurable values live in `KarenConfig` (frozen dataclass in `karen/config.py`):

| Field | Default | Purpose |
|-------|---------|---------|
| `data_dir` | `C:/tmp/karen/data` | SpaceNet test data cache |
| `weights_dir` | `C:/tmp/karen/weights` | Model weights cache |
| `database_path` | `C:/tmp/karen/karen.db` | SQLite database location |
| `confirmation_threshold` | 3 | Consecutive hits to confirm a change |
| `decay_threshold` | 5 | Consecutive misses to decay a change |
| `hit_increment` | 0.2 | Score increase per detection hit |
| `decay_factor` | 0.7 | Multiplicative decay per miss |
| `min_building_area_m2` | 10.0 | Minimum building footprint area |
| `iou_match_threshold` | 0.3 | IoU for spatial building matching |
| `detection_confidence_floor` | 0.3 | Discard detections below this |
| `shadow_probability_threshold` | 0.6 | Shadow mask suppression threshold |
| `inference_tile_size` | 512 | ML inference tile dimension |
| `inference_batch_size` | 4 | ML inference batch size |

## Testing

```bash
# Run all tests
pytest tests/ -x -q

# Run specific module tests
pytest tests/test_preprocessing.py -x -q

# With coverage
pytest tests/ --cov=karen --cov-report=term-missing -q
```

Test conventions:
- Fixtures in `tests/conftest.py` provide synthetic data (no real imagery needed for unit tests)
- Mock `ModelRegistry.load()` for detector tests (avoid downloading real weights)
- Use temporary SQLite databases for persistence tests
- All tests must pass without GPU or network access

## Workflows

YAML workflows in `workflows/` are loaded via `grdl_rt.load_workflow()`:

| File | Purpose |
|------|---------|
| `footprint_extract.yaml` | Single-image building footprint extraction |
| `change_detection.yaml` | Two-image temporal change detection |
| `temporal_tracking.yaml` | Multi-temporal series tracking with persistence |
