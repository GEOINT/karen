# K.A.R.E.N. Architecture

**Kinetic Analysis & Regional Enforcement Network**

Multi-modal probabilistic building change detection built on the GRDX ecosystem.

---

## Overview

KAREN is a two-stage hybrid system for detecting minor building perimeter and roof modifications in high-resolution (0.3m) overhead imagery:

- **Stage A (Stateless)**: A `grdl-runtime` workflow that ingests temporal GeoTIFFs, coregisters image pairs, runs SpaceNet ML detectors for building footprint extraction, refines results with CV post-processing (shadow masking, edge alignment, morphological cleanup), and outputs a `DetectionSet` (GeoJSON).

- **Stage B (Stateful)**: A SQLite-backed persistence engine that tracks buildings over time, maintains a confidence matrix with decay/confirmation logic, classifies changes (perimeter vs. roof), and escalates confirmed violations.

---

## Package Structure

```
karen/
├── karen/
│   ├── __init__.py                     # __version__ = "0.1.0"
│   ├── config.py                       # KarenConfig frozen dataclass
│   ├── processors/
│   │   ├── __init__.py
│   │   ├── preprocessing.py            # ImageNormalizer, BandSelector
│   │   ├── shadow_mask.py              # ShadowProbabilityMask
│   │   ├── edge_alignment.py           # EdgeAlignmentFilter
│   │   ├── morphological.py            # MorphologicalCleanup
│   │   ├── change_diff.py              # PixelChangeDiff
│   │   └── polygonizer.py              # MaskPolygonizer
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py                     # SpaceNetDetectorBase
│   │   ├── sn2_footprint.py            # SN2FootprintDetector
│   │   ├── sn4_offnadir.py             # SN4OffNadirDetector
│   │   └── sn7_temporal.py             # SN7TemporalTracker
│   ├── persistence/
│   │   ├── __init__.py
│   │   ├── schema.py                   # SQLite DDL + migrations
│   │   ├── database.py                 # KarenDatabase
│   │   ├── models.py                   # Building, Observation, ChangeEvent dataclasses
│   │   ├── confidence.py               # ConfidenceMatrix
│   │   └── ingest.py                   # DetectionSetIngestor
│   ├── models/
│   │   ├── __init__.py
│   │   ├── registry.py                 # ModelRegistry (download, cache, load)
│   │   └── architectures.py            # PyTorch model definitions via smp
│   └── utils/
│       ├── __init__.py
│       ├── solar.py                    # compute_sun_position()
│       └── geojson_io.py               # DetectionSet <-> GeoJSON file I/O
├── tests/
│   ├── __init__.py
│   ├── conftest.py                     # Shared fixtures
│   ├── test_config.py
│   ├── test_preprocessing.py
│   ├── test_shadow_mask.py
│   ├── test_edge_alignment.py
│   ├── test_morphological.py
│   ├── test_change_diff.py
│   ├── test_polygonizer.py
│   ├── test_detector_base.py
│   ├── test_sn2_footprint.py
│   ├── test_sn4_offnadir.py
│   ├── test_sn7_temporal.py
│   ├── test_persistence_schema.py
│   ├── test_database.py
│   ├── test_confidence.py
│   ├── test_ingest.py
│   ├── test_model_registry.py
│   ├── test_solar.py
│   ├── test_geojson_io.py
│   └── test_workflows.py
├── workflows/
│   ├── footprint_extract.yaml          # Single-image footprint extraction
│   ├── change_detection.yaml           # Two-image temporal change detection
│   └── temporal_tracking.yaml          # Multi-temporal series tracking
├── scripts/
│   ├── download_spacenet_data.py       # Fetch test data from S3
│   └── download_weights.py             # Fetch pretrained weights from S3
├── pyproject.toml
├── CLAUDE.md
├── GEMINI.md
├── README.md
└── architecture.md                     # This file
```

---

## Processor & Detector Hierarchy

All processors follow GRDL conventions:
- `@processor_version('1.0.0')` and `@processor_tags(modalities=[...], category=...)`
- `Annotated` tunable parameters with `Range`, `Options`, `Desc` constraints
- `_resolve_params(kwargs)` for runtime parameter resolution
- NumPy-style docstrings, standard GRDL file headers

### CV Processors (ImageTransform subclasses)

| Class | Module | Purpose | Key Params |
|-------|--------|---------|------------|
| `ImageNormalizer` | `processors/preprocessing.py` | Percentile/z-score/min-max normalization | `method`, `plow`, `phigh` |
| `BandSelector` | `processors/preprocessing.py` | Select/reorder spectral bands | `bands` (tuple of int) |
| `ShadowProbabilityMask` | `processors/shadow_mask.py` | Shadow probability mask from sun geometry | `shadow_threshold` |
| `EdgeAlignmentFilter` | `processors/edge_alignment.py` | Verify change pixels align with structural edges | `method`, `alignment_threshold` |
| `MorphologicalCleanup` | `processors/morphological.py` | Opening/closing to remove noise | `operation`, `kernel_size` |
| `PixelChangeDiff` | `processors/change_diff.py` | Absolute/ratio image differencing | `method`, `threshold` |
| `MaskPolygonizer` | `processors/polygonizer.py` | Binary mask to labeled components | `min_area_px`, `simplify_tolerance` |

### ML Detectors (ImageDetector subclasses)

| Class | Module | Model | Output |
|-------|--------|-------|--------|
| `SpaceNetDetectorBase` | `detectors/base.py` | Abstract base — common weight loading, pre/post-processing | — |
| `SN2FootprintDetector` | `detectors/sn2_footprint.py` | U-Net (ResNet34) from SpaceNet 2 | `DetectionSet` of building footprints |
| `SN4OffNadirDetector` | `detectors/sn4_offnadir.py` | U-Net (DenseNet161) from SpaceNet 4 | `DetectionSet` with body/separation/contour masks |
| `SN7TemporalTracker` | `detectors/sn7_temporal.py` | HRNet from SpaceNet 7 | `DetectionSet` with persistent building IDs |

### SpaceNetDetectorBase API

```python
class SpaceNetDetectorBase(ImageDetector):
    """Abstract base for all SpaceNet detector wrappers."""

    def __init__(self, metadata=None, model_name=None,
                 confidence_threshold=0.5, tile_size=512): ...

    def _ensure_model_loaded(self) -> None:
        """Lazy-load model on first detect() call."""

    def _preprocess(self, source: np.ndarray) -> torch.Tensor:
        """Normalize to [0,1], HWC->CHW, add batch dim."""

    def _tile_inference(self, tensor: torch.Tensor) -> np.ndarray:
        """Tile large inputs, run model, stitch results."""

    def _postprocess_mask(self, mask: np.ndarray) -> list[tuple[Polygon, float]]:
        """Threshold, label components, polygonize."""

    def _build_detection_set(self, polygons_and_scores, geolocation) -> DetectionSet:
        """Construct DetectionSet with GRDL standard fields."""
```

---

## SpaceNet Model Integration

### Approach

Model architectures are defined using `segmentation-models-pytorch` (MIT license).
Pretrained weights are downloaded from public S3 buckets and managed by `ModelRegistry`.

```python
import segmentation_models_pytorch as smp

# SN2: binary building footprint extraction
sn2_model = smp.Unet(encoder_name="resnet34", in_channels=3, classes=1)

# SN4: 3-mask off-nadir detection (body, separation, contour)
sn4_model = smp.Unet(encoder_name="densenet161", in_channels=3, classes=3)

# SN7: temporal tracking (4-channel RGBA input)
sn7_model = smp.Unet(encoder_name="tu-hrnet_w48", in_channels=4, classes=1)
```

### Weight Sources

| Model | S3 Path | Size | License |
|-------|---------|------|---------|
| SN4 (DenseNet161) | `s3://spacenet-dataset/spacenet-model-weights/spacenet-4/` | ~158 MB | Apache-2.0 (Solaris) |
| SN7 (HRNet) | `s3://spacenet-dataset/spacenet-model-weights/spacenet-7/` | varies | Apache-2.0 |
| SN2 (ResNet34) | Requires retraining on SN2 data | — | — |

### Test Data (smallest viable subsets)

| Challenge | S3 Path | Size | Local Cache |
|-----------|---------|------|-------------|
| SN2 | `s3://spacenet-dataset/spacenet/SN2_buildings/tarballs/AOI_5_Khartoum_Test_public.tar.gz` | 1.6 GB | `C:\tmp\karen\data\sn2\` |
| SN4 | `s3://spacenet-dataset/spacenet/SN4_buildings/tarballs/summaryData.tar.gz` | 729 MB | `C:\tmp\karen\data\sn4\` |
| SN7 | `s3://spacenet-dataset/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz` (subset) | ~10 GB | `C:\tmp\karen\data\sn7\` |

Downloads use `aws s3 cp --no-sign-request` (public buckets, no AWS credentials required).

### ModelRegistry

```python
from karen.models.registry import ModelRegistry
from karen.config import KarenConfig

registry = ModelRegistry(KarenConfig())
registry.download("sn4_densenet161")       # Download weights from S3
model = registry.load("sn4_densenet161")   # Returns torch.nn.Module
registry.is_cached("sn4_densenet161")      # True
registry.list_available()                   # ["sn2_resnet34", "sn4_densenet161", "sn7_hrnet"]
```

---

## Detection Fields

Karen detectors use standard GRDL data dictionary field names:

```python
from grdl.image_processing.detection.fields import Fields

# All detectors populate:
Fields.identity.LABEL              # 'building'
Fields.identity.LABEL_CONFIDENCE   # ML confidence [0, 1]
Fields.identity.MODEL_NAME         # 'sn2_unet_resnet34', etc.
Fields.identity.MODEL_VERSION      # processor version string
Fields.physical.AREA               # footprint area in m^2

# SN4 additionally:
Fields.physical.PERIMETER          # footprint perimeter in m

# SN7 additionally:
Fields.identity.ASSOCIATION_ID     # persistent building UUID across frames
Fields.identity.CATEGORY           # 'perimeter' | 'roof'
Fields.temporal.FIRST_SEEN         # ISO 8601 first observation
Fields.temporal.LAST_SEEN          # ISO 8601 last observation
Fields.temporal.PERSISTENCE        # temporal confidence score [0, 1]
Fields.temporal.CHANGE_TYPE        # 'new_construction' | 'expansion' | 'reduction'
Fields.temporal.REVISIT_COUNT      # number of observations
```

---

## Persistence Engine

### SQLite Schema

```sql
-- Schema version tracking
CREATE TABLE schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT NOT NULL
);

-- Tracked building entities
CREATE TABLE buildings (
    building_id     TEXT PRIMARY KEY,       -- UUID
    first_seen      TEXT NOT NULL,          -- ISO 8601
    last_seen       TEXT NOT NULL,
    baseline_wkt    TEXT NOT NULL,          -- WKT of original footprint
    current_wkt     TEXT NOT NULL,          -- WKT of latest footprint
    status          TEXT NOT NULL DEFAULT 'active',  -- active | demolished | merged
    centroid_lon    REAL NOT NULL,
    centroid_lat    REAL NOT NULL
);

-- Per-image detection records
CREATE TABLE observations (
    observation_id  TEXT PRIMARY KEY,       -- UUID
    building_id     TEXT NOT NULL REFERENCES buildings,
    image_date      TEXT NOT NULL,          -- ISO 8601
    image_source    TEXT,
    footprint_wkt   TEXT NOT NULL,
    confidence      REAL NOT NULL,          -- [0, 1]
    delta_area_m2   REAL,
    delta_type      TEXT,                   -- perimeter | roof | none
    raw_geojson     TEXT
);

-- Running confidence scores per building per metric
CREATE TABLE confidence_matrix (
    building_id         TEXT NOT NULL REFERENCES buildings,
    metric_name         TEXT NOT NULL,      -- 'perimeter_change', 'roof_change'
    score               REAL NOT NULL DEFAULT 0.0,
    consecutive_hits    INTEGER NOT NULL DEFAULT 0,
    consecutive_misses  INTEGER NOT NULL DEFAULT 0,
    last_updated        TEXT NOT NULL,
    PRIMARY KEY (building_id, metric_name)
);

-- Detected change events with lifecycle
CREATE TABLE change_events (
    event_id        TEXT PRIMARY KEY,       -- UUID
    building_id     TEXT NOT NULL REFERENCES buildings,
    event_type      TEXT NOT NULL,          -- perimeter_addition | perimeter_removal | roof_modification
    detected_date   TEXT NOT NULL,
    confirmed_date  TEXT,                   -- NULL until confirmed
    confidence      REAL NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending | confirmed | decayed | dismissed
    delta_wkt       TEXT,                   -- WKT of changed region
    description     TEXT
);
```

### Confidence Matrix Logic

The `ConfidenceMatrix` class implements temporal confidence scoring per building:

**On detection match (hit)**:
- `consecutive_hits += 1`
- `consecutive_misses = 0`
- `score = min(1.0, score + hit_increment)`  (default `hit_increment = 0.2`)

**On detection miss**:
- `consecutive_misses += 1`
- `consecutive_hits = 0`
- `score = max(0.0, score * decay_factor)`  (default `decay_factor = 0.7`)

**Escalation rules**:
- `consecutive_hits >= confirmation_threshold` (default 3) -> ChangeEvent promoted to `confirmed`
- `consecutive_misses >= decay_threshold` (default 5) -> ChangeEvent demoted to `decayed`

**Change classification** (`classify_change(baseline_wkt, current_wkt)`):
- Compute polygon difference between current and baseline footprints
- If difference area is outside the baseline boundary -> `perimeter_addition`
- If the baseline boundary contains the difference -> `roof_modification`
- If current area < baseline area -> `perimeter_removal`

### DetectionSetIngestor Pipeline

```
DetectionSet (from Stage A)
    │
    ├── For each Detection:
    │   ├── Spatial match to existing buildings (IoU >= 0.3)
    │   │   ├── Match found -> update Building.current_wkt, insert Observation
    │   │   └── No match + area >= 10 m^2 -> create new Building + Observation
    │   │
    │   ├── Compare current vs baseline footprint
    │   │   ├── Area delta detected -> ConfidenceMatrix.record_hit()
    │   │   └── No delta -> ConfidenceMatrix.record_miss() for existing events
    │   │
    │   └── ChangeEvent lifecycle
    │       ├── New delta + no pending event -> create pending ChangeEvent
    │       ├── Pending + confirmed -> promote status
    │       └── Pending + decayed -> demote status
    │
    └── Return: updated Building records, new/updated ChangeEvents
```

---

## Configuration

```python
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class KarenConfig:
    # Paths
    data_dir: Path = Path("C:/tmp/karen/data")
    weights_dir: Path = Path("C:/tmp/karen/weights")
    database_path: Path = Path("C:/tmp/karen/karen.db")

    # Confidence engine
    confirmation_threshold: int = 3     # hits to confirm a change
    decay_threshold: int = 5            # misses to decay a change
    hit_increment: float = 0.2          # score increase per hit
    decay_factor: float = 0.7           # multiplicative decay per miss

    # Detection
    min_building_area_m2: float = 10.0  # minimum building footprint
    iou_match_threshold: float = 0.3    # IoU for spatial matching
    detection_confidence_floor: float = 0.3  # discard below this

    # Shadow masking
    shadow_probability_threshold: float = 0.6

    # Model inference
    inference_tile_size: int = 512
    inference_batch_size: int = 4
```

---

## Data Flow

```
                       Raw GeoTIFF(s)
                             |
    +------------------------+-------------------------+
    |         Stage A: GRDL Workflow (stateless)        |
    |                                                   |
    |  1. GeoTIFFReader -> image array + metadata       |
    |  2. ImageNormalizer (percentile stretch)           |
    |  3. CoRegistration (FFT-based, if temporal pair)   |
    |  4. SN2/SN4 Detector -> raw segmentation mask      |
    |  5. ShadowProbabilityMask -> shadow-filtered mask  |
    |  6. EdgeAlignmentFilter -> edge-verified mask      |
    |  7. MorphologicalCleanup -> denoised mask          |
    |  8. MaskPolygonizer -> DetectionSet (GeoJSON)      |
    |                                                   |
    +------------------------+-------------------------+
                             | DetectionSet
    +------------------------+-------------------------+
    |       Stage B: Persistence Engine (stateful)      |
    |                                                   |
    |  1. DetectionSetIngestor                          |
    |     - Spatial match (IoU) -> buildings table       |
    |     - Insert observation records                  |
    |  2. ConfidenceMatrix.update()                     |
    |     - Hit/miss tracking, decay, scoring           |
    |  3. ChangeEvent escalation                        |
    |     - pending -> confirmed (N consecutive hits)    |
    |     - pending -> decayed (M consecutive misses)    |
    |     - Classify: perimeter vs roof                 |
    |                                                   |
    +--------------------------------------------------+
```

---

## Workflow Definitions

### change_detection.yaml (Stage A — core pipeline)

```yaml
name: Building Change Detection
version: "1.0.0"
description: >
  Two-image temporal change detection. Aligns sensed image to baseline,
  extracts building footprints via SpaceNet ML, refines with CV filters,
  outputs DetectionSet with delta-polygons and confidence scores.
modalities: [EO]

steps:
  - processor: karen.processors.preprocessing.ImageNormalizer
    id: normalize
    params:
      method: percentile
      plow: 2.0
      phigh: 98.0

  - processor: karen.processors.change_diff.PixelChangeDiff
    id: change_diff
    params:
      method: absolute
      threshold: 15.0

  - processor: karen.processors.shadow_mask.ShadowProbabilityMask
    id: shadow_filter
    params:
      shadow_threshold: 0.6

  - processor: karen.processors.edge_alignment.EdgeAlignmentFilter
    id: edge_check
    params:
      method: sobel
      alignment_threshold: 0.3

  - processor: karen.processors.morphological.MorphologicalCleanup
    id: morph_clean
    params:
      operation: opening
      kernel_size: 3
```

### Programmatic Workflow Example

```python
from grdl_rt import Workflow
from grdl.IO import GeoTIFFReader
from karen.processors.preprocessing import ImageNormalizer
from karen.detectors.sn4_offnadir import SN4OffNadirDetector

wf = (
    Workflow("Building Footprint Extract", version="1.0.0", modalities=["EO"])
    .reader(GeoTIFFReader)
    .chip("full")
    .step(ImageNormalizer, method="percentile", plow=2.0, phigh=98.0)
    .step(SN4OffNadirDetector, confidence_threshold=0.5)
)

result = wf.execute("image.tif", prefer_gpu=True)
```

---

## Dependencies

### Core

| Package | Version | Purpose |
|---------|---------|---------|
| `grdl` | >=0.1.0 | Image processing primitives, I/O, coregistration |
| `grdl-runtime` | >=0.1.0 | Workflow engine, metadata injection, execution |
| `grdl-imagej` | >=0.1.0 | Edge detection, morphological operations, filters |
| `numpy` | >=1.24 | Array operations |
| `scipy` | >=1.10 | Scientific computing |
| `shapely` | >=2.0 | Polygon operations (IoU, difference, area) |
| `rasterio` | >=1.3 | GeoTIFF I/O |
| `pysolar` | >=0.10 | Solar position computation |
| `torch` | >=2.0 | ML inference |
| `segmentation-models-pytorch` | >=0.3.0 | U-Net architectures |
| `pyyaml` | >=6.0 | Workflow YAML parsing |
| `structlog` | >=23.0 | Structured logging |

### Optional

| Package | Group | Purpose |
|---------|-------|---------|
| `cupy-cuda12x` | `gpu` | GPU acceleration |
| `awscli` | `spacenet` | SpaceNet data/weight downloads |
| `pytest`, `ruff`, `mypy` | `dev` | Development tools |
