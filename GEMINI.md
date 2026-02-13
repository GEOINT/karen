# GEMINI.md: Project K.A.R.E.N. Architecture

**Kinetic Analysis & Regional Enforcement Network**

## Vision

To develop a high-fidelity, over-engineered overwatch system for detecting minor building perimeter and roof modifications in high-resolution (0.3m) overhead imagery. **K.A.R.E.N.** utilizes a two-stage hybrid approach: a **GRDL-orchestrated** ML/CV pipeline for immediate detection, and a **stateful temporal engine** for long-term change confirmation and confidence scoring.

## 1. Scope & Components

### Stage A: The GRDL Detection Workflow (Stateless)

This stage handles the "heavy lifting" of imagery ingestion, alignment, and initial detection. It is built using `grdl-runtime` and modular `ImageProcessor` components.

* **Looted SpaceNet Detectors:**
* **SN2-VGG/ResNet (U-Net):** Ported weights for 30cm building footprint extraction.
* **SN4-OffNadir-Robust:** Modified to handle varying satellite look-angles (crucial for Georgia’s suburban topography).
* **SN7-Track-Weights:** Specifically used for consistent Building ID assignment across frames.


* **CV Refinement (Post-ML):**
* **Edge Alignment Sniff-Test:** Using `grdl-imagej` EdgeDetectors (Sobel/Canny) to verify if new pixels align with structural axes.
* **Shadow-Zone Masking:** Utilizing `pysolar` and imagery metadata to disqualify "changes" that are actually just shifting sun-angles.
* **Morphological Cleanup:** Applying `grdl-imagej` rank filters (Median/Despeckle) to kill sensor noise before polygonizing.



### Stage B: The Persistence Engine (Stateful)

Since `grdl` workflows are stateless, K.A.R.E.N. maintains a long-term **SQLite-backed Timeseries Database** to track the evolution of every building.

* **Regional Change Persistence:** Instead of a single "Change" flag, we track a **Confidence Matrix** per building ID.
* **Integration Logic:**
* **Confirmation Bias:** A change is only elevated to a "Violation" after appearing in  consecutive clear images.
* **Decay:** Confidence in a "change" decreases if  imagery shows the original footprint (likely a temporary obstruction/vehicle).
* **Classification:** Differentiating between "Deck/Shed" (Perimeter) vs. "Dormer/HVAC" (Roof).



---

## 2. Technical Constraints

| Constraint | Implementation Detail |
| --- | --- |
| **Framework** | Must run as a `grdl_rt.Workflow` for easy orchestration. |
| **Data Source** | Optimized for 0.3m WorldView-3 (SpaceNet 2/4 style) imagery. |
| **Licensing** | Bias towards Permissive (Apache/MIT) for `grdl` core. |
| **Statefulness** | Workflow output must be `DetectionSet` (GeoJSON) for DB ingestion. |
| **Efficiency** | Use `rasterio` windowed reads based on existing SpaceNet polygons. |

---

## 3. The "K.A.R.E.N." Workflow Pipeline

1. **Ingest:** `grdl.IO` reads non-paired temporal TIFFs.
2. **Align:** `grdl.coregistration` (FFT-based) aligns the sensed image to the "HOA Charter" baseline.
3. **Detect:** ML detectors extract current footprint polygons.
4. **Refine:** CV steps (Hough/Shadow) strip out the "glitches."
5. **Output:** A `DetectionSet` containing delta-polygons and confidence scores is spat out.
6. **Update:** The persistence engine ingests the GeoJSON, updates the SQLite matrix, and decides who to "Snitch" on.

