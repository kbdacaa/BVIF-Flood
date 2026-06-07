# Problem Definition — BVIF-Flood

## Observations (O1–O5)

### O1: Flood depth estimation is a critical post-disaster need
Emergency responders require high-resolution flood depth maps within 24–72 hours after an event to prioritize rescue, plan logistics, and assess infrastructure damage. The required spatial resolution is sub-meter (typically 5–10 cm for urban road passability assessment).

**Source**: paper_draft.md §1.1; Teng et al. (2017) review of flood inundation modelling

### O2: Existing methods have an accuracy-vs-speed trade-off
Physically-based 2D hydraulic models (MIKE+, HEC-RAS 2D) achieve high accuracy but require hours to days of computation per km². Deep learning methods (U-Net, YOLOv8) produce results in seconds but provide only point estimates without confidence bounds.

**Source**: paper_draft.md §1.1; Zheng & Zheng (2024) BCNN flood prediction; Chu et al. (2024) BNN flood forecasting

### O3: UAV multi-modal data is systematically under-utilized
Modern UAV surveys routinely collect 4 co-registered modalities (DOM RGB, DSM, DEM, LiDAR point cloud), yet existing flood depth methods typically use only RGB for water segmentation or only DEM for simple elevation subtraction. The geometric modalities (DSM, LiDAR) contain 3D structural information that can constrain depth estimation.

**Source**: paper_draft.md §3; Wienhold et al. (2023) UAV-FIDM; Gebrehiwot & Hashemi-Beni (2022) UAV 3D flood

### O4: Floodwater is physically sparse
In a typical urban flood scene, flooded areas occupy 5–25% of the total area. Water accumulates only in topographic depressions; every other pixel has exactly zero flood depth. This sparsity is a physical fact, not a statistical convenience.

**Source**: paper_draft.md §1.2, §3.3 (flood coverage column: 6%–25% across 9 scenes)

### O5: No existing method provides calibrated per-pixel uncertainty for flood depth
While Bayesian CNNs (Zheng & Zheng, 2024) and BNNs (Chu et al., 2024) have been applied to flood inundation, none operate at the spatial resolution of UAV data (centimeter scale) or provide per-pixel depth uncertainty calibrated against a ground-truth reference.

**Source**: Literature search confirming no prior work at UAV-scale flood depth UQ

---

## Gaps (G1–G4)

### G1: No unified probabilistic framework for UAV multi-modal flood depth estimation
Existing two-stage approaches (classify water → subtract DEM) propagate errors sequentially. A single-stage Bayesian framework that jointly leverages RGB texture, DSM geometry, DEM topography, and LiDAR validation does not exist.

**Related observations**: O2, O3

### G2: The mathematical connection between computational imaging and flood hydrology is unexplored
The "principal component + sparse residual" decomposition from hyperspectral pansharpening (Dian et al., 2026) has never been applied to flood depth estimation, despite floodwater being inherently sparser and more physically constrained than hyperspectral spectral details.

**Related observations**: O4

### G3: No UAV-based flood dataset exists with co-registered multi-modal data and LiDAR ground truth depth
Existing UAV flood datasets (Wienhold et al., 2023; Blay et al., 2024) provide RGB + DEM but lack co-registered LiDAR point clouds for high-precision depth validation.

**Related observations**: O3

### G4: Uncertainty quantification in flood depth estimation lacks calibration benchmarks
While Bayesian methods exist for flood extent classification, no work has evaluated whether the predicted uncertainty in flood depth is well-calibrated (i.e., 90% confidence intervals contain the true depth 90% of the time).

**Related observations**: O5

---

## Key Insight

**The "principal component (f) + sparse residual (g) + noise (n)" decomposition — originally developed for hyperspectral computational imaging — is MORE physically justified in flood depth estimation than in its original context.**

Rationale:
- In hyperspectral imaging, "sparse residual" is a modeling convenience (some spectral details may be globally distributed)
- In flood depth estimation, "sparse residual" is a physical fact: water occupies only depressions; depth > 0 only in flooded pixels
- The equivariant prior (rotation/flip invariance) has a clear physical meaning for flood scenes: floodwater boundary geometry is orientation-independent
- The degradation model can be replaced with physically meaningful hydraulic constraints (water flows downhill, connectivity) instead of abstract PSF/SRF operators

This insight enables a Bayesian framework that is not merely transferred but **re-interpreted** with domain-specific physical meaning.

---

## Assumptions

1. **Static water surface**: We assume the water surface is approximately flat within each connected water body at the time of UAV survey (post-event, no active rainfall). This is valid for post-disaster assessment but not for real-time dynamic flooding.

2. **Co-registered modalities**: DOM, DSM, DEM, and LiDAR point clouds are assumed to be accurately co-registered (≤1 pixel misalignment). The ICP alignment in our processing pipeline achieves this.

3. **LiDAR as ground truth**: We treat LiDAR-derived water depth as the reference ground truth. Systematic errors in LiDAR bathymetry (e.g., laser absorption by turbid water, lack of bottom returns in deep water) are assumed negligible for shallow urban floodwater (< 2 m depth typical).

4. **Spatial resolution ratio**: We assume a fixed spatial ratio of 4× between coarse DEM input (20 cm) and fine output (5 cm), matching the SRTM-to-UAV scale. Extension to different ratios requires retraining.

5. **Single-event domain**: Training and testing are on scenes from the same typhoon event. Cross-event generalization to different flood types (riverine, pluvial, coastal surge) is not claimed without further validation.
