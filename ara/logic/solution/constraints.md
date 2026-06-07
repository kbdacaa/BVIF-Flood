# Constraints — BVIF-Flood

## Domain Constraints

### C1: Single Typhoon Event
All 9 UAV scenes are from Typhoon "桦加沙" (September–October 2025, Guangdong, China). The model is trained and evaluated within this single event distribution. Cross-event generalization to different flood types (riverine flooding, pluvial flooding, storm surge) requires independent validation.

**Impact**: Claims C04 and C05 are scoped to this typhoon event. Generalization claims require additional data.

### C2: Shallow Urban Floodwater
Flood depths in the dataset are predominantly < 2 m (typical urban flooding). The model may not generalize to deep water (> 3 m) where LiDAR bathymetric penetration fails and RGB water appearance saturates.

**Impact**: The hydraulic degradation operator assumes shallow water where the water surface is visible in both DOM and DSM.

### C3: Fixed Spatial Resolution Ratio
The model assumes a fixed spatial ratio of 4× between coarse DEM (20 cm) and fine output (5 cm). This matches the SRTM (30 m) → UAV (cm) scenario but requires architectural changes for different ratios.

**Impact**: Resolution ratio is hardcoded in the downsampling operator H_down. Multi-scale extension would require dynamic ratio handling.

## Architectural Constraints

### C4: 4×4 MSFA Pattern
The MSFA kernel pattern inherited from EBVIF is hardcoded as 4×4. For flood depth estimation, this kernel serves only as a downsampling mask in the hydraulic degradation operator — it has no spectral meaning. Changing the spatial ratio would require changing this kernel.

**Impact**: Trivial to adapt for different ratios; currently fixed at 4×.

### C5: Mean-Field Variational Posterior
The factorized posterior q(f)·q(g)·q(n_y)·q(n_z) assumes conditional independence between latent variables given observations. This is a standard VI approximation that may underestimate posterior covariance between correlated components (e.g., f and g in transitional slope-water boundary zones).

**Impact**: Uncertainty may be overconfident in regions where terrain and floodwater interact complexly (gentle slopes, partial inundation). Full-covariance VI would be more accurate but computationally prohibitive.

### C6: Gaussian Noise Assumption
Both observation noise components are modeled as diagonal Gaussian. Real UAV noise includes structured artifacts (SfM mesh errors, shadow patterns, specular water reflections) that are not i.i.d. Gaussian.

**Impact**: Noise estimates are approximate. The EI prior partially compensates by enforcing geometric consistency across transformations.

## Data Constraints

### C7: LiDAR as Ground Truth
We treat LiDAR-derived water depth as the reference. Systematic errors include: (1) laser absorption in turbid water → reduced bottom returns, (2) RANSAC plane fitting errors for water surface when partially occluded by buildings/trees, (3) temporal offset between UAV RGB and LiDAR acquisition (seconds to minutes).

**Impact**: Ground truth accuracy is estimated at ±3–5 cm based on cross-modal nDSM validation (57–98% agreement with SfM-derived nDSM). This is acceptable for flood depth applications where ±5 cm uncertainty is operationally meaningful.

### C8: Manual Flood Extent Labeling
Water surface extraction for ground truth uses RANSAC plane fitting, which requires manually labeled flood extent boundaries. These boundaries have inherent subjectivity (±2–5 pixels at water-land transitions).

**Impact**: Edge regions in ground truth have higher uncertainty. This aligns with where BVIF-Flood's uncertainty estimates should also be higher — a testable prediction.

## Deployment Constraints

### C9: GPU Requirement
Training requires a GPU with ≥12 GB VRAM (NVIDIA A6000 or equivalent). Inference on a single 4096×4096 scene requires ~8 GB VRAM. CPU-only inference is possible but 10–50× slower.

**Impact**: Field deployment on edge devices (e.g., UAV onboard computer) requires model compression (pruning, quantization, distillation).

### C10: Scene Size Limit
The patch-based inference with 128×128 patches assumes the scene can be tiled. Very large scenes (>10,000×10,000 px) may encounter boundary artifacts at tile edges. Our 9 scenes (5120–9216 px) are within the tested range.

**Impact**: Tiling works for typical UAV surveys (1–5 km² at 5 cm GSD). Larger aerial surveys require overlap-aware tiling.
