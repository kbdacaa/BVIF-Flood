---
title: "Bayesian Variational Inference with Equivariant Priors for Uncertainty-Aware Flood Depth Super-Resolution from UAV Multi-Modal Data"
authors:
  - name: "[Author 1]"
    affiliation: "[Affiliation]"
  - name: "[Author 2]"
    affiliation: "[Affiliation]"
year: 2026
venue: "Target: Remote Sensing of Environment (IF=13.5); Backup: Water Resources Research"
doi: "TBD — manuscript in preparation"
ara_version: "1.0"
domain: "hydrological remote sensing, Bayesian deep learning, multi-modal fusion"
keywords:
  - flood depth super-resolution
  - Bayesian variational inference
  - equivariant imaging prior
  - UAV multi-modal fusion
  - uncertainty quantification
  - LiDAR validation
  - typhoon disaster response
  - sparse residual learning
claims_summary:
  - "The f+g+n decomposition (terrain trend + sparse floodwater residual + heteroscedastic noise) is more physically justified in flood depth estimation than in its original hyperspectral pansharpening context"
  - "BVIF-Flood outperforms five baseline methods (bicubic+DEM, U-Net, ResNet-SR, SRGAN, BCNN) in both accuracy and uncertainty calibration metrics"
  - "Per-pixel uncertainty quantification from the Bayesian VI framework enables risk-informed emergency decision-making with well-calibrated confidence intervals"
abstract: "Post-disaster flood depth estimation is critical for emergency response, yet existing approaches face a trade-off: physically-based hydraulic models are accurate but computationally prohibitive, while deep learning methods are fast but provide only point estimates without confidence bounds. We propose BVIF-Flood, a Bayesian Variational Inference framework with Equivariant Imaging priors that reformulates flood depth super-resolution as a Bayesian inverse problem. The high-resolution flood depth map is decomposed into a terrain trend component (f), a sparse floodwater residual (g), and heteroscedastic observation noise (n). Evaluated on a novel 9-scene Typhoon UAV multi-modal dataset, BVIF-Flood outperforms five baselines across accuracy and uncertainty calibration metrics, demonstrating that the sparse residual decomposition — originally from hyperspectral computational imaging — finds deeper physical justification in flood hydrology."
---

# Bayesian Variational Inference with Equivariant Priors for Uncertainty-Aware Flood Depth Super-Resolution from UAV Multi-Modal Data

## Overview

This work reformulates UAV-based flood depth estimation as a Bayesian inverse problem. The core innovation is adapting the "principal component (f) + sparse residual (g) + noise (n)" decomposition framework — originally developed for hyperspectral Mosaic/PAN fusion (Dian et al., 2026, TPAMI) — to flood depth super-resolution, where the sparse residual assumption is **more physically justified** because floodwater is inherently localized to topographic depressions. The framework outputs both a high-resolution flood depth map and per-pixel uncertainty estimates, enabling risk-informed emergency response.

## Layer Index

### Cognitive Layer (`/logic`)
| File | Description |
|------|-------------|
| [problem.md](logic/problem.md) | Observations (O1-O5) → Gaps (G1-G4) → Key Insight → Assumptions |
| [claims.md](logic/claims.md) | 8 falsifiable claims (C01–C08) |
| [concepts.md](logic/concepts.md) | 8 formal concepts with notation and boundary conditions |
| [experiments.md](logic/experiments.md) | 6 experiment plans (E01–E06) with directional expected outcomes |
| [solution/architecture.md](logic/solution/architecture.md) | BVIF-Flood component graph with data flow |
| [solution/algorithm.md](logic/solution/algorithm.md) | Mathematical formulation, pseudocode, complexity analysis |
| [solution/constraints.md](logic/solution/constraints.md) | Boundary conditions, limitations, scope |
| [solution/heuristics.md](logic/solution/heuristics.md) | 6 implementation heuristics (H01–H06) |
| [related_work.md](logic/related_work.md) | Typed dependency graph of 15 related works (RW01–RW15) |

### Physical Layer (`/src`)
| File | Description | Claims |
|------|-------------|--------|
| [execution/bvif_flood.py](src/execution/bvif_flood.py) | Core model: FuseNet, CNNs, Degrade operators, EI prior forward pass | C02, C03 |
| [configs/training.md](src/configs/training.md) | Training hyperparameters with rationale and sensitivity | C04 |
| [configs/model.md](src/configs/model.md) | Model architecture configuration | C02 |
| [environment.md](src/environment.md) | Python 3.10, PyTorch 2.10, CUDA 12.6, hardware, seeds | C04 |

### Exploration Graph (`/trace`)
| File | Description |
|------|-------------|
| [exploration_tree.yaml](trace/exploration_tree.yaml) | 14-node research DAG with dead_end, decision, pivot types |

### Evidence (`/evidence`)
| File | Description |
|------|-------------|
| [README.md](evidence/README.md) | Index of 6 tables + 5 figures, evidence-to-claims mapping |
| [tables/](evidence/tables/) | Raw result tables (exact values to be filled after experiments) |
| [figures/](evidence/figures/) | Quantitative figure data (extracted after experiments) |
