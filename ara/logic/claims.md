# Claims — BVIF-Flood

## C01: Physical Sparsity Justification

- **Statement**: The flood depth field g(x,y) is inherently sparse — flooded pixels occupy 5–25% of the total scene area in urban flood contexts — making the "principal component (f) + sparse residual (g)" decomposition more physically justified for flood depth estimation than for its original hyperspectral pansharpening application.
- **Status**: proposed
- **Falsification criteria**: If a non-sparse model (f only, no L1 penalty on g) achieves comparable PSNR to the sparse model on at least 3 of 9 scenes, the sparsity justification is weakened. Test by comparing E01-f-only vs. E01-f+g configurations.
- **Proof**: E01 (ablation: f+g decomposition), E04 (flood coverage statistics)
- **Evidence basis**: Per-scene flood coverage statistics from the 9-scene Typhoon UAV dataset (paper_draft.md Table in §3.3). Physical reasoning: water only accumulates in topographic depressions.
- **Interpretation**: This claim establishes the core methodological motivation — that our framework is not an incidental transfer but a physically-grounded re-interpretation.
- **Dependencies**: C08 (Sparsity definition)
- **Tags**: [physical-motivation, sparsity, core-claim]

## C02: BVIF-Flood Architecture Completeness

- **Statement**: The BVIF-Flood architecture, comprising four sub-networks (μσ_ny, μσ_nz, μσ_f, μσ_g) with shared encoder, hydraulic degradation operator, and equivariant imaging prior, constitutes a complete Bayesian variational inference framework for multi-modal UAV flood depth super-resolution.
- **Status**: proposed
- **Falsification criteria**: If removing any single component (noise model, f network, g network, EI prior, hydraulic constraints) does not degrade performance measurably (>0.5 dB PSNR drop), that component is not essential. Tested via ablation study E01.
- **Proof**: E01, E02
- **Evidence basis**: Ablation results comparing full model vs. component-removed variants (paper_draft.md Table in §4.4). Architecture diagram in solution/architecture.md.
- **Interpretation**: The full framework is the sum of its parts — each component contributes non-trivially.
- **Dependencies**: C01, C03, C08
- **Tags**: [architecture, Bayesian-VI, core-claim]

## C03: Equivariant Prior Effectiveness

- **Statement**: The equivariant imaging (EI) prior, enforcing consistency under random rotations, flips, and cyclic translations, acts as effective self-supervised regularization that improves flood depth estimation accuracy by ≥1 dB PSNR compared to the same architecture without EI prior.
- **Status**: proposed
- **Falsification criteria**: If the EI prior adds <0.5 dB PSNR improvement, or if the improvement is not statistically significant (p > 0.05, paired t-test across 9 scenes), the EI prior does not provide meaningful regularization for this domain.
- **Proof**: E01 (f+g+n+EI vs. f+g+n ablation comparison), E03 (EI-only analysis)
- **Evidence basis**: Quantitative PSNR/SSIM difference between f+g+n and f+g+n+EI configurations. Qualitative visualization of EI consistency maps.
- **Interpretation**: The EI prior generalizes beyond its original hyperspectral domain to geometrically-structured flood scenes.
- **Dependencies**: C02, C06
- **Tags**: [equivariance, self-supervision, regularization]

## C04: Superiority Over Baselines

- **Statement**: BVIF-Flood outperforms five baseline methods — Bicubic+DEM-diff, U-Net, ResNet-SR, SRGAN, and Bayesian CNN (MC Dropout) — across PSNR, SSIM, RMSE, and MAE on the 9-scene Typhoon UAV dataset, while using fewer parameters (~8M) than U-Net and BCNN (~31M).
- **Status**: proposed
- **Falsification criteria**: If BVIF-Flood is not the top-ranked method in at least 3 of 4 accuracy metrics (PSNR, SSIM, RMSE, MAE), or if the improvement over the best baseline is <5% relative on PSNR, the performance advantage is not conclusive.
- **Proof**: E02 (main comparison experiment)
- **Evidence basis**: Main results table (paper_draft.md §4.3) showing metrics for all 6 methods. Parameter count comparison.
- **Interpretation**: BVIF-Flood achieves state-of-the-art performance at lower parameter count, suggesting architectural efficiency.
- **Dependencies**: C02, E02
- **Tags**: [benchmark, performance, comparison]

## C05: Uncertainty Calibration Superiority

- **Statement**: BVIF-Flood produces better-calibrated per-pixel uncertainty estimates than Bayesian CNN with MC Dropout, achieving PICP closer to the nominal 95% level (within ±3%) and narrower MPIW, as measured by reliability diagrams and calibration error.
- **Status**: proposed
- **Falsification criteria**: If BVIF-Flood's PICP deviates from 0.95 by >5%, or if its MPIW is wider than BCNN's at comparable PICP, the uncertainty estimates are poorly calibrated relative to the baseline.
- **Proof**: E03 (uncertainty calibration analysis)
- **Evidence basis**: Reliability diagrams, PICP/MPIW metrics, calibration curves (paper_draft.md §4.5).
- **Interpretation**: The Bayesian VI framework provides principled uncertainty estimates superior to the heuristic MC Dropout approach.
- **Dependencies**: C02, E03
- **Tags**: [uncertainty-quantification, calibration, Bayesian]

## C06: Hydraulic Constraint Effectiveness

- **Statement**: Replacing the abstract PSF/SRF degradation operators from the original EBVIF framework with physically-motivated hydraulic constraints (non-negativity, connectivity, max gradient) improves both accuracy (+0.5 dB PSNR) and physical consistency (lower non-negativity violation rate, higher connectivity score).
- **Status**: proposed
- **Falsification criteria**: If the hydraulic constraints provide <0.3 dB improvement and do not reduce physical consistency violations by >50% relative, they are not effective.
- **Proof**: E01 (full model vs. f+g+n+EI without hydraulic constraints), E05 (physical consistency analysis)
- **Evidence basis**: Ablation comparison with/without hydraulic constraints. Physical consistency metrics.
- **Interpretation**: Domain-specific physical constraints are a meaningful improvement over generic degradation models.
- **Dependencies**: C02, H05
- **Tags**: [physical-constraints, hydraulics, domain-adaptation]

## C07: Dataset Contribution

- **Statement**: The 9-scene Typhoon UAV multi-modal dataset (DOM, DSM, DEM, LiDAR point clouds at centimeter resolution, with derived flood depth ground truth) is, to the best of our knowledge, the first publicly available UAV dataset with co-registered multi-modal data specifically designed for flood depth estimation method development and benchmarking.
- **Status**: proposed
- **Falsification criteria**: If an existing public dataset matches or exceeds our data specifications (≥5 scenes, 4 modalities, cm-resolution, LiDAR depth ground truth) and was published before our release, this claim is invalid.
- **Proof**: E04 (dataset characterization), E02 (benchmark on dataset)
- **Evidence basis**: Comparison table of existing UAV flood datasets (Wienhold 2023, Blay 2024, Gebrehiwot 2022) vs. ours. Data statistics in paper_draft.md §3.3.
- **Interpretation**: The dataset fills a gap in the flood remote sensing community and can serve as a benchmark for future methods.
- **Dependencies**: None
- **Tags**: [dataset, benchmark, contribution]

## C08: Concept Definitions

- **Statement**: The key concepts — terrain trend (f), sparse floodwater residual (g), heteroscedastic observation noise (n_y, n_z), hydraulic degradation operator (H), and equivariant imaging prior (EI) — are formally well-defined with explicit mathematical notation, boundary conditions, and inter-concept relationships.
- **Status**: accepted (definitional)
- **Falsification criteria**: N/A — this is a definitional claim. Concepts are validated by their utility in supporting C01–C07.
- **Proof**: E01 (all components are exercised in ablation)
- **Evidence basis**: concepts.md with formal definitions; algorithm.md with mathematical formulation.
- **Interpretation**: Rigorous definitions ensure reproducibility and enable future extensions.
- **Dependencies**: None
- **Tags**: [definitions, formalism, reproducibility]
