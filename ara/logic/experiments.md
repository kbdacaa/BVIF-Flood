# Experiments — BVIF-Flood

## E01: Ablation Study — Component Contributions

- **Verifies**: C01 (sparsity justification), C02 (architecture completeness), C03 (EI prior effectiveness), C06 (hydraulic constraints)
- **Setup**: Train on 7 scenes, validate on 1 scene, test on 1 hold-out scene (08_EP_Park_River). All variants use identical random seed (42), optimizer (Adam, lr=1e-4), batch size (16), and epoch budget (100).
- **Procedure**: Train six progressively more complete configurations:
  1. f only (no sparse residual g, no noise model, no EI, no hydraulic constraints)
  2. f + g (add sparse residual, no noise model)
  3. f + g + n (add heteroscedastic noise model)
  4. f + g + n + EI (add equivariant prior)
  5. f + g + n + EI + Hydraulic (full model)
  6. Full model without EI (isolate EI contribution as control)
- **Metrics**: PSNR↑, SSIM↑, RMSE↓ (accuracy); CRPS↓, PICP, MPIW (uncertainty, where applicable)
- **Expected outcome**: Each added component should improve PSNR by ≥0.5 dB. The largest single gain is expected from adding g (sparsity: f→f+g, ~2–3 dB). EI prior is expected to contribute ≥1 dB. Hydraulic constraints expected to contribute ≥0.5 dB and improve physical consistency metrics (non-negativity violation rate, connectivity score).
- **Baselines**: f-only configuration as internal baseline
- **Dependencies**: E02 (main comparison) should be run first to establish that the full model works

## E02: Main Comparison — BVIF-Flood vs. Five Baselines

- **Verifies**: C04 (superiority over baselines), C07 (dataset as benchmark)
- **Setup**: Leave-one-scene-out cross-validation across all 9 scenes. For each fold: train on 7 scenes, validate on 1, test on 1. All methods trained with identical data splits, augmentation, and hardware.
- **Procedure**:
  1. Train each method on the 7-scene training set
  2. Early stopping on validation PSNR (patience=20 epochs)
  3. Test on the hold-out scene: compute PSNR, SSIM, RMSE, MAE per scene
  4. Aggregate: mean ± std across 9 folds
  5. Statistical significance: paired t-test (α=0.05, Bonferroni-corrected) comparing BVIF-Flood vs. each baseline
- **Metrics**: PSNR↑, SSIM↑, RMSE↓ (cm), MAE↓ (cm), inference time (s/km²), parameter count
- **Expected outcome**: BVIF-Flood should rank first in ≥3 of 4 accuracy metrics. Improvement over best baseline (expected: BCNN) should be ≥5% relative on PSNR. BVIF-Flood should use fewer parameters (~8M) than U-Net and BCNN (~31M).
- **Baselines**: (1) Bicubic+DEM-diff, (2) U-Net, (3) ResNet-SR, (4) SRGAN, (5) BCNN (MC Dropout, T=30 samples)
- **Dependencies**: Requires pretrained weights from E01 (full model configuration)

## E03: Uncertainty Quantification Analysis

- **Verifies**: C05 (uncertainty calibration superiority)
- **Setup**: Using the full BVIF-Flood model and BCNN baseline trained in E02, generate per-pixel mean and variance predictions for all 9 test scenes.
- **Procedure**:
  1. Generate predictive distributions: BVIF-Flood (single forward pass, μ and σ from network), BCNN (T=30 MC Dropout samples)
  2. Compute calibration curve: bin predictions by predicted confidence, compute observed coverage per bin
  3. Compute Expected Calibration Error (ECE)
  4. Compute PICP and MPIW at nominal 95% level
  5. Compute CRPS (proper scoring rule)
  6. Qualitative: visualize uncertainty maps overlaid on DOM, identify high-uncertainty regions (shadowed, specular, boundary)
- **Metrics**: ECE↓, PICP (target: 0.95 ± 0.03), MPIW↓, CRPS↓, reliability diagram
- **Expected outcome**: BVIF-Flood ECE should be lower than BCNN ECE. BVIF-Flood PICP should be closer to 0.95. BVIF-Flood MPIW should be narrower than BCNN at comparable PICP. High-uncertainty regions should visually correspond to challenging scene features (water-land boundaries, shadows, specular reflections).
- **Baselines**: BCNN (MC Dropout, T=30) — the only baseline providing uncertainty estimates
- **Dependencies**: E02 results from BVIF-Flood and BCNN

## E04: Dataset Characterization and Statistical Analysis

- **Verifies**: C07 (dataset contribution), C01 (flood sparsity statistics)
- **Setup**: Analyze all 9 scenes without model training. Compute per-scene statistics to characterize the dataset and validate the sparsity assumption.
- **Procedure**:
  1. Compute flood coverage ratio ρ per scene from LiDAR-derived ground truth
  2. Compute terrain complexity metrics: slope distribution, curvature, TPI (Topographic Position Index)
  3. Compute inter-modal correlation: DSM-DEM agreement (R²), DOM-DSM texture correlation
  4. Compare with existing UAV flood datasets (Wienhold 2023, Blay 2024) in a comparison table
  5. Establish train/val/test split rationale (geographic diversity, flood coverage balance)
- **Metrics**: ρ per scene, slope mean±std, R²(DSM, DEM), dataset comparison table
- **Expected outcome**: Flood coverage ρ should range 5–25% across scenes (validating sparsity). Terrain complexity should vary substantially (low for farmland, high for urban high-rise). Our dataset should have more modalities (4 vs. typically 2) than existing public datasets.
- **Baselines**: Wienhold et al. (2023) Hurricane Zeta dataset; Blay et al. (2024) Hurricane Matthew dataset
- **Dependencies**: None — uses only raw data and derived ground truth, no model training

## E05: Physical Consistency Evaluation

- **Verifies**: C06 (hydraulic constraint effectiveness)
- **Setup**: Compare the physical consistency of flood depth predictions from BVIF-Flood (full model) vs. a version without hydraulic constraints vs. baselines.
- **Procedure**:
  1. For each method's predictions on the 9 test folds, compute:
     a. Non-negativity violation rate: fraction of pixels with predicted depth < 0
     b. Connectivity score: for each ground-truth flooded depression, are predicted flooded pixels connected?
     c. Gradient violation rate: fraction of flooded pixels where |∇(f+g)| > max_slope (0.3 for urban)
  2. Compute per-scene and aggregate statistics
- **Metrics**: Non-negativity violation rate↓, connectivity score↑, gradient violation rate↓
- **Expected outcome**: Full BVIF-Flood should have near-zero non-negativity violations (hydraulic constraint enforces g ≥ 0). Connectivity score should be higher than baselines. Gradient violations should be lower.
- **Baselines**: All methods from E02, plus BVIF-Flood without hydraulic constraints (from E01)
- **Dependencies**: E01 (ablation), E02 (main comparison)

## E06: Computational Efficiency Benchmark

- **Verifies**: C02 (practical deployability), C04 (parameter efficiency)
- **Setup**: Benchmark all methods on identical hardware (single NVIDIA A6000 GPU, Intel Xeon CPU).
- **Procedure**:
  1. Measure inference time for varying scene sizes: 512×512, 1024×1024, 2048×2048, 4096×4096 pixels
  2. Measure GPU memory usage at each size
  3. Count parameters and FLOPs for each method
  4. Report training time (wall clock) for 100 epochs on 7-scene dataset
- **Metrics**: Inference time (s), GPU memory (GB), parameters (M), FLOPs (G), training time (h)
- **Expected outcome**: BVIF-Flood should be faster than MIKE+ (hours→seconds for 1 km²) but slower than U-Net (~10s vs ~0.5s). BVIF-Flood should use fewer parameters than U-Net/BCNN (~8M vs ~31M). Training should complete within 12 hours on single GPU.
- **Baselines**: All methods from E02; MIKE+ hydraulic model as reference (not trained, run time only)
- **Dependencies**: E02 models trained
