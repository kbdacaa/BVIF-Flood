# Table 3: 9-Fold Cross-Validation Results (Real UAV nDSM, 4x SR)

**Source**: paper_draft.md §4.4 | **Status**: ✅ Complete
**Claims verified**: C04 (superiority over baselines)

| Method | Parameters | PSNR (dB) | vs. U-Net | Efficiency (PSNR/K) |
|--------|-----------|-----------|-----------|---------------------|
| Bicubic + DEM-diff | 0 | 5.68 ± 0.46 | -32.84 | — |
| f+g compact | 77,000 | 37.84 ± 6.32 | -0.68 | 0.49 |
| ResNet-SR | 200,000 | 39.51 ± 6.75 | +0.99 | 0.20 |
| U-Net | 324,000 | 38.52 ± 5.73 | baseline | 0.12 |
| **f+g Large** | **302,000** | **44.89 ± 7.87** | **+6.37** | 0.15 |

Per-scene PSNR (f+g Large / U-Net):
| Scene | Type | f+g Large | U-Net | Δ |
|-------|------|-----------|-------|---|
| 01 Highrise WaterA | Urban | 43.1 | 40.5 | +2.6 |
| 02 Highrise WaterB | Urban | 52.9 | 41.2 | +11.7 |
| 03 Road TreesA | Road | 49.6 | 40.2 | +9.5 |
| 04 Road TreesB | Road | 41.0 | 40.8 | +0.2 |
| 05 Road TreesC | Road | 49.0 | 40.9 | +8.2 |
| 06 Farmland | Agri | 51.5 | 39.1 | +12.4 |
| 07 Reservoir | Water | 46.0 | 43.6 | +2.4 |
| 08 Park River | Park | 45.6 | 37.5 | +8.1 |
| 09 Town River | Town | 25.2 | 22.9 | +2.2 |

Experimental conditions: 4× SR (200→50 cm), 15 epochs, Adam lr=1e-4, cosine annealing, NVIDIA A6000 GPU.
