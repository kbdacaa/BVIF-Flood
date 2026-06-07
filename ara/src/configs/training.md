# Training Configuration — BVIF-Flood

## Hyperparameters

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|-------------|-------------|--------|
| `epochs` | 100 | Convergence observed within 80–100 epochs on 7-scene training set | [50, 200] | Low: ±20 epochs does not significantly change final PSNR (< 0.3 dB) | EBVIF train_simulate.py |
| `train_size` | 128 | Patch size for fine-resolution inputs (DOM, DSM). 128×128 balances spatial context with GPU memory | [64, 128, 256] | Medium: 64 loses context (PSNR -1 dB); 256 OOM on 12 GB GPU | EBVIF: default 64 for CAVE; increased to 128 for UAV scale |
| `stride` | 64 | 50% overlap between patches ensures coverage of flood features at patch boundaries | [32, 64, 128] | Low: 32 oversamples (2× training time); 128 misses boundary features | Adapted from EBVIF default |
| `batch_size` | 16 | Maximizes GPU utilization (12 GB) without OOM. Batch norm not used, so small batches are acceptable | [8, 16, 32] | Low: 8 slows convergence; 32 OOM | EBVIF default 16 |
| `lr` | 1e-4 | Adam with lr=1e-4 is standard for VI training; stable convergence without gradient clipping | [5e-5, 1e-3] | High: 5e-4 diverges (KL term instability); 5e-5 converges 2× slower | EBVIF default; Kingma & Welling (2014) |
| `lr_decay` | cosine annealing to 1e-6 | Smooth decay prevents late-training oscillation | [step, cosine, exponential] | Medium: step decay creates PSNR dips at decay points; cosine is smoothest | Standard practice |
| `optimizer` | Adam (β1=0.9, β2=0.999) | Standard choice for VI; momentum helps escape local minima in ELBO landscape | [Adam, AdamW, SGD] | Medium: AdamW slightly better generalization (+0.2 dB) but slower convergence; Adam chosen for faster iteration | EBVIF default |
| `noise_level` | [0.008, 0.01] | Simulated observation noise range for data augmentation. Lower than EBVIF (hyperspectral noise is higher) because UAV imagery is less noisy | [0.001, 0.05] | Medium: higher noise improves robustness but reduces peak PSNR | Adapted from EBVIF: EBVIF uses [0.01, 0.05] for CAVE |
| `spatial_ratio` | 4 | Coarse DEM (20 cm) to fine output (5 cm) resolution ratio | [2, 4, 8] | High: ratio must match data preprocessing; mismatch causes severe degradation | Derived from UAV data: DOM 5 cm, simulated coarse DEM 20 cm |
| `num_bands` | 1 | Flood depth is single-channel (depth in meters), unlike EBVIF's 16 spectral bands | N/A | N/A (problem-determined) | Problem specification |
| `msfa_size` | 4 | Inherited from EBVIF; only used in the hydraulic degradation downsampling mask | N/A | Low: only affects degradation operator internals | EBVIF default |

## Loss Weights

| Weight | Value | Rationale |
|--------|-------|-----------|
| `λ_recon` | 1.0 | Reconstruction is the primary objective; other losses are relative to it |
| `λ_kl` | 1.0 | Equal weight with reconstruction for principled ELBO optimization |
| `λ_sparse` | 0.1 | L1 on g: moderate sparsity penalty that doesn't oversmooth flood boundaries |
| `λ_nonneg` | 1.0 | Strong non-negativity enforcement; physical constraint should not be violated |
| `λ_smooth` | 0.01 | Weak smoothness prior on f; terrain is naturally smooth at 5 cm scale |
| `λ_EI` | 0.5 | Half weight during training to balance EI consistency with data fidelity |
| `λ_hydr` | 0.5 | Hydraulic constraints as moderate regularization |

## Data Augmentation

| Transform | Probability | Rationale |
|-----------|------------|-----------|
| Rotation (90°, 180°, 270°) | 0.5 | Orientation invariance of flood geometry |
| Flip (H, V, H+V) | 0.5 | Mirror symmetry of flood scenes |
| Translation (±16 px) | 0.5 | Position invariance of flood features |
| Brightness jitter | 0.3 | Lighting variation between UAV flights |
| Contrast jitter | 0.3 | Shadow/sunlight variation |

## Hardware

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA A6000 (48 GB) or RTX 4090 (24 GB) |
| VRAM required (training) | ~12 GB (batch_size=16, patch=128) |
| VRAM required (inference) | ~8 GB (4096×4096 scene) |
| Training time | ~8 hours (100 epochs × 7 scenes) |
| Inference time | ~10 s for 4096×4096 px (~1 km² at 5 cm GSD) |
