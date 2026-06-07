# Model Configuration — BVIF-Flood

## Architecture Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `input_channels` | 4 | [DOM_R, DOM_G, DOM_B, DSM] concatenated |
| `output_channels` | 1 | Flood depth (single-channel, meters) |
| `hidden_channels` | 64 | Channels in each Conv2D layer of sub-networks |
| `kernel_size` | 3 | Convolution kernel spatial extent |
| `num_conv_layers` | 3 | Depth of each sub-network (conv1 → conv2 → conv3) |
| `noise_prior_sigma_0` | 1e-3 | Target noise standard deviation (shrunken toward zero) |
| `noise_prior_sigma_init` | 1e-2 | Initial noise standard deviation (annealed to sigma_0) |

## Sub-Network Specifications

### μσ_ny (RGB Noise Estimator)
- Architecture: CNNs_v1 (standard convolutions, stride=1)
- Input: [I (B,3,H,W), S (B,1,H,W)] → Concatenated (B,4,H,W)
- Conv1: 4→64, 3×3, stride=1, padding=1, ReLU
- Conv2: 64→64, 3×3, stride=1, padding=1, ReLU
- Conv3: 64→2, 3×3, stride=1, padding=1 → [μ_ny_log, σ²_ny_log]
- Parameters: 4×64×9 + 64×64×9 + 64×2×9 ≈ 40K

### μσ_nz (DSM Noise Estimator)
- Architecture: CNNs_v2 (strided convolutions, stride=2)
- Input: same as μσ_ny (B,4,H,W)
- Conv1: 4→64, 3×3, stride=2, padding=1, ReLU → (B,64,H/2,W/2)
- Conv2: 64→64, 3×3, stride=2, padding=1, ReLU → (B,64,H/4,W/4)
- Conv3: 64→2, 3×3, stride=2, padding=1 → [μ_nz_log, σ²_nz_log] → upsample to (B,2,H,W)
- Parameters: ~40K

### μσ_f (Terrain Trend Estimator)
- Architecture: CNNs_v1 (standard convolutions, stride=1)
- Input: [Ĩ (B,3,H,W), S̃ (B,1,H,W)] → (B,4,H,W)
- Conv1: 4→64, 3×3, stride=1, padding=1, ReLU
- Conv2: 64→64, 3×3, stride=1, padding=1, ReLU
- Conv3: 64→2, 3×3, stride=1, padding=1 → [μ_f_log, σ²_f_log]
- Parameters: ~40K

### μσ_g (Flood Residual Estimator)
- Architecture: CNNs_v1 (standard convolutions, stride=1)
- Input: [r_z (B,1,H,W), r_y (B,3,H,W)] → (B,4,H,W)
- Conv1: 4→64, 3×3, stride=1, padding=1, ReLU
- Conv2: 64→64, 3×3, stride=1, padding=1, ReLU
- Conv3: 64→2, 3×3, stride=1, padding=1 → [μ_g_log, σ²_g_log]
- Parameters: ~40K

### Hydraulic Degradation (Non-learnable)
- Downsample: Bicubic interpolation (4× reduction)
- Non-negativity: ReLU(W_est)
- Connectivity: Breadth-first search from known water source pixels

## Total Model Statistics

| Metric | Value |
|--------|-------|
| Total parameters | ~160K (4 × 40K sub-networks) |
| Trainable parameters | ~160K |
| Non-trainable parameters | 0 (hydraulic degradation is non-parametric) |
| Model size (fp32) | ~0.6 MB |
| FLOPs per forward pass (128×128 input) | ~0.5 GFLOPs |
| Peak GPU memory (training, bs=16) | ~4 GB |
