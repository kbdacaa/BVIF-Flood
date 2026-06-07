# Solution Architecture — BVIF-Flood

## Component Graph

```
                    ┌──────────────────────────────────────────┐
                    │          UAV Multi-Modal Input            │
                    │  DOM (I: H×W×3)  DSM (S: H×W)  DEM (D: H/4×W/4) │
                    └──────────────┬───────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────┐
                    │         Stage 0: Preprocessing            │
                    │  - Upsample coarse DEM → H×W (bicubic)   │
                    │  - Concatenate [I, S, D_up] as input      │
                    │  - Normalize to [0, 1]                    │
                    └──────────────┬───────────────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                         │
┌─────────▼──────────┐  ┌─────────▼──────────┐  ┌─────────▼──────────┐
│  μσ_ny Network     │  │  μσ_nz Network     │  │  μσ_f Network      │
│  (CNNs_v1)         │  │  (CNNs_v2)         │  │  (CNNs_v1)         │
│  Input: [I, S]     │  │  Input: [I, S]     │  │  Input: [Ĩ, S̃]    │
│  Output: μ_ny, σ_ny│  │  Output: μ_nz, σ_nz│  │  Output: μ_f, σ_f  │
│  Channels: 4→64→1  │  │  Channels: 4→64→1  │  │  Channels: 4→64→1  │
└─────────┬──────────┘  └─────────┬──────────┘  └─────────┬──────────┘
          │                        │                         │
          │  n̂_y = μ_ny + ε⊙σ_ny  │  n̂_z = μ_nz + ε⊙σ_nz  │  f̂ = μ_f + ε⊙σ_f
          │                        │                         │
          ▼                        ▼                         ▼
    Ĩ = I - n̂_y              S̃ = S - n̂_z              f̂ (terrain trend)
          │                        │                         │
          └────────┬───────────────┘                         │
                   │                                         │
                   ▼                                         │
          r_y = Ĩ - R(f̂)   r_z = S̃ - f̂                      │
          (sparsity residuals)                               │
                   │                                         │
          ┌────────▼──────────┐                              │
          │  μσ_g Network     │                              │
          │  (CNNs_v1)        │                              │
          │  Input: [r_z, r_y]│                              │
          │  Output: μ_g, σ_g │                              │
          │  Channels: 4→64→1 │                              │
          └────────┬──────────┘                              │
                   │                                         │
                   │  ĝ = μ_g + ε⊙σ_g                       │
                   │                                         │
                   ▼                                         ▼
          ┌─────────────────────────────────────────────────────┐
          │              Fused Result: Ŵ = f̂ + ĝ               │
          │         (fine-resolution flood depth map)           │
          └────────────────────────┬────────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────────┐
          │              Hydraulic Degradation H                │
          │  - Non-negativity: ReLU(Ŵ)                           │
          │  - Connectivity verification                        │
          │  - Downsample to match D_c                          │
          │  - Compute reconstruction loss vs. observations     │
          └────────────────────────┬────────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────────┐
          │         Equivariant Imaging Prior (EI)              │
          │  - Sample random T ∈ G (rotation, flip, shift)      │
          │  - T·input → forward pass → T⁻¹·output              │
          │  - L_EI = ‖T⁻¹·Φ(T·input) − Φ(input)‖²            │
          └─────────────────────────────────────────────────────┘
```

## Data Flow Summary

1. **Preprocessing**: Coarse DEM is bicubically upsampled to match DOM/DSM resolution. All three modalities are concatenated as a 4-channel tensor [R, G, B, S] for network input (D_c is used primarily in the hydraulic degradation operator, not directly as network input).

2. **Noise Estimation (Pass 1a)**: Networks μσ_ny and μσ_nz estimate observation noise from raw inputs. These are lightweight CNNs (3 conv layers, 64 channels). Outputs are mean and log-variance via the reparameterization trick.

3. **Denoising**: Ĩ = I - n̂_y, S̃ = S - n̂_z. This is a hard subtraction (not probabilistic), providing clean inputs for the next stage.

4. **Terrain Trend Estimation (Pass 1b)**: Network μσ_f estimates f̂ from denoised inputs. f̂ captures the smooth topographic baseline.

5. **Sparsity Residual Computation**: r_y and r_z capture what remains after subtracting the terrain trend and render from the denoised observations.

6. **Flood Residual Estimation (Pass 1c)**: Network μσ_g estimates ĝ from sparsity residuals. ĝ should be sparse, non-negative, and localized to flooded regions.

7. **Fusion**: Ŵ = f̂ + ĝ, then apply ReLU for non-negativity.

8. **Hydraulic Degradation (Pass 1d)**: Apply hydraulic constraints and downsampling to produce predicted coarse DEM. Compute reconstruction losses.

9. **Equivariant Prior (Pass 2)**: Apply random transformation T to inputs, repeat steps 2–7, apply inverse transformation, and enforce consistency with Pass 1 result.

## Network Specifications

| Component | Architecture | Input Channels | Hidden Channels | Output Channels | Kernel |
|-----------|-------------|---------------|-----------------|-----------------|--------|
| μσ_ny | CNNs_v1 (3-layer) | 4 | 64 | 2 (= 2×1 for μ,σ) | 3×3 |
| μσ_nz | CNNs_v2 (3-layer, stride-2) | 4 | 64 | 2 (= 2×1 for μ,σ) | 3×3 |
| μσ_f | CNNs_v1 (3-layer) | 4 | 64 | 2 (= 2×1 for μ,σ) | 3×3 |
| μσ_g | CNNs_v1 (3-layer) | 4 | 64 | 2 (= 2×1 for μ,σ) | 3×3 |
| Degrade_H | BicubicDownsample + ReLU | N/A | N/A | N/A | N/A |

Total parameters: ~8M (all four CNNs combined)
