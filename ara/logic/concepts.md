# Concepts — BVIF-Flood

## C01: Terrain Trend (f)

- **Notation**: f(x, y) ∈ ℝ₊, defined on the fine-resolution spatial grid Ω_H = {0, ..., H-1} × {0, ..., W-1}
- **Definition**: The smooth, low-frequency component representing the bare-earth ground surface elevation at the target fine resolution (5 cm GSD). f captures large-scale topographic features (hills, valleys, slopes) but not local structures (buildings, trees, floodwater).
- **Boundary conditions**: f(x,y) ≥ 0 (elevation is non-negative relative to local datum). f is globally supported — nonzero at all pixels. f is approximately smooth: ‖∇f‖₂ ≤ C₁, where C₁ is the maximum natural terrain gradient (~0.3 for urban terrain).
- **Related concepts**: C02 (Sparse Floodwater Residual g), C06 (Hydraulic Degradation Operator H)

## C02: Sparse Floodwater Residual (g)

- **Notation**: g(x, y) ∈ ℝ₊, defined on the fine-resolution spatial grid Ω_H
- **Definition**: The sparse, non-negative floodwater depth at each pixel. g(x,y) > 0 only in flooded regions (typically 5–25% of pixels). g(x,y) = 0 everywhere else. The sparsity is a physical constraint: water only accumulates in topographic depressions.
- **Boundary conditions**: g(x,y) ≥ 0 (non-negativity). ‖g‖₀ ≪ |Ω_H| (sparsity constraint: most pixels have zero flood depth). g(x,y) ≤ g_max ≈ 3.0 m (maximum plausible urban flood depth for this event). Within each connected water body, g varies smoothly: ‖∇g‖₂ ≤ C₂, where C₂ ≪ C₁ (water surface is nearly flat).
- **Related concepts**: C01 (Terrain Trend f), C03 (Heteroscedastic Noise n), C05 (Equivariant Imaging Prior)

## C03: Heteroscedastic Observation Noise (n_y, n_z)

- **Notation**: n_y(x,y) ~ N(μ_ny(x,y), σ²_ny(x,y)) for RGB observations; n_z(x,y) ~ N(μ_nz(x,y), σ²_nz(x,y)) for DSM observations
- **Definition**: Pixel-dependent Gaussian noise modeling observation errors. In RGB (n_y): shadows, specular reflections on water, SfM texture artifacts. In DSM (n_z): SfM reconstruction errors at textureless surfaces (water, shadowed areas), multi-path errors near buildings.
- **Boundary conditions**: σ_ny, σ_nz > 0 (variances must be positive). Mean noise tends toward zero: E[n] = μ → 0 (unbiased estimator). Noise variance is spatially correlated with scene properties: higher σ in shadowed regions, water surfaces, and building edges.
- **Related concepts**: C02 (Sparse Floodwater Residual g), C04 (Variational Posterior)

## C04: Variational Posterior q(f, g, n_y, n_z | I, S, D)

- **Notation**: q_φ(f, g, n_y, n_z | I, S, D) = q(f|I,S,D; φ_f) · q(g|I,S,D; φ_g) · q(n_y|I,S; φ_ny) · q(n_z|I,S; φ_nz)
- **Definition**: The factorized approximate posterior distribution over the four latent variables, parameterized by neural network weights φ = {φ_f, φ_g, φ_ny, φ_nz}. Each factor is a diagonal Gaussian: q(c|·) = N(μ_c(·; φ_c), diag(σ²_c(·; φ_c))), where μ_c and σ²_c are outputs of sub-network φ_c.
- **Boundary conditions**: Each q(c|·) must be a valid probability distribution (integrates to 1, non-negative density). The mean-field factorization assumes conditional independence between components given observations — justified by the distinct physical roles of terrain, water, and noise.
- **Related concepts**: C01 (f), C02 (g), C03 (n), C07 (Evidence Lower Bound)

## C05: Equivariant Imaging (EI) Prior

- **Notation**: L_EI = E_{T~G}[ ‖T⁻¹ · Φ(T·I, T·S, T·D; φ) − Φ(I, S, D; φ)‖² ]
- **Definition**: A self-supervised consistency loss that enforces the fused flood depth map to be invariant under geometric transformations T from group G. The group G includes 90° rotations, horizontal/vertical flips, and cyclic translations by multiples of the spatial ratio. The prior does not require ground truth depth — it only requires that the network output transforms equivariantly with the input.
- **Boundary conditions**: T must be a bijection on the spatial grid (invertible). The composition T⁻¹·T = identity must hold exactly. The transformation group size |G| = 4 (rotations) × 4 (flip combinations) × 64 (translations) = 1024 possible transformations; we sample uniformly during training.
- **Related concepts**: C02 (Sparse Floodwater Residual g), C01 (Terrain Trend f)

## C06: Hydraulic Degradation Operator (H)

- **Notation**: H(f+g; D_c) = [Downsample_terrain, Flood_constrained_observation]
- **Definition**: The forward operator mapping the latent flood depth (f+g) to the observed coarse DEM D_c. Unlike the PSF/SRF operators in Dian et al. (2026), H incorporates hydraulic constraints: (1) Downsample_terrain: bicubic downsampling of f from fine to coarse resolution, (2) Non-negativity mask: (f+g)(x,y) ≥ D_c_up(x,y) — water surface must be above terrain, (3) Connectivity: flooded pixels must be hydraulically connected to a water source.
- **Boundary conditions**: H is non-invertible (many fine f+g maps map to the same coarse D_c). H is differentiable (enables gradient-based training). H preserves non-negativity: H(f+g)(x,y) ≥ 0.
- **Related concepts**: C01 (f), C02 (g), H05 (Hydraulic Constraints implementation)

## C07: Evidence Lower Bound (ELBO)

- **Notation**: L_ELBO = E_q[log p(I, S, D | f, g, n_y, n_z)] − KL(q(f,g,n_y,n_z|·) ‖ p(f,g,n_y,n_z))
- **Definition**: The variational objective maximized during training. The first term is the expected log-likelihood (reconstruction quality under the hydraulic degradation model). The second term is the KL divergence between the approximate posterior and the prior, which regularizes the latent variables toward physically plausible values (μ_n → 0, σ_n → σ₀ for noise components).
- **Boundary conditions**: L_ELBO ≤ log p(I, S, D) (lower bound property). KL divergence is always non-negative. The reparameterization trick (Kingma & Welling, 2014) is used for gradient estimation.
- **Related concepts**: C04 (Variational Posterior), C06 (Hydraulic Degradation Operator)

## C08: Flood Coverage Ratio (ρ)

- **Notation**: ρ = |{x,y : g(x,y) > ε}| / |Ω_H|, where ε ≈ 1 cm (depth threshold distinguishing floodwater from ground)
- **Definition**: The fraction of scene pixels with positive flood depth, quantifying the physical sparsity of floodwater. In the Typhoon UAV dataset, ρ ranges from 6% (road corridor + vegetation) to 25% (reservoir scene).
- **Boundary conditions**: 0 < ρ < 1. For urban flood scenes, typically ρ ∈ [0.02, 0.30]. Higher ρ values correspond to flatter terrain (e.g., agricultural fields) or proximity to water bodies. ρ is a scene-level property, not a pixel-level property.
- **Related concepts**: C02 (Sparse Floodwater Residual g)
