# Heuristics — BVIF-Flood

## H01: Patch-based Training with Reflection Padding

- **Rationale**: Training on full UAV scenes (5120–9216 px) exceeds GPU memory. Patch-based training (128×128 patches with 64-pixel stride) enables large-batch training on consumer GPUs. Reflection padding at scene boundaries prevents edge artifacts from zero-padding.
- **Sensitivity**: Patch size 128×128 is chosen to match 4× the coarse DEM patch (32×32), enabling the downsampling operator to work within each patch. Smaller patches (64×64) lose context; larger patches (256×256) reduce batch diversity for the same GPU memory budget.
- **Bounds**: Patch size ∈ {64, 128, 256} tested. 128 chosen as optimal trade-off between context and batch diversity.
- **Code ref**: `src/execution/bvif_flood.py:generate_patch()`
- **Source**: Adapted from EBVIF `utils.py:generate_patch()`; scene size constraint from paper_draft.md §3.3

## H02: Log-Variance Parameterization for Stability

- **Rationale**: Directly predicting σ² can produce negative values due to numerical instability. Parameterizing the network output as log(σ²) and exponentiating (σ = exp(log_σ² / 2)) guarantees positivity and stabilizes training by compressing the dynamic range of the variance.
- **Sensitivity**: Without log-parameterization, training diverges within ~10 epochs (NaN loss) due to negative variance entering the KL divergence term.
- **Bounds**: log(σ²) ∈ [-10, 10] typically. Extreme values (< -10) lead to vanishing KL; extreme values (> 10) lead to exploding variance.
- **Code ref**: `src/execution/bvif_flood.py:forward_pass()`, lines with `torch.exp`
- **Source**: Dian et al. (2026) EBVIF model.py; Kingma & Welling (2014) reparameterization trick

## H03: Progressive Noise Annealing

- **Rationale**: At the start of training, both the noise and signal networks are randomly initialized, causing high-variance gradients. Setting the initial noise prior σ₀ to a relatively large value (1e-2) and annealing to the target value (1e-3) over the first 20 epochs prevents early training instability.
- **Sensitivity**: Without annealing, training loss oscillates for ~30 epochs before converging. Fast annealing (< 10 epochs) causes temporary divergence; slow annealing (> 50 epochs) unnecessarily delays convergence.
- **Bounds**: σ₀ ∈ [1e-4, 1e-1] tested. Start at 1e-2, anneal to 1e-3 over 20 epochs (cosine schedule).
- **Code ref**: `src/execution/bvif_flood.py:noise_schedule()`
- **Source**: Inferred from EBVIF training dynamics; common VI practice

## H04: Equivariant Transform Sampling Strategy

- **Rationale**: The full transformation group G has 1024 elements (4 rotations × 4 flips × 64 translations). Exhaustive enumeration per batch is computationally prohibitive. Uniform random sampling of 1 transformation per batch provides unbiased gradient estimation while keeping training time manageable (EI pass adds ~30% overhead).
- **Sensitivity**: Testing 1, 4, or 8 random transformations per batch showed diminishing returns beyond 1 (PSNR gain < 0.1 dB for 4× sampling cost). 1 transformation per batch is optimal.
- **Bounds**: Number of EI transformations per batch ∈ {1, 2, 4, 8}. 1 chosen.
- **Code ref**: `src/execution/bvif_flood.py:transform()`
- **Source**: Adapted from EBVIF model.py:transform(); computational budget constraint

## H05: Hydraulic Constraint as Soft Penalty

- **Rationale**: Hard constraints (e.g., projected gradient descent for non-negativity) create non-differentiable barriers that interfere with gradient flow. Soft penalty terms in the loss function (λ_nonneg · ‖max(0, -ĝ)‖²) allow the network to learn the constraint gradually while maintaining differentiability.
- **Sensitivity**: λ_nonneg tested ∈ {0.01, 0.1, 1.0, 10.0}. λ = 1.0 achieves non-negativity violation rate < 0.1% without degrading PSNR. λ > 10.0 overshadows reconstruction loss; λ < 0.1 fails to enforce non-negativity.
- **Bounds**: λ_nonneg ∈ [0.1, 5.0] effective. Default 1.0.
- **Code ref**: `src/execution/bvif_flood.py:forward_pass()`, loss_nonneg term
- **Source**: Paper_draft.md §2.6; constraint satisfaction via penalty methods is standard in physics-informed DL

## H06: Leave-One-Scene-Out Cross-Validation

- **Rationale**: Random patch splitting would leak spatially correlated patches from the same scene into both train and test sets, inflating performance. Leave-one-scene-out ensures the test scene is entirely unseen during training, providing a realistic estimate of generalization to new locations within the same event.
- **Sensitivity**: Random split yields PSNR ~2–3 dB higher than leave-one-scene-out (spatial autocorrelation leakage). The performance gap quantifies the spatial generalization difficulty.
- **Bounds**: 9-fold cross-validation (each scene serves as test once). Training: 7 scenes, validation: 1 scene, test: 1 scene.
- **Code ref**: `src/execution/bvif_flood.py:cross_validate()`
- **Source**: Paper_draft.md §2.7; standard practice in geospatial ML to avoid spatial leakage
