# Algorithm — BVIF-Flood

## Mathematical Formulation

### Bayesian Inverse Problem

Given observations I (DOM RGB), S (DSM), D_c (coarse DEM), infer the posterior distribution over the fine-resolution flood depth map W:

```
p(W | I, S, D_c) ∝ p(I, S | W, D_c) · p(W | D_c)
```

### Decomposition

```
W(x,y) = f(x,y) + g(x,y)
```

where:
- f: terrain trend (globally supported, smooth)
- g: floodwater residual (sparse, non-negative)
- n_y, n_z: heteroscedastic observation noise

### Likelihood (Reconstruction)

```
p(I, S | f, g, n_y, n_z, D_c) = N(I; R(f+g) + n_y, σ²_y·I) · N(S; f+g + n_z, σ²_z·I)
```

### Prior

```
p(f, g) = p(f) · p(g)
p(f) ∝ exp(-λ₁‖∇f‖²)                              # Smoothness prior on terrain
p(g) ∝ exp(-λ₂‖g‖₁) · 𝟙[g ≥ 0]                   # Sparse + non-negative prior on flood
p(n_y) = N(0, σ²_ny₀), p(n_z) = N(0, σ²_nz₀)    # Zero-mean Gaussian noise prior
```

### Variational Posterior

```
q(f, g, n_y, n_z | I, S) = q_φf(f|·) · q_φg(g|·) · q_φny(n_y|·) · q_φnz(n_z|·)
```

Each factor: q(c) = N(μ_c(I, S; φ_c), diag(σ²_c(I, S; φ_c)))

### ELBO

```
L(φ) = E_q[log p(I, S, D_c | f, g, n_y, n_z)]
     − KL(q(f|·)‖p(f))
     − KL(q(g|·)‖p(g))
     − KL(q(n_y|·)‖p(n_y))
     − KL(q(n_z|·)‖p(n_z))
```

### Total Loss

```
L_total = λ_recon · ‖I − R(f̂+ĝ) − n̂_y‖²
        + λ_recon · ‖S − (f̂+ĝ) − n̂_z‖²
        + λ_recon · ‖D_c − H_down(f̂)‖²
        + λ_kl · KL_ny + λ_kl · KL_nz
        + λ_sparse · ‖ĝ‖₁
        + λ_nonneg · ‖max(0, -ĝ)‖²
        + λ_smooth · ‖∇f̂‖²
        + λ_EI · ‖T⁻¹·Φ(T·I, T·S) − Φ(I, S)‖²
        + λ_hydr · [connectivity_penalty + gradient_penalty]
```

---

## Pseudocode

```python
def forward_pass(I, S, D_c, msfa_kernel, T=None, inference=False):
    """Single forward pass of BVIF-Flood.
    
    Args:
        I: DOM RGB image (B, 3, H, W)
        S: DSM (B, 1, H, W)  
        D_c: Coarse DEM (B, 1, H//4, W//4)
        T: Optional random transformation for EI prior
        inference: If True, skip EI pass and noise sampling
        
    Returns:
        f_est: Terrain trend estimate (B, 1, H, W)
        g_est: Flood residual estimate (B, 1, H, W)
        n_y_est, n_z_est: Noise estimates
        loss: Total loss (None if inference=True)
    """
    # ---- Pass 1: Primary estimation ----
    
    # 1. Estimate observation noise
    mu_ny_log, sigma_ny_log = mu_sigma_ny(I, S)
    mu_ny, sigma_ny = exp(mu_ny_log), exp(sigma_ny_log / 2)
    n_y_est = mu_ny + randn_like(mu_ny) * sigma_ny
    
    mu_nz_log, sigma_nz_log = mu_sigma_nz(I, S)
    mu_nz, sigma_nz = exp(mu_nz_log), exp(sigma_nz_log / 2)
    n_z_est = mu_nz + randn_like(mu_nz) * sigma_nz
    
    # 2. Denoise
    I_clean = I - n_y_est
    S_clean = S - n_z_est
    
    # 3. Estimate terrain trend f
    mu_f_log, sigma_f_log = mu_sigma_f(I_clean, S_clean)
    mu_f, sigma_f = exp(mu_f_log), exp(sigma_f_log / 2)
    f_est = mu_f + randn_like(mu_f) * sigma_f
    
    # 4. Compute sparsity residuals
    render_f = degrade_srf(f_est)  # Simulate RGB appearance of terrain
    r_y = I_clean - render_f       # RGB residual
    r_z = S_clean - f_est          # DSM residual
    
    # 5. Estimate flood residual g from sparsity
    mu_g_log, sigma_g_log = mu_sigma_g(r_z, r_y)
    mu_g, sigma_g = exp(mu_g_log), exp(sigma_g_log / 2)
    g_est = mu_g + randn_like(mu_g) * sigma_g
    
    # 6. Apply non-negativity
    g_est = relu(g_est)
    
    # 7. Fuse
    W_est = f_est + g_est
    
    if inference:
        return f_est, g_est, n_y_est, n_z_est, None
    
    # 8. Hydraulic degradation and reconstruction loss
    W_render = degrade_srf(W_est)
    loss_y = 0.5 * mse(I, W_render + n_y_est)
    
    W_down = degrade_bdm(W_est, msfa_kernel)  # Simulate coarse DEM
    loss_z = 0.5 * mse(S, W_est + n_z_est)
    
    # 9. KL divergence losses (shrink noise toward zero)
    sigma_0 = 1e-3
    loss_kl_ny = 0.5 * mean(
        log(sigma_ny) - log(sigma_0) + (sigma_0**2 + mu_ny**2) / sigma_ny**2
    )
    loss_kl_nz = 0.5 * mean(
        log(sigma_nz) - log(sigma_0) + (sigma_0**2 + mu_nz**2) / sigma_nz**2
    )
    
    # 10. Sparsity and physical constraint losses
    loss_sparse = l1_norm(g_est)
    loss_nonneg = mse(relu(-g_est), 0)
    loss_smooth = mse(gradient(f_est), 0)
    
    loss = loss_y + loss_z + loss_kl_ny + loss_kl_nz \
         + lambda_sparse * loss_sparse \
         + lambda_nonneg * loss_nonneg \
         + lambda_smooth * loss_smooth
    
    # ---- Pass 2: Equivariant Imaging Prior ----
    if T is not None:
        # Apply transformation
        I_T = T(I.detach())
        S_T = T(S.detach())
        D_T = T(D_c.detach())
        
        # Re-run estimation on transformed input (no gradient through T)
        f_T, g_T, _, _, _ = forward_pass(I_T, S_T, D_T, msfa_kernel, 
                                          T=None, inference=True)
        W_T = f_T + g_T
        
        # Inverse transform
        W_T_inv = T.inv(W_T)
        
        # Consistency loss: T⁻¹(Φ(T(x))) should equal Φ(x)
        loss_EI = 0.5 * mse(W_T_inv.detach(), f_est + g_est)
        loss += lambda_EI * loss_EI
    
    return f_est, g_est, n_y_est, n_z_est, loss


def transform(data, msfa_size=4, spatial_ratio=4):
    """Random geometric transformation: rotation, flip, shift."""
    if random() < 0.5:
        rn = randint(1, 3)
        data = rot90(data, rn, [2, 3])  # 90°, 180°, 270°
    if random() < 0.5:
        r = random()
        if r < 0.25: data = flip(data, [2])
        elif r < 0.5: data = flip(data, [3])
        elif r < 0.75: data = flip(flip(data, [2]), [3])
        else: data = flip(flip(data, [3]), [2])
    if random() < 0.5:
        i = randint(0, msfa_size * spatial_ratio - 1)
        j = randint(0, msfa_size * spatial_ratio - 1)
        data = roll(data, (i, j), (2, 3))
    return data
```

## Complexity Analysis

| Operation | Time Complexity | Space Complexity |
|-----------|----------------|-----------------|
| CNN forward (×4 sub-networks) | O(H·W·C_in·C_out·K²) | O(H·W·C_hidden) |
| Bicubic up/downsample | O(H·W) | O(H·W) |
| EI transform + reverse | O(H·W) | O(H·W) |
| Loss computation | O(H·W) | O(1) |
| **Total per forward pass** | O(H·W·64·64·9 × 4) ≈ O(147,456·H·W) | O(H·W·64) |
| **Inference (single pass)** | ~10s for 4096×4096 on A6000 | ~8 GB GPU memory |
| **Training (100 epochs × 7 scenes)** | ~8 hours on A6000 | ~12 GB GPU memory |
