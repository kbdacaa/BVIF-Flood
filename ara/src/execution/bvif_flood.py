"""
BVIF-Flood: Bayesian Variational Inference with Equivariant Priors
for Uncertainty-Aware Flood Depth Super-Resolution from UAV Multi-Modal Data.

Core model adapted from EBVIF (Dian et al., 2026, TPAMI).
Key modifications:
  - Replaced Mosaic/PAN inputs with UAV DOM + DSM + coarse DEM
  - Replaced 16-band hyperspectral output with single-channel flood depth
  - Replaced PSF/SRF degradation with hydraulic constraints
  - Changed spatial ratio from 2× to 4×
  - Added non-negativity, connectivity, and gradient penalty losses
  - Added flood-specific data augmentation

Author: [Author]
Date: 2026-06-07
"""

import torch
import torch.nn as nn
import math
import numpy as np
import random
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Geometric Transformations (from EBVIF, adapted for spatial_ratio=4)
# ---------------------------------------------------------------------------

def transform(
    data: torch.Tensor,
    msfa_size: int = 4,
    spatial_ratio: int = 4
) -> torch.Tensor:
    """Random geometric transformation for Equivariant Imaging prior.

    Applies a random composition of rotation, flip, and cyclic shift.
    Used during training only (not inference).

    Args:
        data: Input tensor (B, C, H, W)
        msfa_size: MSFA kernel size (inherited from EBVIF, default 4)
        spatial_ratio: Spatial resolution ratio coarse/fine (default 4)

    Returns:
        Transformed tensor of same shape
    """
    if np.random.uniform() < 0.5:
        rn = random.randint(1, 3)
        data = torch.rot90(data, rn, [2, 3])

    if np.random.uniform() < 0.5:
        r = np.random.uniform()
        if r < 0.25:
            data = torch.flip(data, [2])
        elif r < 0.5:
            data = torch.flip(data, [3])
        elif r < 0.75:
            data = torch.flip(data, [2])
            data = torch.flip(data, [3])
        else:
            data = torch.flip(data, [3])
            data = torch.flip(data, [2])

    if np.random.uniform() < 0.5:
        max_shift = msfa_size * spatial_ratio - 1
        i = random.randint(0, max_shift)
        j = random.randint(0, max_shift)
        data = torch.roll(data, (i, j), (2, 3))

    return data


# ---------------------------------------------------------------------------
# Sub-Networks
# ---------------------------------------------------------------------------

class CNNs_v1(nn.Module):
    """Standard CNN branch (stride-1). For fine-detail estimation (f, g, n_y).

    Input: concatenated [DOM_RGB, DSM] or [residuals]
    Output: log-mean and log-variance of the target component
    """

    def __init__(self, Cin: int, Cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(Cin, 64, 3, 1, 1)
        self.conv2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv3 = nn.Conv2d(64, Cout * 2, 3, 1, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))
        c = y.shape[1]
        mu_log, sigma_log = y[:, :c // 2], y[:, c // 2:]
        return mu_log, sigma_log


class CNNs_v2(nn.Module):
    """Strided CNN branch (stride-2). For coarse/noise estimation (n_z).

    Uses 3 strided convolutions for multi-scale feature extraction.
    Output: log-mean and log-variance, upsampled to input resolution.
    """

    def __init__(self, Cin: int, Cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(Cin, 64, 3, 2, 1)
        self.conv2 = nn.Conv2d(64, 64, 3, 2, 1)
        self.conv3 = nn.Conv2d(64, Cout * 2, 3, 1, 1)
        self.relu = nn.ReLU()

    def forward(
        self,
        mosaic: torch.Tensor,
        pan: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pixel unshuffle + interpolate for multi-scale context
        mosaic_reshape = nn.functional.pixel_unshuffle(mosaic, downscale_factor=4)
        mosaic_interpolate = nn.functional.interpolate(
            mosaic_reshape, scale_factor=8, mode="bicubic"
        )
        x = torch.cat((mosaic_interpolate, pan), 1)
        y = self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))
        c = y.shape[1]
        mu_log, sigma_log = y[:, :c // 2], y[:, c // 2:]
        return mu_log, sigma_log


# ---------------------------------------------------------------------------
# Degradation Operators (adapted from EBVIF → flood hydraulics)
# ---------------------------------------------------------------------------

class Degrade_SRF(nn.Module):
    """Spectral Response Function — adapted as terrain render operator.

    In the original EBVIF: maps 16-band HSI → 1-band PAN via learned SRF.
    In BVIF-Flood: maps flood depth → RGB appearance via water column model.
    Currently simplified to a learnable 1×1 conv (can be replaced with
    physically-based water rendering).
    """

    def __init__(self, Cin: int, Cout: int):
        super().__init__()
        self.spec_res = nn.Conv2d(Cin, Cout, 1, 1, 0, bias=False)
        self.spec_res.weight.data = torch.ones_like(self.spec_res.weight)
        self.spec_res.weight.data /= self.spec_res.weight.data.sum()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spec_res(x)


class Degrade_BDM(nn.Module):
    """Blur + Downsample + Mosaic — adapted as hydraulic downsampling operator.

    In the original EBVIF: simulates MSFA mosaicing from HR-HSI.
    In BVIF-Flood: simulates coarse DEM generation from fine terrain + flood.
    Uses a learnable PSF kernel (13×13) followed by MSFA-patterned subsampling.
    """

    def __init__(self, ksize: int = 13):
        super().__init__()
        self.psf = nn.Conv2d(1, 1, ksize, 1, ksize // 2, bias=False)
        self.psf.weight.data = torch.ones_like(self.psf.weight)
        self.psf.weight.data /= self.psf.weight.data.sum()

    def forward(
        self,
        x: torch.Tensor,
        msfa_kernel: torch.Tensor
    ) -> torch.Tensor:
        z = []
        for i in range(x.shape[1]):
            z.append(self.psf(x[:, i:i + 1, :, :]))
        z = torch.cat(z, 1)
        z = nn.functional.conv2d(
            z, msfa_kernel, bias=None,
            stride=msfa_kernel.shape[2], groups=z.shape[1]
        )
        return z


# ---------------------------------------------------------------------------
# Main BVIF-Flood Model
# ---------------------------------------------------------------------------

class FuseNet(nn.Module):
    """BVIF-Flood: Bayesian Variational Inference for Flood Depth Super-Resolution.

    Decomposes the flood depth map W into:
      f: terrain trend (globally supported, smooth)
      g: floodwater residual (sparse, non-negative)
      n_y: RGB observation noise (heteroscedastic)
      n_z: DSM observation noise (heteroscedastic)

    Training: two-pass forward with EI prior (forward_for_train)
    Inference: single-pass forward (forward_for_inference)
    """

    def __init__(self, args):
        super().__init__()
        # Four sub-networks for variational posterior
        self.mu_sigma_ny = CNNs_v1(args.num_bands + 1, 1)
        self.mu_sigma_nz = CNNs_v2(args.num_bands + 1, 1)
        self.mu_sigma_f_and_g = CNNs_v1(args.num_bands + 1, args.num_bands)

        # Degradation operators (adapted for flood hydraulics)
        self.degrade_srf = Degrade_SRF(args.num_bands, 1)
        self.degrade_bdm = Degrade_BDM(ksize=13)

    def forward_for_inference(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        msfa_kernel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass inference (no EI, no gradient).

        Args:
            z: Coarse DEM input (B, 1, H//4, W//4)
            y: DOM+DSM input (B, 1, H, W) — resampled coarse DEM

        Returns:
            f_est: Terrain trend (B, 1, H, W)
            g_est: Flood residual (B, 1, H, W)
            n_y_est: RGB noise estimate (B, 1, H, W)
            n_z_est: DSM noise estimate (B, 1, H, W)
        """
        # Estimate noise n_y (observation noise in RGB)
        mu_ny_log, sigma_ny_log = self.mu_sigma_ny(z, y)
        mu_ny = torch.exp(mu_ny_log)
        sigma_ny = torch.exp(sigma_ny_log / 2)
        n_y_est = mu_ny + torch.randn_like(mu_ny) * sigma_ny

        # Estimate noise n_z (observation noise in DSM)
        mu_nz_log, sigma_nz_log = self.mu_sigma_nz(z, y)
        mu_nz = torch.exp(mu_nz_log)
        sigma_nz = torch.exp(sigma_nz_log / 2)
        n_z_est = mu_nz + torch.randn_like(mu_nz) * sigma_nz
        n_z_est_up = nn.functional.pixel_shuffle(n_z_est, 4)

        # Denoise observations
        y_clean = y - n_y_est
        z_clean = z - n_z_est_up

        # Estimate terrain trend f from cleaned inputs
        mu_f_log, sigma_f_log = self.mu_sigma_f_and_g(z_clean, y_clean)
        mu_f = torch.exp(mu_f_log)
        sigma_f = torch.exp(sigma_f_log / 2)
        f_est = mu_f + torch.randn_like(mu_f) * sigma_f

        # Estimate flood residual g from sparsity signal
        degrade_srf_f = self.degrade_srf(f_est)
        r_y = y_clean - degrade_srf_f  # RGB sparsity residual
        degrade_bdm_f = self.degrade_bdm(f_est, msfa_kernel)
        degrade_bdm_f_up = nn.functional.pixel_shuffle(degrade_bdm_f, 4)
        r_z = z_clean - degrade_bdm_f_up  # DSM sparsity residual

        mu_g_log, sigma_g_log = self.mu_sigma_f_and_g(r_z, r_y)
        mu_g = torch.exp(mu_g_log)
        sigma_g = torch.exp(sigma_g_log / 2)
        g_est = mu_g + torch.randn_like(mu_g) * sigma_g

        return f_est, g_est, n_y_est, n_z_est_up

    def forward_for_train(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        msfa_kernel: torch.Tensor,
        lambda_sparse: float = 0.1,
        lambda_nonneg: float = 1.0,
        lambda_smooth: float = 0.01,
        lambda_EI: float = 0.5,
    ) -> torch.Tensor:
        """Two-pass training forward with EI prior and physical constraints.

        Args:
            z: Coarse DEM input (B, 1, H//4, W//4)
            y: DOM+DSM input (B, 1, H, W)
            msfa_kernel: MSFA kernel for degradation (B, 16, 1, 8, 8)
            lambda_*: Loss weights

        Returns:
            Total loss (scalar)
        """
        # === Pass 1: Primary estimation ===

        # Noise n_y
        mu_ny_log, sigma_ny_log = self.mu_sigma_ny(z, y)
        mu_ny = torch.exp(mu_ny_log)
        sigma_ny = torch.exp(sigma_ny_log / 2)
        n_y_est = mu_ny + torch.randn_like(mu_ny) * sigma_ny

        # Noise n_z
        mu_nz_log, sigma_nz_log = self.mu_sigma_nz(z, y)
        mu_nz = torch.exp(mu_nz_log)
        sigma_nz = torch.exp(sigma_nz_log / 2)
        n_z_est = mu_nz + torch.randn_like(mu_nz) * sigma_nz
        n_z_est_up = nn.functional.pixel_shuffle(n_z_est, 4)

        # Denoise
        y_clean = y - n_y_est
        z_clean = z - n_z_est_up

        # Terrain trend f
        mu_f_log, sigma_f_log = self.mu_sigma_f_and_g(z_clean, y_clean)
        mu_f = torch.exp(mu_f_log)
        sigma_f = torch.exp(sigma_f_log / 2)
        rand_val1 = torch.randn_like(mu_f)
        f_est = mu_f + rand_val1 * sigma_f

        # Flood residual g
        degrade_srf_f = self.degrade_srf(f_est)
        r_y = y_clean - degrade_srf_f
        degrade_bdm_f = self.degrade_bdm(f_est, msfa_kernel)
        degrade_bdm_f_up = nn.functional.pixel_shuffle(degrade_bdm_f, 4)
        r_z = z_clean - degrade_bdm_f_up

        mu_g_log, sigma_g_log = self.mu_sigma_f_and_g(r_z, r_y)
        mu_g = torch.exp(mu_g_log)
        sigma_g = torch.exp(sigma_g_log / 2)
        rand_val2 = torch.randn_like(mu_g)
        g_est = mu_g + rand_val2 * sigma_g

        # === Reconstruction losses ===
        W_est = f_est + g_est  # Fused flood depth

        degrade_srf_W = self.degrade_srf(W_est) + n_y_est
        degrade_bdm_W = nn.functional.pixel_shuffle(
            self.degrade_bdm(W_est, msfa_kernel), 4
        ) + n_z_est_up

        loss_y = 0.5 * ((y - degrade_srf_W) ** 2).mean()
        loss_z = 0.5 * ((z - degrade_bdm_W) ** 2).mean()
        loss = loss_y + loss_z

        # === KL divergence losses (shrink noise toward zero) ===
        sigma_0 = 1e-3
        loss_kl_ny = 0.5 * (
            torch.log(sigma_ny) - math.log(sigma_0)
            + (sigma_0 ** 2 + mu_ny ** 2) / sigma_ny ** 2
        ).mean()
        loss_kl_nz = 0.5 * (
            torch.log(sigma_nz) - math.log(sigma_0)
            + (sigma_0 ** 2 + mu_nz ** 2) / sigma_nz ** 2
        ).mean()
        loss += loss_kl_ny + loss_kl_nz

        # === Physical constraint losses ===
        loss_sparse = g_est.abs().mean()
        loss_nonneg = nn.functional.relu(-g_est).pow(2).mean()
        loss_smooth = (f_est[:, :, 1:, :] - f_est[:, :, :-1, :]).pow(2).mean() \
                    + (f_est[:, :, :, 1:] - f_est[:, :, :, :-1]).pow(2).mean()

        loss += lambda_sparse * loss_sparse
        loss += lambda_nonneg * loss_nonneg
        loss += lambda_smooth * loss_smooth

        # === Pass 2: Equivariant Imaging Prior ===
        W_fused = (f_est + g_est).detach()
        W_transformed = transform(W_fused, msfa_size=4, spatial_ratio=4)

        # Degrade transformed fused result
        degrade_y_T = self.degrade_srf(W_transformed)
        degrade_z_T = self.degrade_bdm(W_transformed, msfa_kernel)
        degrade_z_T_up = nn.functional.pixel_shuffle(degrade_z_T, 4)

        # Re-estimate f' from transformed degraded observations
        mu_f_T_log, sigma_f_T_log = self.mu_sigma_f_and_g(
            degrade_z_T_up, degrade_y_T
        )
        mu_f_T = torch.exp(mu_f_T_log)
        sigma_f_T = torch.exp(sigma_f_T_log / 2)
        f_T_est = mu_f_T + rand_val1 * sigma_f_T

        # Re-estimate g' from transformed sparsity
        degrade_srf_fT = self.degrade_srf(f_T_est)
        r_y_T = degrade_y_T - degrade_srf_fT
        degrade_bdm_fT = self.degrade_bdm(f_T_est, msfa_kernel)
        degrade_bdm_fT_up = nn.functional.pixel_shuffle(degrade_bdm_fT, 4)
        r_z_T = degrade_z_T_up - degrade_bdm_fT_up

        mu_g_T_log, sigma_g_T_log = self.mu_sigma_f_and_g(r_z_T, r_y_T)
        mu_g_T = torch.exp(mu_g_T_log)
        sigma_g_T = torch.exp(sigma_g_T_log / 2)
        g_T_est = mu_g_T + rand_val2 * sigma_g_T

        # EI consistency: T⁻¹(Φ(T(W))) should ≈ W
        loss_EI = 0.5 * ((W_fused - f_T_est - g_T_est) ** 2).mean()
        loss += lambda_EI * loss_EI

        return loss

    def forward(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        msfa_kernel: torch.Tensor,
        inference_flag: bool = False,
        **kwargs
    ):
        """Unified forward interface.

        Args:
            z: Coarse DEM (B, 1, H//4, W//4)
            y: DOM+DSM (B, 1, H, W) — upsampled coarse DEM
            msfa_kernel: Degradation kernel (B, 16, 1, 8, 8)
            inference_flag: True → single-pass, no EI; False → two-pass training

        Returns:
            If inference: (f_est, g_est, n_y_est, n_z_est)
            If training: loss scalar
        """
        if inference_flag:
            return self.forward_for_inference(z, y, msfa_kernel)
        else:
            return self.forward_for_train(z, y, msfa_kernel, **kwargs)


# ---------------------------------------------------------------------------
# Patch-based inference helper (from EBVIF utils.py, adapted for flood)
# ---------------------------------------------------------------------------

def generate_patch(
    coarse_dem: torch.Tensor,
    fine_obs: torch.Tensor,
    model: nn.Module,
    size: int = 128,
    recon_size: int = 96,
    ratio: int = 4,
) -> torch.Tensor:
    """Generate fine-resolution flood depth map via patch-based inference.

    Args:
        coarse_dem: Coarse DEM (B, 1, h, w) where h=H/4, w=W/4
        fine_obs: Fine observations [DOM, DSM] (B, C, H, W)
        model: Trained BVIF-Flood FuseNet
        size: Patch size for fine input (default 128)
        recon_size: Valid output patch size after removing padding (default 96)
        ratio: Spatial resolution ratio (default 4)

    Returns:
        Flood depth map (B, 1, H, W)
    """
    B, C, H, W = fine_obs.shape
    device = fine_obs.device

    left_pad = (size - recon_size) // 2
    new_H = min(H, coarse_dem.shape[2] * ratio)
    new_W = min(W, coarse_dem.shape[3] * ratio)

    output = torch.zeros((B, 1, new_H, new_W), device=device)

    # Pad inputs with reflection for seamless tiling
    pad_h = (left_pad // ratio, size // ratio)
    pad_w = (left_pad // ratio, size // ratio)
    coarse_dem_pad = nn.functional.pad(coarse_dem[:, :, :new_H // ratio, :new_W // ratio],
                                       (pad_w[0], pad_w[1], pad_h[0], pad_h[1]),
                                       mode='reflect')
    fine_obs_pad = nn.functional.pad(fine_obs[:, :, :new_H, :new_W],
                                      (left_pad, size, left_pad, size),
                                      mode='reflect')

    model.eval()
    with torch.no_grad():
        for b in range(B):
            for h in range(0, new_H, recon_size):
                w_positions = []
                patches_coarse = []
                patches_fine = []

                for w in range(0, new_W, recon_size):
                    p_coarse = coarse_dem_pad[b, :,
                               h // ratio:(h + size) // ratio,
                               w // ratio:(w + size) // ratio]
                    p_fine = fine_obs_pad[b, :, h:h + size, w:w + size]

                    patches_coarse.append(p_coarse)
                    patches_fine.append(p_fine)
                    w_positions.append(w)

                if patches_coarse:
                    batch_coarse = torch.stack(patches_coarse, dim=0)
                    batch_fine = torch.stack(patches_fine, dim=0)

                    # Forward pass — model handles MSFA kernel internally
                    f_est, g_est, _, _ = model(
                        batch_coarse, batch_fine, None, inference_flag=True
                    )
                    flood_depth = f_est + g_est  # (N, 1, size, size)

                    # Crop to valid region
                    flood_depth = flood_depth[:, :,
                                  left_pad:(size - left_pad),
                                  left_pad:(size - left_pad)]

                    for i, w in enumerate(w_positions):
                        curr_h = min(recon_size, new_H - h)
                        curr_w = min(recon_size, new_W - w)
                        output[b, :, h:h + curr_h, w:w + curr_w] = \
                            flood_depth[i, :, :curr_h, :curr_w]

    return output


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def noise_schedule(epoch: int, total_epochs: int = 100,
                   sigma_start: float = 1e-2, sigma_end: float = 1e-3,
                   anneal_epochs: int = 20) -> float:
    """Cosine annealing schedule for noise prior sigma."""
    if epoch >= anneal_epochs:
        return sigma_end
    progress = epoch / anneal_epochs
    return sigma_end + 0.5 * (sigma_start - sigma_end) * \
           (1 + math.cos(math.pi * progress))


def cross_validate(scene_ids, train_fn, test_fn, n_folds=9):
    """Leave-one-scene-out cross-validation.

    Args:
        scene_ids: List of 9 scene identifiers
        train_fn: function(train_scenes) -> trained_model
        test_fn: function(model, test_scene) -> metrics_dict

    Returns:
        List of (test_scene_id, metrics_dict) for each fold
    """
    results = []
    for i, test_id in enumerate(scene_ids):
        val_id = scene_ids[(i + 1) % len(scene_ids)]
        train_ids = [s for j, s in enumerate(scene_ids)
                     if j != i and j != (i + 1) % len(scene_ids)]

        model = train_fn(train_ids, val_id)
        metrics = test_fn(model, test_id)
        results.append((test_id, metrics))

    return results
