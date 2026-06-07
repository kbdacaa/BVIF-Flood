"""
True ablation study: f-only vs f+g vs f+g+n architectures.
Target: REAL nDSM (DSM - DEM) from UAV measurements.
Each variant has structurally different model architecture.

Usage:
  python run_ablation.py --variant f_only --gpu 0 --epochs 50
  python run_ablation.py --variant f_g --gpu 1 --epochs 50
  python run_ablation.py --variant f_g_n --gpu 2 --epochs 50
"""
import os, sys, argparse, json, time, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tqdm

PROJECT_ROOT = Path(r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文")
DATA_ROOT = Path(r"D:\project\LarNO\Larno-Unzip\2025年台风" + "“桦加沙”广东沿海风毁与内涝灾害无人机多模态遥感_V1\数据")
EXP_ROOT = PROJECT_ROOT / "exp" / "ablation"
EXP_ROOT.mkdir(exist_ok=True, parents=True)

SCENES = [
    "01_YJ_Highrise_WaterA", "02_YJ_Highrise_WaterB",
    "03_YJ_Road_TreesA", "04_YJ_Road_TreesB", "05_YJ_Road_TreesC",
    "06_YJ_Farmland", "07_YJ_Reservoir",
    "08_EP_Park_River", "09_EP_Town_River"
]

HP = {'spatial_ratio': 4, 'train_size': 128, 'stride': 64, 'batch_size': 16,
      'lr': 1e-4, 'num_bands': 1, 'msfa_size': 4}

# ================================================================
# Data loading (from run_experiments.py, PIL-based for NumPy 2.x)
# ================================================================
def read_tiff(path):
    import cv2
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is not None and arr.ndim >= 2:
        return arr.astype(np.float32)
    from PIL import Image
    return np.array(Image.open(str(path))).astype(np.float32)

def load_scene(scene_name):
    """Load DEM, DSM, compute REAL nDSM target."""
    d = DATA_ROOT / scene_name
    dem = read_tiff(d / "dem.tif")
    dsm = read_tiff(d / "dsm.tif")
    h_min = min(dem.shape[0], dsm.shape[0])
    w_min = min(dem.shape[1], dsm.shape[1])
    dem, dsm = dem[:h_min, :w_min], dsm[:h_min, :w_min]

    # REAL target: nDSM = everything above bare earth
    ndsm = dsm - dem
    ndsm_norm = ndsm / (np.abs(ndsm).max() + 1e-8)
    ndsm_norm = ndsm_norm * 0.5 + 0.5  # center around 0.5

    # Normalize DEM to [0, 1]
    dem_norm = (dem - dem.min()) / (dem.max() - dem.min() + 1e-8)

    # Coarse DEM: downsample 4x (50cm -> 200cm), simulating SRTM-like resolution
    h, w = dem_norm.shape
    dem_coarse = dem_norm[::4, ::4].copy()  # 4x downsampling

    return dem_coarse.astype(np.float32), dem_norm.astype(np.float32), ndsm_norm.astype(np.float32)

def create_patches(coarse, fine_dem, ndsm, size=128, stride=64, ratio=4):
    patches = []
    hc, wc = coarse.shape
    for hc_pos in range(0, hc - size//ratio + 1, stride//ratio):
        for wc_pos in range(0, wc - size//ratio + 1, stride//ratio):
            hf, wf = hc_pos * ratio, wc_pos * ratio
            if hf + size > fine_dem.shape[0] or wf + size > fine_dem.shape[1]:
                continue
            patches.append({
                'coarse': coarse[hc_pos:hc_pos+size//ratio, wc_pos:wc_pos+size//ratio].copy(),
                'fine_dem': fine_dem[hf:hf+size, wf:wf+size].copy(),
                'ndsm': ndsm[hf:hf+size, wf:wf+size].copy(),
            })
    return patches

class PatchDataset(Dataset):
    def __init__(self, patches, augment=False):
        self.patches = patches
        self.augment = augment
    def __len__(self): return len(self.patches)
    def __getitem__(self, idx):
        p = self.patches[idx]
        c = torch.from_numpy(p['coarse']).unsqueeze(0).float()
        d = torch.from_numpy(p['fine_dem']).unsqueeze(0).float()
        n = torch.from_numpy(p['ndsm']).unsqueeze(0).float()
        if self.augment and random.random() < 0.5:
            k = random.randint(1, 3)
            c = torch.rot90(c, k, [1, 2])
            d = torch.rot90(d, k, [1, 2])
            n = torch.rot90(n, k, [1, 2])
        return c, d, n

# ================================================================
# Model variants for TRUE ablation
# ================================================================
class ConvBlock(nn.Module):
    def __init__(self, Cin, Cout):
        super().__init__()
        self.conv1 = nn.Conv2d(Cin, 64, 3, 1, 1)
        self.conv2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv3 = nn.Conv2d(64, Cout, 3, 1, 1)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))

class FOnlyModel(nn.Module):
    """f-only: Single CNN directly predicts fine nDSM from coarse DEM.
    No decomposition, no sparsity, no noise model."""
    def __init__(self):
        super().__init__()
        self.encoder = ConvBlock(2, 1)  # [coarse_up, fine_dem] -> nDSM

    def forward(self, coarse, fine_dem):
        coarse_up = nn.functional.interpolate(coarse, size=fine_dem.shape[2:], mode='bicubic')
        x = torch.cat([coarse_up, fine_dem], dim=1)
        pred = self.encoder(x)
        return pred, None  # No KL loss

class FGModel(nn.Module):
    """f+g: Two-branch decomposition. f captures terrain trend, g captures sparse residual.
    Has structural sparsity via separate g branch."""
    def __init__(self):
        super().__init__()
        self.net_f = ConvBlock(2, 1)  # f: terrain trend (smooth)
        self.net_g = ConvBlock(2, 1)  # g: sparse residual (nDSM above terrain)

    def forward(self, coarse, fine_dem):
        coarse_up = nn.functional.interpolate(coarse, size=fine_dem.shape[2:], mode='bicubic')
        x = torch.cat([coarse_up, fine_dem], dim=1)
        f = self.net_f(x)
        g = self.net_g(x)
        pred = f + g
        # Sparsity loss on g
        loss_sparse = g.abs().mean()
        return pred, loss_sparse

class FGNModel(nn.Module):
    """f+g+n: Full decomposition with noise modeling.
    Adds heteroscedastic noise estimation via log-variance output."""
    def __init__(self):
        super().__init__()
        self.net_f = ConvBlock(2, 1)
        self.net_g = ConvBlock(2, 2)  # 2 outputs: mu_g, log_sigma_g
        self.net_n = ConvBlock(2, 2)  # 2 outputs: mu_n, log_sigma_n

    def forward(self, coarse, fine_dem):
        coarse_up = nn.functional.interpolate(coarse, size=fine_dem.shape[2:], mode='bicubic')
        x = torch.cat([coarse_up, fine_dem], dim=1)

        f = self.net_f(x)

        g_out = self.net_g(x)
        mu_g, log_sigma_g = g_out[:, 0:1], g_out[:, 1:2]
        sigma_g = torch.exp(log_sigma_g / 2)
        g = mu_g + torch.randn_like(mu_g) * sigma_g

        n_out = self.net_n(x)
        mu_n, log_sigma_n = n_out[:, 0:1], n_out[:, 1:2]
        sigma_n = torch.exp(log_sigma_n / 2)
        n = mu_n + torch.randn_like(mu_n) * sigma_n

        pred = f + g

        # KL + sparsity losses
        sigma_0 = 1e-3
        loss_kl_g = 0.5 * (log_sigma_g - math.log(sigma_0) + (sigma_0**2 + mu_g**2) / sigma_g**2).mean()
        loss_kl_n = 0.5 * (log_sigma_n - math.log(sigma_0) + (sigma_0**2 + mu_n**2) / sigma_n**2).mean()
        loss_sparse = g.abs().mean()

        return pred, loss_kl_g + loss_kl_n + 0.1 * loss_sparse

# ================================================================
# Training
# ================================================================
def train_epoch(model, loader, opt, device):
    model.train()
    total_loss, total_recon, total_reg = 0, 0, 0
    n = 0
    for coarse, fine_dem, ndsm in tqdm.tqdm(loader, desc='Train', leave=False):
        coarse, fine_dem, ndsm = coarse.to(device), fine_dem.to(device), ndsm.to(device)
        pred, reg_loss = model(coarse, fine_dem)
        recon = nn.functional.l1_loss(pred, ndsm)
        loss = recon + (0.05 * reg_loss if reg_loss is not None else 0.0)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item(); total_recon += recon.item()
        total_reg += (reg_loss.item() if reg_loss is not None else 0); n += 1
    return total_loss/n, total_recon/n, total_reg/n

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_psnr, total_mae, n = 0, 0, 0
    for coarse, fine_dem, ndsm in loader:
        coarse, fine_dem, ndsm = coarse.to(device), fine_dem.to(device), ndsm.to(device)
        pred, _ = model(coarse, fine_dem)
        mse = nn.functional.mse_loss(pred, ndsm)
        mae = nn.functional.l1_loss(pred, ndsm)
        total_psnr += 10 * math.log10(1.0 / (mse.item() + 1e-8))
        total_mae += mae.item(); n += 1
    return total_psnr/n, total_mae/n

def run_ablation(variant, gpu, scenes, epochs=50):
    device = torch.device(f'cuda:{gpu}')
    print(f"Variant: {variant} | GPU: {gpu} | Scenes: {scenes} | Epochs: {epochs}")

    # Load data
    train_patches, val_patches = [], []
    for s in scenes[:-1]:
        c, d, n = load_scene(s)
        train_patches.extend(create_patches(c, d, n, HP['train_size'], HP['stride'], HP['spatial_ratio']))
        print(f"  Train {s}: {len(train_patches)} patches (cumulative)")
    c, d, n = load_scene(scenes[-1])
    val_patches = create_patches(c, d, n, HP['train_size'], HP['train_size'], HP['spatial_ratio'])
    print(f"  Val {scenes[-1]}: {len(val_patches)} patches")

    train_ds = PatchDataset(train_patches, augment=True)
    val_ds = PatchDataset(val_patches, augment=False)
    train_dl = DataLoader(train_ds, batch_size=HP['batch_size'], shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # Model
    models = {'f_only': FOnlyModel, 'f_g': FGModel, 'f_g_n': FGNModel}
    model = models[variant]().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=HP['lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_psnr = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss, recon, reg = train_epoch(model, train_dl, opt, device)
        val_psnr, val_mae = validate(model, val_dl, device)
        sched.step()

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), str(EXP_ROOT / f'{variant}_gpu{gpu}_best.pth'))

        history.append({'epoch': epoch, 'loss': loss, 'recon': recon, 'reg': reg,
                       'val_psnr': val_psnr, 'val_mae': val_mae})

        print(f"E {epoch:3d}/{epochs} | Loss: {loss:.4f} | Recon: {recon:.4f} | Reg: {reg:.4f} | "
              f"Val PSNR: {val_psnr:.2f} dB | MAE: {val_mae:.4f} | {time.time()-t0:.1f}s")

    print(f"Best PSNR: {best_psnr:.2f} dB")
    with open(EXP_ROOT / f'{variant}_gpu{gpu}_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    return best_psnr, history

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=['f_only', 'f_g', 'f_g_n'])
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--scenes', type=str, default='1,2,3')
    args = parser.parse_args()

    scene_idx = [int(x)-1 for x in args.scenes.split(',')]
    scenes = [SCENES[i] for i in scene_idx]

    print(f"BVIF-Flood True Ablation | {args.variant} | GPU {args.gpu}")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    run_ablation(args.variant, args.gpu, scenes, args.epochs)
