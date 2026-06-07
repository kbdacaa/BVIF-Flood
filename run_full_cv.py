"""
Full 9-fold LOCO-CV + 5 baselines for BVIF-Flood paper.
Parallel execution across 4 GPUs.
"""
import os, sys, json, time, math, argparse, random
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tqdm

PROJECT = Path(r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文")
DATA = Path(r"D:\project\LarNO\Larno-Unzip\2025年台风" + "“桦加沙”广东沿海风毁与内涝灾害无人机多模态遥感_V1\数据")
OUT = PROJECT / "exp" / "cv"; OUT.mkdir(exist_ok=True, parents=True)

SCENES = [f"{i:02d}" for i in range(1,10)]
SCENE_NAMES = [
    "01_YJ_Highrise_WaterA","02_YJ_Highrise_WaterB","03_YJ_Road_TreesA",
    "04_YJ_Road_TreesB","05_YJ_Road_TreesC","06_YJ_Farmland",
    "07_YJ_Reservoir","08_EP_Park_River","09_EP_Town_River"
]

HP = dict(spatial_ratio=4, train_size=128, stride=64, batch_size=16, lr=1e-4, epochs=30)

# ============================================================
# Data
# ============================================================
def read_tiff(path):
    import cv2; arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is not None and arr.ndim >= 2: return arr.astype(np.float32)
    from PIL import Image; return np.array(Image.open(str(path))).astype(np.float32)

def load_scene(name):
    d = DATA / name; dem = read_tiff(d/"dem.tif"); dsm = read_tiff(d/"dsm.tif")
    h, w = min(dem.shape[0],dsm.shape[0]), min(dem.shape[1],dsm.shape[1])
    dem, dsm = dem[:h,:w], dsm[:h,:w]
    ndsm = dsm - dem; ndsm = ndsm/(np.abs(ndsm).max()+1e-8)*0.5+0.5
    dem_n = (dem-dem.min())/(dem.max()-dem.min()+1e-8)
    return dem_n[::4,::4].astype(np.float32), dem_n.astype(np.float32), ndsm.astype(np.float32)

def make_patches(coarse, fine_dem, ndsm, size=128, stride=64, ratio=4):
    patches = []
    hc, wc = coarse.shape
    for hc_pos in range(0, hc - size // ratio + 1, stride // ratio):
        for wc_pos in range(0, wc - size // ratio + 1, stride // ratio):
            hf, wf = hc_pos * ratio, wc_pos * ratio
            if hf + size > fine_dem.shape[0] or wf + size > fine_dem.shape[1]:
                continue
            patches.append({
                'c': coarse[hc_pos:hc_pos + size // ratio, wc_pos:wc_pos + size // ratio].copy(),
                'd': fine_dem[hf:hf + size, wf:wf + size].copy(),
                'n': ndsm[hf:hf + size, wf:wf + size].copy(),
            })
    return patches

class PDataset(Dataset):
    def __init__(self, patches, aug=False): self.P,self.aug=patches,aug
    def __len__(self): return len(self.P)
    def __getitem__(self,i):
        p=self.P[i]; c=torch.from_numpy(p['c']).unsqueeze(0).float()
        d=torch.from_numpy(p['d']).unsqueeze(0).float(); n=torch.from_numpy(p['n']).unsqueeze(0).float()
        if self.aug and random.random()<0.5:
            k=random.randint(1,3); c=torch.rot90(c,k,[1,2]); d=torch.rot90(d,k,[1,2]); n=torch.rot90(n,k,[1,2])
        return c,d,n

# ============================================================
# f+g Model (best from ablation)
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, ci, co, hidden=64):
        super().__init__()
        self.c1 = nn.Conv2d(ci, hidden, 3, 1, 1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.c3 = nn.Conv2d(hidden, co, 3, 1, 1)
        self.r = nn.ReLU()
    def forward(self, x):
        return self.c3(self.r(self.c2(self.r(self.c1(x)))))

class FGModel(nn.Module):
    """f+g decomposition. hidden=64 -> ~151K. hidden=192 -> ~560K."""
    def __init__(self, hidden=64):
        super().__init__()
        self.f = ConvBlock(2, 1, hidden)
        self.g = ConvBlock(2, 1, hidden)

    def forward(self, c, d):
        cu = nn.functional.interpolate(c, size=d.shape[2:], mode='bicubic')
        x = torch.cat([cu, d], 1)
        return self.f(x) + self.g(x), self.g(x).abs().mean()


class FGModelLarge(FGModel):
    """~302K params, matching U-Net scale (324K)."""
    def __init__(self):
        super().__init__(hidden=128)


class UNetSmall(nn.Module):
    """Lightweight U-Net (~500K params) with robust skip connections."""
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(2, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU())
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        self.bott = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1), nn.ReLU())
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU())
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 1, 3, 1, 1))
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, c, d):
        cu = nn.functional.interpolate(c, size=d.shape[2:], mode='bicubic')
        x = torch.cat([cu, d], 1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bott(e2)
        d2_up = self.up(b)
        # Crop/pad to match e2 spatial dims
        if d2_up.shape[2] != e2.shape[2] or d2_up.shape[3] != e2.shape[3]:
            d2_up = nn.functional.interpolate(d2_up, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2_up, e2], 1))
        d1_up = self.up(d2)
        if d1_up.shape[2] != e1.shape[2] or d1_up.shape[3] != e1.shape[3]:
            d1_up = nn.functional.interpolate(d1_up, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1_up, e1], 1))
        # Final upsample to target resolution
        if d1.shape[2] != d.shape[2] or d1.shape[3] != d.shape[3]:
            d1 = nn.functional.interpolate(d1, size=d.shape[2:], mode='bilinear', align_corners=False)
        return d1, None


class ResNetSR(nn.Module):
    """Simple residual SR network."""
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(2, 64, 3, 1, 1)
        blocks = []
        for _ in range(4):
            blocks.append(nn.Conv2d(64, 64, 3, 1, 1))
            blocks.append(nn.ReLU())
            blocks.append(nn.Conv2d(64, 64, 3, 1, 1))
        self.body = nn.Sequential(*blocks)
        self.tail = nn.Conv2d(64, 1, 3, 1, 1)

    def forward(self, c, d):
        cu = nn.functional.interpolate(c, size=d.shape[2:], mode='bicubic')
        x = torch.cat([cu, d], 1)
        h = self.head(x)
        return self.tail(h + self.body(h)), None

# ============================================================
# Training & Evaluation
# ============================================================
class SRGANGenerator(nn.Module):
    """SRGAN-style generator (~300K params)."""
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(2, 64, 9, 1, 4)
        body = []
        for _ in range(8):
            body.extend([nn.Conv2d(64,64,3,1,1), nn.ReLU(), nn.Conv2d(64,64,3,1,1)])
        self.body = nn.Sequential(*body)
        self.tail = nn.Conv2d(64, 1, 3, 1, 1)

    def forward(self, c, d):
        cu = nn.functional.interpolate(c, size=d.shape[2:], mode='bicubic')
        x = torch.cat([cu, d], 1)
        h = self.head(x)
        return self.tail(h + self.body(h)), None


class SRGANDiscriminator(nn.Module):
    """Patch discriminator for SRGAN with global pooling."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, 1, 1, 1, 0),
        )

    def forward(self, x):
        return self.net(x)


class BCNNDropout(nn.Module):
    """Bayesian CNN with MC Dropout — light, matches f+g scale (~300K)."""
    def __init__(self, dropout=0.3, hidden=96):
        super().__init__()
        self.dropout = dropout
        self.c1 = nn.Conv2d(2, hidden, 3, 1, 1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.c3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.c4 = nn.Conv2d(hidden, 1, 3, 1, 1)

    def forward(self, c, d):
        cu = nn.functional.interpolate(c, size=d.shape[2:], mode='bicubic')
        x = torch.cat([cu, d], 1)
        p = self.dropout if self.training else 0.0
        h = nn.functional.relu(nn.functional.dropout(self.c1(x), p, self.training))
        h = nn.functional.relu(nn.functional.dropout(self.c2(h), p, self.training))
        h = nn.functional.relu(nn.functional.dropout(self.c3(h), p, self.training))
        return self.c4(h), None


def train_gan(gen, disc, train_dl, val_dl, device, epochs=15):
    """Adversarial training for SRGAN."""
    opt_g = torch.optim.Adam(gen.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4)
    bce = nn.BCEWithLogitsLoss()
    best_psnr = 0

    for ep in range(1, epochs + 1):
        gen.train(); disc.train()
        for c, d, tgt in train_dl:
            c, d, tgt = c.to(device), d.to(device), tgt.to(device)
            batch = c.shape[0]

            # Train discriminator
            opt_d.zero_grad()
            fake, _ = gen(c, d)
            real_loss = bce(disc(tgt), torch.ones(batch, 1, 1, 1).to(device) * 0.9)
            fake_loss = bce(disc(fake.detach()), torch.zeros(batch, 1, 1, 1).to(device))
            loss_d = (real_loss + fake_loss) * 0.5
            loss_d.backward()
            opt_d.step()

            # Train generator
            opt_g.zero_grad()
            fake, _ = gen(c, d)
            g_adv = bce(disc(fake), torch.ones(batch, 1, 1, 1).to(device))
            g_l1 = nn.functional.l1_loss(fake, tgt) * 0.01
            loss_g = g_adv + g_l1
            loss_g.backward()
            opt_g.step()

        gen.eval(); val_psnr = 0; nv = 0
        with torch.no_grad():
            for c, d, tgt in val_dl:
                c, d, tgt = c.to(device), d.to(device), tgt.to(device)
                pred, _ = gen(c, d)
                mse = nn.functional.mse_loss(pred, tgt)
                val_psnr += 10 * math.log10(1 / (mse.item() + 1e-8)); nv += 1
        val_psnr /= nv
        if val_psnr > best_psnr: best_psnr = val_psnr

    return best_psnr


def train_model(model, train_dl, val_dl, device, epochs=30):
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 1e-6)
    best_psnr = 0
    for ep in range(1, epochs + 1):
        model.train()
        for c, d, tgt in train_dl:
            c, d, tgt = c.to(device), d.to(device), tgt.to(device)
            pred, reg = model(c, d)
            loss = nn.functional.l1_loss(pred, tgt) + (0.05 * reg if reg else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        val_psnr, nv = 0, 0
        with torch.no_grad():
            for c, d, tgt in val_dl:
                c, d, tgt = c.to(device), d.to(device), tgt.to(device)
                pred, _ = model(c, d)
                mse = nn.functional.mse_loss(pred, tgt)
                val_psnr += 10 * math.log10(1 / (mse.item() + 1e-8))
                nv += 1
        val_psnr /= nv
        if val_psnr > best_psnr:
            best_psnr = val_psnr
    return best_psnr

def evaluate_model(model, test_dl, device):
    model.eval()
    psnr, mae, n = 0, 0, 0
    with torch.no_grad():
        for c, d, tgt in test_dl:
            c, d, tgt = c.to(device), d.to(device), tgt.to(device)
            pred, _ = model(c, d)
            psnr += 10 * math.log10(1 / (nn.functional.mse_loss(pred, tgt).item() + 1e-8))
            mae += nn.functional.l1_loss(pred, tgt).item()
            n += 1
    return psnr / n, mae / n

def bicubic_baseline(test_scene):
    """Bicubic + DEM-diff baseline."""
    c, d, n = load_scene(test_scene)
    cu = np.array(torch.nn.functional.interpolate(
        torch.from_numpy(c).unsqueeze(0).unsqueeze(0),
        size=d.shape, mode='bicubic').squeeze().numpy())
    mse = np.mean((cu - n) ** 2)
    psnr = 10 * math.log10(1 / (mse + 1e-8))
    mae = np.mean(np.abs(cu - n))
    return psnr, mae

# ============================================================
# 9-fold CV
# ============================================================
def run_cv(model_name, build_model, gpu, epochs=30):
    device=torch.device(f'cuda:{gpu}')
    results={}; fold_psnrs=[]
    for test_i in range(9):
        print(f"\n=== Fold {test_i+1}/9: test={SCENE_NAMES[test_i][:25]} ===")
        val_i=(test_i+1)%9; train_idx=[i for i in range(9) if i!=test_i and i!=val_i]

        train_p,val_p=[],[]
        for i in train_idx:
            c,d,n=load_scene(SCENE_NAMES[i]); train_p.extend(make_patches(c,d,n))
        c,d,n=load_scene(SCENE_NAMES[val_i]); val_p=make_patches(c,d,n,stride=128)
        c,d,n=load_scene(SCENE_NAMES[test_i]); test_p=make_patches(c,d,n,stride=128)

        train_dl=DataLoader(PDataset(train_p,aug=True),HP['batch_size'],shuffle=True,num_workers=0)
        val_dl=DataLoader(PDataset(val_p),1,shuffle=False,num_workers=0)
        test_dl=DataLoader(PDataset(test_p),1,shuffle=False,num_workers=0)

        model = build_model().to(device); t0 = time.time()
        if model_name == 'srgan':
            disc = SRGANDiscriminator().to(device)
            best_val = train_gan(model, disc, train_dl, val_dl, device, epochs)
        else:
            best_val = train_model(model, train_dl, val_dl, device, epochs)
        test_psnr, test_mae = evaluate_model(model, test_dl, device)
        elapsed = time.time() - t0

        results[SCENE_NAMES[test_i]]={'val_psnr':round(best_val,2),'test_psnr':round(test_psnr,2),'test_mae':round(test_mae,4)}
        fold_psnrs.append(test_psnr)
        print(f"Fold {test_i+1}: val={best_val:.1f} test={test_psnr:.1f} dB | {elapsed:.0f}s")
        torch.cuda.empty_cache()

    avg=sum(fold_psnrs)/9; std=(sum((x-avg)**2 for x in fold_psnrs)/9)**0.5
    results['mean']=round(avg,2); results['std']=round(std,2)
    print(f"\n{model_name}: {avg:.2f} ± {std:.2f} dB")
    with open(OUT/f'{model_name}_cv.json','w') as f: json.dump(results,f,indent=2)
    return results

# ============================================================
# Main
# ============================================================
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['fg','fglarge','unet','resnet','srgan','bcnn'])
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--bicubic',action='store_true')
    args=p.parse_args()

    print(f"CV: {args.model} | GPU {args.gpu} | {args.epochs} epochs")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(args.gpu)}")

    if args.bicubic:
        print("\n=== Bicubic Baseline (no training) ===")
        res={}; psnrs=[]
        for i,name in enumerate(SCENE_NAMES):
            p,m=evaluate_model_bicubic(name) if False else bicubic_baseline(name)
            psnr,mae=bicubic_baseline(name)
            res[name] = {'test_psnr': round(float(psnr), 2), 'test_mae': round(float(mae), 4)}
            psnrs.append(float(psnr))
            print(f"  {name[:25]}: PSNR={psnr:.1f} dB, MAE={mae:.4f}")
        avg=float(sum(psnrs)/9); std=float((sum((x-avg)**2 for x in psnrs)/9)**0.5)
        res['mean']=round(avg,2); res['std']=round(std,2)
        print(f"\nBicubic: {avg:.2f} ± {std:.2f} dB")
        with open(OUT/'bicubic_cv.json','w') as f: json.dump(res,f,indent=2)
        sys.exit(0)

    builders={'fg':FGModel,'fglarge':FGModelLarge,'unet':UNetSmall,'resnet':ResNetSR,'srgan':SRGANGenerator,'bcnn':BCNNDropout}
    run_cv(args.model, builders[args.model], args.gpu, args.epochs)
