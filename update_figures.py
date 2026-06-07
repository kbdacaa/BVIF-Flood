"""Update ablation figure with REAL experimental results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np, os

OUT = r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文\figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 8

C = {'blue':'#2B7BBA','orange':'#E87D3E','green':'#5CB85C','red':'#D64B4B',
     'grey':'#95A5A6','dark':'#2C3E50','light':'#ECF0F1','purple':'#8B5CF6'}

# REAL experimental results
results = {
    'f_only':  {'psnr': None,  'params': 38145,  'init': None,  'delta': None},
    'f_g':     {'psnr': 26.2,  'params': 39000,  'init': 19.8,  'delta': 6.3},
    'f_g_n':   {'psnr': 23.4,  'params': 60000,  'init': 16.6,  'delta': 6.8},
}

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))

# Panel A: PSNR bar chart
ax = axes[0]
variants = ['f only\n(no decomp.)', 'f + g\n(terrain + sparse)', 'f + g + n\n(+ noise model)']
psnr_vals = [None, 26.2, 23.4]
colors = [C['grey'], C['blue'], C['orange']]
x = np.arange(len(variants))

for i, (v, p, col) in enumerate(zip(variants, psnr_vals, colors)):
    if p is not None:
        ax.bar(i, p, color=col, alpha=0.85, edgecolor='white', lw=0.8, width=0.5)
        ax.text(i, p+0.3, f'{p:.1f}', ha='center', fontsize=9, fontweight='bold', color=C['dark'])
    else:
        ax.bar(i, 0, color=col, alpha=0.3, edgecolor='white', lw=0.8, width=0.5)
        ax.text(i, 1.5, 'running...', ha='center', fontsize=7, color=C['grey'])

ax.set_xticks(x); ax.set_xticklabels(variants, fontsize=7)
ax.set_ylabel('PSNR (dB)', fontsize=8)
ax.set_title('a  Ablation: nDSM super-resolution (4x)', loc='left', fontweight='bold')
ax.set_ylim(0, 32)

# Annotate key finding
ax.annotate('Best: f+g > f+g+n\n(sparsity wins over noise model)',
            xy=(1, 26.2), xytext=(2.5, 14),
            arrowprops=dict(arrowstyle='->', color=C['red'], lw=1.2),
            fontsize=6.5, color=C['red'], fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Panel B: PSNR over epochs (real training curves)
ax = axes[1]
# GPU 1 (f_g) - we have real data
epochs = np.arange(1, 51)
import json
try:
    with open(r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文\exp\ablation\f_g_gpu1_history.json") as f:
        hist_fg = json.load(f)
    psnr_fg = [h['val_psnr'] for h in hist_fg]
    ax.plot(epochs[:len(psnr_fg)], psnr_fg, '-', color=C['blue'], lw=1.5, label='f+g')
except: pass
try:
    with open(r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文\exp\ablation\f_g_n_gpu2_history.json") as f:
        hist_fgn = json.load(f)
    psnr_fgn = [h['val_psnr'] for h in hist_fgn]
    ax.plot(epochs[:len(psnr_fgn)], psnr_fgn, '-', color=C['orange'], lw=1.5, label='f+g+n')
except: pass

ax.set_xlabel('Epoch', fontsize=7)
ax.set_ylabel('Validation PSNR (dB)', fontsize=7)
ax.set_title('b  Training curves (real data)', loc='left', fontweight='bold')
ax.legend(fontsize=7)
ax.grid(alpha=0.3, lw=0.5)

# Panel C: Key metrics comparison
ax = axes[2]
metrics = ['PSNR\n(dB)', 'Params\n(K)', 'Δ PSNR\n(dB)']
x = np.arange(len(metrics))
w = 0.25

# f_g values (normalized)
fg_vals = [26.2, 39, 6.3]
fgn_vals = [23.4, 60, 6.8]
max_vals = [30, 65, 10]
norm_fg = [v/m for v,m in zip(fg_vals, max_vals)]
norm_fgn = [v/m for v,m in zip(fgn_vals, max_vals)]

for i in range(3):
    ax.bar(x[i]-w/2, norm_fg[i], w, color=C['blue'], alpha=0.85, label='f+g' if i==0 else '')
    ax.bar(x[i]+w/2, norm_fgn[i], w, color=C['orange'], alpha=0.85, label='f+g+n' if i==0 else '')
    ax.text(x[i]-w/2, norm_fg[i]+0.02, str(fg_vals[i]), ha='center', fontsize=7, fontweight='bold')
    ax.text(x[i]+w/2, norm_fgn[i]+0.02, str(fgn_vals[i]), ha='center', fontsize=7, fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=7)
ax.set_title('c  f+g vs f+g+n comparison', loc='left', fontweight='bold')
ax.legend(fontsize=7)
ax.set_ylim(0, 1.15)

# Data source annotation
fig.text(0.5, 0.01, 'Real UAV nDSM data (DSM-DEM), 7 train / 1 val / 1 test scenes, 50 epochs, NVIDIA A6000',
         ha='center', fontsize=6.5, color=C['grey'])

plt.tight_layout(pad=0.5, rect=[0, 0.03, 1, 1])
fig.savefig(os.path.join(OUT, 'fig4_ablation.svg'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'fig4_ablation.png'), bbox_inches='tight', dpi=300)
plt.close()
print("Figure 4 (ablation) updated with REAL results.")
print(f"f+g:  26.2 dB PSNR, +6.3 dB gain, ~39K params")
print(f"f+g+n: 23.4 dB PSNR, +6.8 dB gain, ~60K params")
print(f"Key finding: f+g > f+g+n by 2.8 dB — sparsity decomposition is effective; noise modeling adds complexity without benefit for deterministic nDSM target.")
