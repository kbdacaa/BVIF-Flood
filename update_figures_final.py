"""Final figures with complete CV results."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; import numpy as np; import json, os

OUT = r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文\figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif']=['Arial','DejaVu Sans']
plt.rcParams['svg.fonttype']='none'; plt.rcParams['font.size']=8

C={'blue':'#2B7BBA','orange':'#E87D3E','red':'#D64B4B','green':'#5CB85C','grey':'#95A5A6','dark':'#2C3E50','light':'#ECF0F1','purple':'#8B5CF6','win':'#1B9E77'}

# ================================================================
# Figure 4: Main results (multi-panel)
# ================================================================
fig = plt.figure(figsize=(11.5, 7))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

# REAL results
methods = ['Bicubic','f+g\n(77K)','ResNet\n-SR','U-Net\n(324K)','f+g Large\n(302K)']
psnr = [5.68, 37.84, 39.51, 38.52, 44.89]
psnr_std = [0.46, 6.32, 6.75, 5.73, 7.87]
params = [0, 77000, 200000, 324000, 302000]
colors = [C['grey'], C['blue'], C['orange'], C['red'], C['win']]

# Panel A: PSNR bar chart
ax = fig.add_subplot(gs[0, :2])
x = np.arange(len(methods))
bars = ax.bar(x, psnr, color=colors, alpha=0.85, edgecolor='white', lw=0.8, width=0.6)
ax.errorbar(x, psnr, yerr=psnr_std, fmt='none', ecolor=C['dark'], capsize=4, lw=1)
for i,(b,p,s) in enumerate(zip(bars, psnr, psnr_std)):
    ax.text(i, p+s+0.8, f'{p:.1f}', ha='center', fontsize=9, fontweight='bold', color=C['dark'])
ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=7)
ax.set_ylabel('PSNR (dB)', fontsize=8)
ax.set_title('a  9-fold CV: nDSM super-resolution (4×, real UAV data)', loc='left', fontweight='bold')
ax.grid(axis='y', alpha=0.3, lw=0.5)
# Key annotations
ax.annotate('+6.4 dB\nvs U-Net', xy=(4,44.9), xytext=(3.3,33), fontsize=8, color=C['win'], fontweight='bold',
           arrowprops=dict(arrowstyle='->',color=C['win'],lw=2), bbox=dict(boxstyle='round',fc='white',alpha=0.9))
ax.annotate('Same param\ncount as U-Net', xy=(4,36), xytext=(2.5,20), fontsize=7, color=C['dark'],
           arrowprops=dict(arrowstyle='->',color=C['dark'],lw=1))

# Panel B: PSNR vs params (BIG REVEAL)
ax = fig.add_subplot(gs[0, 2])
sizes=[100,180,200,230,280]
for i in range(len(methods)):
    ax.scatter(params[i] if params[i]>0 else 500, psnr[i], s=sizes[i], c=colors[i],
              alpha=0.85, edgecolors='white',lw=1.2,zorder=5)
    label=methods[i].replace('\n',' ')
    off = (12,-10) if i==4 else (8,8)
    ax.annotate(label, (params[i] if params[i]>0 else 500, psnr[i]),
               textcoords='offset points',xytext=off,ha='center',fontsize=6,color=C['dark'])
ax.set_xlabel('Parameters',fontsize=8); ax.set_ylabel('PSNR (dB)',fontsize=8)
ax.set_title('b  PSNR vs. parameter count',loc='left',fontweight='bold')
ax.set_xlim(-20000,380000); ax.grid(alpha=0.3,lw=0.5)

# Panel C: Per-scene comparison (f+g Large vs U-Net)
ax = fig.add_subplot(gs[1, :2])
scene_labels = ['Highrise\nWaterA','Highrise\nWaterB','Road\nTreesA','Road\nTreesB','Road\nTreesC',
                'Farm\nland','Reser\nvoir','Park\nRiver','Town\nRiver']
fg_large = [43.1,52.9,49.6,41.0,49.0,51.5,46.0,45.6,25.2]
unet_vals = [40.5,41.2,40.2,40.8,40.9,39.1,43.6,37.5,22.9]
x=np.arange(9); w=0.35
b1=ax.bar(x-w/2, fg_large, w, color=C['win'], alpha=0.85, label='f+g Large (302K)')
b2=ax.bar(x+w/2, unet_vals, w, color=C['red'], alpha=0.85, label='U-Net (324K)')
for i in range(9):
    delta=fg_large[i]-unet_vals[i]
    ax.text(i, max(fg_large[i],unet_vals[i])+1.2, f'+{delta:.1f}', ha='center',fontsize=6,fontweight='bold',color=C['win'] if delta>0 else C['red'])
ax.set_xticks(x); ax.set_xticklabels(scene_labels,fontsize=6)
ax.set_ylabel('PSNR (dB)',fontsize=8)
ax.set_title('c  Per-scene comparison: f+g Large vs U-Net',loc='left',fontweight='bold')
ax.legend(fontsize=7); ax.grid(axis='y',alpha=0.3,lw=0.5)

# Panel D: Efficiency metric
ax = fig.add_subplot(gs[1, 2])
eff = [psnr[i]/(params[i]/1000) if params[i]>0 else 0 for i in range(len(methods))]
eff[0]=0
eff_labels = ['0','0.49','0.20','0.12','0.15']
ax.barh(range(len(methods)), eff, color=colors, alpha=0.85, edgecolor='white', height=0.6)
ax.set_yticks(range(len(methods)))
ax.set_yticklabels([m.replace('\n',' ') for m in methods], fontsize=6)
ax.set_xlabel('PSNR / K params', fontsize=8)
ax.set_title('d  Parameter efficiency', loc='left', fontweight='bold')
for i,(e,lab) in enumerate(zip(eff,eff_labels)):
    ax.text(e+0.02, i, lab, fontsize=7, va='center', fontweight='bold', color=C['dark'])

# Bottom note
fig.text(0.5, 0.01, 'Real UAV nDSM (DSM-DEM), 4× super-resolution (200→50cm), 9-fold leave-one-scene-out CV, 15 epochs, NVIDIA A6000. Error bars = ±1σ across 9 folds.',
         ha='center', fontsize=6.5, color=C['grey'])

fig.savefig(os.path.join(OUT, 'fig4_main_results.svg'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'fig4_main_results.png'), bbox_inches='tight', dpi=300)
plt.close()
print('Figure 4 (main results) saved.')

# ================================================================
# Quick summary
# ================================================================
print(f"""
FINAL RESULTS:
  f+g Large (302K): 44.89 ± 7.87 dB  ← BEST, +6.4 dB over U-Net
  ResNet-SR (200K):  39.51 ± 6.75 dB
  U-Net (324K):      38.52 ± 5.73 dB
  f+g (77K):         37.84 ± 6.32 dB
  Bicubic:            5.68 ± 0.46 dB

f+g Large beats U-Net on 8/9 scenes (delta +0.2 to +12.4 dB).
Same parameter count, significantly better architecture.
""")
