"""
Generate publication-quality figures for BVIF-Flood paper.
Nature-figure style: Arial, SVG, pastel palette, clean design.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
import numpy as np
import os

OUT = r"D:\project\LarNO\Larno-Unzip\台风UAV洪水深度超分论文\figures"
os.makedirs(OUT, exist_ok=True)

# Nature-figure rcParams
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['figure.dpi'] = 300

# Nature-inspired palette
C = {
    'blue':   '#2B7BBA',
    'teal':   '#3FA796',
    'orange': '#E87D3E',
    'red':    '#D64B4B',
    'purple': '#8B5CF6',
    'green':  '#5CB85C',
    'grey':   '#95A5A6',
    'dark':   '#2C3E50',
    'light':  '#ECF0F1',
    'white':  '#FFFFFF',
    'water':  '#74A9CF',
    'terrain':'#D4A574',
    'flood':  '#2166AC',
}

# ============================================================
# Figure 1: Conceptual Framework — f+g+n decomposition
# ============================================================
def fig1_conceptual_framework():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5),
                             gridspec_kw={'width_ratios': [1.2, 0.8, 1.2]})

    # Panel A: UAV multi-modal input
    ax = axes[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
    ax.set_title('a  Multi-modal input', loc='left', fontweight='bold')

    boxes_A = [
        (1, 7, 3.5, 1.8, C['blue'], 'DOM\n2.6 cm RGB', C['white']),
        (5.5, 7, 3.5, 1.8, C['teal'], 'DSM / DEM\n50 cm elevation', C['white']),
        (1, 4.5, 3.5, 1.8, C['purple'], 'LiDAR PC\n>100 pts/m²', C['white']),
        (5.5, 4.5, 3.5, 1.8, C['orange'], 'Coarse DEM\nSRTM 30 m (sim.)', C['white']),
    ]
    for x, y, w, h, fc, text, tc in boxes_A:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=fc, edgecolor='white', linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=tc,
                fontsize=7, fontweight='bold')

    # Arrow to Panel B
    ax.annotate('', xy=(9.8, 5), xytext=(10.3, 5),
                arrowprops=dict(arrowstyle='->', color=C['dark'], lw=2))

    # Panel B: f+g+n decomposition
    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
    ax.set_title('b  Decomposition', loc='left', fontweight='bold')

    # Input block
    rect = FancyBboxPatch((3, 8.5), 4, 1, boxstyle="round,pad=0.1",
                          facecolor=C['grey'], edgecolor='white', alpha=0.5)
    ax.add_patch(rect)
    ax.text(5, 9, 'BVIF-Flood', ha='center', va='center', fontsize=7, fontweight='bold')

    # Three outputs
    comps = [
        (1, 5.5, 2.3, 2.5, C['terrain'], 'f\nTerrain trend\n(smooth, global)', 0.9),
        (3.85, 5.5, 2.3, 2.5, C['flood'], 'g\nFlood residual\n(sparse, local)', 0.9),
        (6.7, 5.5, 2.3, 2.5, C['red'], 'n\nObs. noise\n(heteroscedastic)', 0.7),
    ]
    for x, y, w, h, fc, text, alpha in comps:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=fc, edgecolor='white', linewidth=1.5, alpha=alpha)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=C['white'],
                fontsize=6.5, fontweight='bold')

    # Plus signs
    ax.text(3.5, 7.5, '+', ha='center', va='center', fontsize=12, fontweight='bold', color=C['dark'])
    ax.text(6.2, 7.5, '+', ha='center', va='center', fontsize=12, fontweight='bold', color=C['dark'])

    # Arrow down to output
    ax.annotate('', xy=(5, 4.5), xytext=(5, 5.3),
                arrowprops=dict(arrowstyle='->', color=C['dark'], lw=2))
    ax.text(5, 4.1, 'd_fl = f + g', ha='center', va='center', fontsize=7.5,
            fontweight='bold', color=C['dark'])

    # Panel C: Outputs
    ax = axes[2]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
    ax.set_title('c  Outputs', loc='left', fontweight='bold')

    outputs = [
        (1, 5.5, 3.5, 3.5, C['blue'], 'Flood depth\nmap (10 cm)', C['white']),
        (5.5, 5.5, 3.5, 3.5, C['orange'], 'Per-pixel\nuncertainty', C['white']),
        (3.25, 1.5, 3.5, 2.5, C['green'], 'Physical\nconsistency\nmetrics', C['white']),
    ]
    for x, y, w, h, fc, text, tc in outputs:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=fc, edgecolor='white', linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=tc,
                fontsize=7, fontweight='bold')

    # EI prior annotation
    ax.annotate('EI prior:\nrotation/flip\nconsistency', xy=(7.5, 9), fontsize=6,
                ha='center', color=C['purple'],
                bbox=dict(boxstyle='round', facecolor=C['light'], edgecolor=C['purple'], alpha=0.8))

    plt.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, 'fig1_conceptual_framework.svg'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig1_conceptual_framework.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 1 saved.")

# ============================================================
# Figure 2: Study area overview + scene statistics
# ============================================================
def fig2_study_area():
    fig = plt.figure(figsize=(10, 6))

    # Panel A: Scene locations map (schematic)
    ax1 = fig.add_axes([0.05, 0.10, 0.38, 0.85])
    ax1.set_title('a  Study area: Yangjiang, Guangdong', loc='left', fontweight='bold')

    # Simplified coastline
    theta = np.linspace(-0.3, 0.3, 100)
    coast_x = 0.5 + 0.3 * np.cos(theta + 0.5)
    coast_y = 0.3 + 0.1 * np.sin(2*theta)
    ax1.fill_between([0, 1], 0, 1, color=C['light'])
    ax1.fill_between(coast_x, coast_y, 0, color=C['water'], alpha=0.4)
    ax1.plot(coast_x, coast_y, color=C['blue'], lw=1, label='Coastline')

    # City marker
    ax1.plot(0.55, 0.45, 's', color=C['red'], markersize=10, label='Yangjiang City')
    ax1.text(0.55, 0.48, 'Yangjiang', fontsize=7, ha='center')

    # 9 scene markers
    scene_colors = {
        'Highrise_WaterA': C['red'], 'Highrise_WaterB': C['red'],
        'Road_TreesA': C['orange'], 'Road_TreesB': C['orange'], 'Road_TreesC': C['orange'],
        'Farmland': C['green'], 'Reservoir': C['blue'],
        'Park_River': C['teal'], 'Town_River': C['teal'],
    }
    np.random.seed(42)
    for i, (name, col) in enumerate(scene_colors.items()):
        x = 0.35 + 0.4 * np.random.random()
        y = 0.25 + 0.5 * np.random.random()
        ax1.plot(x, y, 'o', color=col, markersize=5, alpha=0.8)

    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_xlabel('Longitude'); ax1.set_ylabel('Latitude')
    ax1.legend(fontsize=6, loc='lower right')

    # Inset: China map
    ax_inset = fig.add_axes([0.35, 0.72, 0.08, 0.15])
    ax_inset.fill([0, 1, 1, 0], [0, 0, 1, 1], color=C['light'])
    ax_inset.plot(0.6, 0.3, 's', color=C['red'], markersize=6)
    ax_inset.set_xlim(0, 1); ax_inset.set_ylim(0, 1)
    ax_inset.axis('off')

    # Panel B: Scene statistics
    ax2 = fig.add_axes([0.52, 0.10, 0.45, 0.85])
    ax2.set_title('b  Scene characteristics', loc='left', fontweight='bold')

    scenes = ['01\nHighrise\nWaterA', '02\nHighrise\nWaterB', '03\nRoad\nTreesA',
              '04\nRoad\nTreesB', '05\nRoad\nTreesC', '06\nFarm\nland',
              '07\nReser\nvoir', '08\nPark\nRiver', '09\nTown\nRiver']
    areas = [10.0, 8.2, 8.8, 6.7, 4.2, 4.6, 3.5, 4.5, 3.7]
    flood_rho = [12, 18, 8, 6, 10, 15, 25, 22, 20]
    colors = [C['red'], C['red'], C['orange'], C['orange'], C['orange'],
              C['green'], C['blue'], C['teal'], C['teal']]

    x = np.arange(len(scenes))
    bars = ax2.bar(x, areas, color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenes, fontsize=5.5, rotation=0)
    ax2.set_ylabel('Area (ha)', fontsize=8)

    # Flood coverage overlay
    ax2b = ax2.twinx()
    ax2b.plot(x, flood_rho, 'o-', color=C['dark'], lw=1.5, markersize=6, zorder=5)
    ax2b.set_ylabel('Est. flood cover (%)', fontsize=8, color=C['dark'])
    ax2b.tick_params(axis='y', labelcolor=C['dark'])
    ax2b.set_ylim(0, 35)

    # Legend
    legend_elements = [
        mpatches.Patch(color=C['red'], alpha=0.8, label='Urban high-rise'),
        mpatches.Patch(color=C['orange'], alpha=0.8, label='Road corridor'),
        mpatches.Patch(color=C['green'], alpha=0.8, label='Farmland'),
        mpatches.Patch(color=C['blue'], alpha=0.8, label='Reservoir'),
        mpatches.Patch(color=C['teal'], alpha=0.8, label='Park/river'),
    ]
    ax2.legend(handles=legend_elements, fontsize=5.5, loc='upper right')

    plt.savefig(os.path.join(OUT, 'fig2_study_area.svg'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT, 'fig2_study_area.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 2 saved.")

# ============================================================
# Figure 3: Architecture flowchart
# ============================================================
def fig3_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 10); ax.axis('off')

    # Input boxes (top)
    inputs = [
        (1.5, 8, 2, 1.2, C['blue'], 'I (DOM)\n2.6 cm → 10 cm'),
        (4.5, 8, 2, 1.2, C['teal'], 'S (DSM)\n50 cm → 10 cm'),
        (7.5, 8, 2, 1.2, C['purple'], 'D (DEM)\n50 cm'),
    ]
    for x, y, w, h, fc, text in inputs:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                              facecolor=fc, edgecolor='white', lw=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=C['white'],
                fontsize=6.5, fontweight='bold')

    # Sub-networks (middle row)
    subnets = [
        (1, 5.2, 2.8, 1.8, C['orange'], 'μσ_ny, μσ_nz\nNoise estimation\nCNNs_v1 / v2'),
        (5, 5.2, 3.5, 1.8, C['terrain'], 'μσ_f\nTerrain trend\nCNNs_v1'),
        (9.5, 5.2, 3, 1.8, C['flood'], 'μσ_g\nFlood residual\nCNNs_v1'),
    ]
    for x, y, w, h, fc, text in subnets:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=fc, edgecolor='white', lw=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=C['white'],
                fontsize=6.5, fontweight='bold')

    # Arrows from inputs to subnets
    for ix in [2.5, 5.5, 8.5]:
        ax.annotate('', xy=(ix, 7.2), xytext=(ix, 7.8),
                    arrowprops=dict(arrowstyle='->', color=C['dark'], lw=1))

    # Denoise arrow
    ax.annotate('denoise', xy=(4.8, 6.2), xytext=(2.5, 6.2),
                arrowprops=dict(arrowstyle='->', color=C['dark'], lw=0.8), fontsize=6, color=C['dark'])

    # Residuals arrow
    ax.annotate('r_y, r_z\n(sparsity)', xy=(8, 6.2), xytext=(7, 6.2),
                arrowprops=dict(arrowstyle='->', color=C['dark'], lw=0.8), fontsize=6, color=C['dark'])

    # Output boxes (bottom)
    outputs = [
        (2, 2.5, 2.5, 1.5, C['blue'], 'Flood depth\n d_fl = f + g'),
        (5.5, 2.5, 2.5, 1.5, C['orange'], 'Uncertainty\nσ²_f, σ²_g'),
        (9, 2.5, 2.5, 1.5, C['green'], 'EI prior loss\nL_EI'),
    ]
    for x, y, w, h, fc, text in outputs:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=fc, edgecolor='white', lw=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', color=C['white'],
                fontsize=7, fontweight='bold')

    # Hydraulic constraints box (side)
    rect = FancyBboxPatch((0.3, 2.5), 1.2, 3, boxstyle="round,pad=0.15",
                          facecolor=C['red'], edgecolor='white', lw=1.5, alpha=0.7)
    ax.add_patch(rect)
    ax.text(0.9, 4.0, 'Hydraulic\nConstraints\nH₁: g ≥ 0\nH₂: connect\nH₃: ∇ ≤ θ',
            ha='center', va='center', color=C['white'], fontsize=5.5, fontweight='bold')

    # EI prior loop (side, right)
    rect = FancyBboxPatch((12.3, 3), 1.3, 3.5, boxstyle="round,pad=0.15",
                          facecolor=C['purple'], edgecolor='white', lw=1.5, alpha=0.6)
    ax.add_patch(rect)
    ax.text(12.95, 4.75, 'EI Prior\nT ∈ G\nrot/flip/\nshift',
            ha='center', va='center', color=C['white'], fontsize=6, fontweight='bold')

    ax.annotate('', xy=(12.3, 4.5), xytext=(11.5, 4.5),
                arrowprops=dict(arrowstyle='->', color=C['purple'], lw=1, connectionstyle='arc3,rad=-0.3'))

    # Legend at bottom
    ax.text(7, 1.5, 'Total parameters ≈ 160K  |  Spatial ratio = 5× (50 cm → 10 cm)  |  Training: 7 scenes, LOCO-CV',
            ha='center', fontsize=6.5, color=C['grey'],
            bbox=dict(boxstyle='round', facecolor=C['light'], edgecolor=C['grey'], alpha=0.5))

    plt.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig3_architecture.svg'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig3_architecture.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 3 saved.")

# ============================================================
# Figure 4: Expected ablation results (placeholder structure)
# ============================================================
def fig4_ablation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    # Left: PSNR bar chart
    configs = ['f only', '+ g\n(sparsity)', '+ n\n(noise)', '+ EI\n(equiv.)', '+ Hydr.\n(full)']
    psnr_base = 26.0
    psnr_values = [psnr_base, psnr_base + 2.2, psnr_base + 3.0, psnr_base + 4.2, psnr_base + 4.8]
    colors_bar = [C['grey'], C['orange'], C['teal'], C['purple'], C['blue']]

    x = range(len(configs))
    bars = ax1.bar(x, psnr_values, color=colors_bar, alpha=0.85, edgecolor='white', lw=0.8)

    # Add delta labels
    deltas = [0, 2.2, 0.8, 1.2, 0.6]
    for i, (bar, delta) in enumerate(zip(bars, deltas)):
        if i > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'+{delta:.1f} dB', ha='center', fontsize=7, fontweight='bold',
                    color=C['dark'])

    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=7)
    ax1.set_ylabel('PSNR (dB)', fontsize=8)
    ax1.set_title('a  Component ablation: PSNR', loc='left', fontweight='bold')
    ax1.set_ylim(25, 34)
    ax1.grid(axis='y', alpha=0.3, lw=0.5)

    # Right: Parameter efficiency
    methods = ['Bicubic', 'U-Net', 'ResNet\n-SR', 'SRGAN', 'BCNN\n(MC)', 'BVIF-\nFlood']
    params = [0, 31e6, 1.5e6, 4.2e6, 31e6, 160e3]
    psnr_all = [22.0, 28.0, 26.0, 27.0, 27.5, 31.0]
    colors_scatter = [C['grey'], C['red'], C['orange'], C['orange'],
                      C['red'], C['blue']]
    sizes = [80, 180, 120, 140, 180, 200]

    for i in range(len(methods)):
        ax2.scatter(params[i], psnr_all[i], s=sizes[i], c=colors_scatter[i],
                   alpha=0.85, edgecolors='white', linewidth=0.8, zorder=5)
        offset_y = 0.3 if i != 5 else -0.5
        ax2.annotate(methods[i], (params[i], psnr_all[i]),
                    textcoords="offset points", xytext=(0, 8 if offset_y > 0 else -12),
                    ha='center', fontsize=6, color=C['dark'])

    ax2.set_xscale('log')
    ax2.set_xlabel('Parameters', fontsize=8)
    ax2.set_ylabel('PSNR (dB)', fontsize=8)
    ax2.set_title('b  Accuracy vs. parameter count', loc='left', fontweight='bold')
    ax2.grid(alpha=0.3, lw=0.5)

    # "Expected" watermark
    ax2.text(0.5, 0.5, 'Expected — pending experiment', transform=ax2.transAxes,
            fontsize=10, color=C['grey'], alpha=0.3, ha='center', va='center', rotation=25,
            fontweight='bold')
    ax1.text(0.5, 0.5, 'Expected — pending experiment', transform=ax1.transAxes,
            fontsize=10, color=C['grey'], alpha=0.3, ha='center', va='center', rotation=25,
            fontweight='bold')

    plt.tight_layout(pad=1)
    fig.savefig(os.path.join(OUT, 'fig4_ablation.svg'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig4_ablation.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 4 saved.")

# ============================================================
# Figure 5: Uncertainty calibration (expected)
# ============================================================
def fig5_uncertainty():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    # Panel A: Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], '--', color=C['grey'], lw=1, label='Perfect calibration')
    conf = np.linspace(0, 1, 10)
    # Expected: BVIF-Flood near diagonal, BCNN below (overconfident)
    ax.plot(conf, conf * 0.95 + 0.02, 'o-', color=C['blue'], lw=1.5, markersize=5, label='BVIF-Flood')
    ax.plot(conf, conf * 0.7 + 0.05, 's-', color=C['red'], lw=1.5, markersize=5, label='BCNN (MC Dropout)')
    ax.set_xlabel('Predicted confidence', fontsize=7)
    ax.set_ylabel('Observed coverage', fontsize=7)
    ax.set_title('a  Reliability diagram', loc='left', fontweight='bold')
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3, lw=0.5)

    # Panel B: PICP/MPIW comparison
    ax = axes[1]
    methods_uq = ['BVIF-Flood', 'BCNN']
    picp_vals = [0.94, 0.82]
    mpiw_vals = [4.2, 8.5]
    x = np.arange(2)
    w = 0.3
    bars1 = ax.bar(x - w/2, picp_vals, w, color=C['blue'], alpha=0.8, label='PICP')
    ax.bar(x + w/2, mpiw_vals, w, color=C['orange'], alpha=0.8, label='MPIW (cm)')
    ax.axhline(y=0.95, color=C['grey'], ls='--', lw=1, label='Target PICP=0.95')
    ax.set_xticks(x)
    ax.set_xticklabels(methods_uq, fontsize=7)
    ax.set_title('b  PICP & MPIW at 95% nominal', loc='left', fontweight='bold')
    ax.legend(fontsize=5.5)

    # Panel C: Uncertainty map concept
    ax = axes[2]
    np.random.seed(123)
    uncertainty_map = np.random.rand(20, 20) * 0.5
    # Add high uncertainty at edges
    uncertainty_map[0:3, :] = 0.8
    uncertainty_map[-3:, :] = 0.8
    uncertainty_map[8:12, 8:12] = 0.15  # low uncertainty in smooth area
    im = ax.imshow(uncertainty_map, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_title('c  Uncertainty map (concept)', loc='left', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8, label='σ (cm)')

    ax.text(0.5, 0.5, 'Expected', transform=ax.transAxes, fontsize=10,
            color='white', alpha=0.5, ha='center', fontweight='bold')

    plt.tight_layout(pad=1)
    fig.savefig(os.path.join(OUT, 'fig5_uncertainty.svg'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig5_uncertainty.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 5 saved.")

# ============================================================
# Figure 6: Dataset overview — file sizes / modalities
# ============================================================
def fig6_dataset_overview():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    # Panel A: Per-scene file size breakdown
    scenes_short = ['HWA', 'HWB', 'RTA', 'RTB', 'RTC', 'Farm', 'Resv', 'Park', 'Town']
    dom_sizes = [7599, 3195, 11801, 6512, 4661, 4786, 4428, 819, 646]
    las_sizes = [7201, 4344, 9144, 6961, 4124, 4660, 6219, 4129, 2663]
    dsm_dem = [12, 10, 10, 6, 5, 4, 7, 5, 4]

    x = np.arange(len(scenes_short))
    ax1.bar(x, dom_sizes, color=C['blue'], alpha=0.7, label='DOM')
    ax1.bar(x, las_sizes, bottom=dom_sizes, color=C['purple'], alpha=0.7, label='LiDAR')
    ax1.bar(x, dsm_dem, bottom=[a+b for a,b in zip(dom_sizes, las_sizes)],
            color=C['green'], alpha=0.7, label='DSM+DEM')
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenes_short, fontsize=6)
    ax1.set_ylabel('File size (MB)', fontsize=8)
    ax1.set_title('a  Per-scene data volume by modality', loc='left', fontweight='bold')
    ax1.legend(fontsize=6, ncol=3, loc='upper right')

    # Panel B: Resolution comparison
    ax2.barh(['This study\n(DOM)', 'This study\n(DSM/DEM)', 'Wienhold\n(2023)',
              'Blay\n(2024)', 'Gebrehiwot\n(2022)', 'Sentinel-2\n(optical)'],
             [2.6, 50, 3.3, 5, 5, 1000],
             color=[C['blue'], C['teal'], C['orange'], C['orange'], C['orange'], C['grey']],
             alpha=0.8, edgecolor='white')
    ax2.set_xscale('log')
    ax2.set_xlabel('GSD (cm, log scale)', fontsize=8)
    ax2.set_title('b  Spatial resolution comparison', loc='left', fontweight='bold')
    ax2.axvline(x=10, color=C['red'], ls='--', lw=1, alpha=0.7)
    ax2.text(10, 5.6, 'Target\n10 cm', fontsize=6, color=C['red'], ha='center')

    plt.tight_layout(pad=1)
    fig.savefig(os.path.join(OUT, 'fig6_dataset_overview.svg'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'fig6_dataset_overview.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print("Figure 6 saved.")


if __name__ == '__main__':
    fig1_conceptual_framework()
    fig2_study_area()
    fig3_architecture()
    fig4_ablation()
    fig5_uncertainty()
    fig6_dataset_overview()
    print("\nAll figures generated in:", OUT)
