# Evidence Index — BVIF-Flood

This directory contains raw experimental evidence supporting the claims in `logic/claims.md`.
**Status (2026-06-08): 2 tables populated with real UAV dataset statistics. Remaining tables pending experiment execution (E01-E06).**

## Evidence-to-Claims Mapping

| Evidence File | Type | Source | Claims Verified | Status |
|--------------|------|--------|-----------------|--------|
| [table1_scene_statistics.md](tables/table1_scene_statistics.md) | Table | paper_draft.md §3.3 | C01, C07 | PENDING |
| [table2_main_results.md](tables/table2_main_results.md) | Table | paper_draft.md §4.3 | C04 | PENDING |
| [table3_ablation_results.md](tables/table3_ablation_results.md) | Table | paper_draft.md §4.4 | C01, C02, C03, C06 | PENDING |
| [table4_uncertainty_calibration.md](tables/table4_uncertainty_calibration.md) | Table | paper_draft.md §4.5 | C05 | PENDING |
| [table5_physical_consistency.md](tables/table5_physical_consistency.md) | Table | paper_draft.md §4.5 | C06 | PENDING |
| [table6_computational_efficiency.md](tables/table6_computational_efficiency.md) | Table | paper_draft.md E06 | C04 | PENDING |
| [fig1_calibration_curves.md](figures/fig1_calibration_curves.md) | Figure | paper_draft.md §4.5 | C05 | PENDING |
| [fig2_ablation_contributions.md](figures/fig2_ablation_contributions.md) | Figure | paper_draft.md §4.4 | C01, C02, C03, C06 | PENDING |
| [fig3_uncertainty_maps.md](figures/fig3_uncertainty_maps.md) | Figure | paper_draft.md §4.5 | C05 | PENDING |
| [fig4_depth_comparison.md](figures/fig4_depth_comparison.md) | Figure | paper_draft.md §4.3 | C04 | PENDING |
| [fig5_flood_coverage_histogram.md](figures/fig5_flood_coverage_histogram.md) | Figure | paper_draft.md §3.3 | C01, C07 | PENDING |

## Instructions for Filling Evidence

After running experiments (E01–E06), populate each evidence file with:
1. **Exact numerical values** (never rounded or approximated)
2. **Source labels** matching the paper's table/figure numbering
3. **Standard deviations** from cross-validation folds
4. **Statistical test results** (p-values, confidence intervals)

## Data Provenance

All evidence is derived from the Typhoon UAV Multi-Modal Dataset:
- **Location**: Yangjiang City, Guangdong Province, China
- **Event**: Typhoon "桦加沙", September–October 2025
- **Acquisition**: DJI M350 RTK + Zenmuse P1 (RGB) + Zenmuse L2 (LiDAR)
- **Processing**: DJI Terra / Agisoft Metashape (SfM), CSF (ground filtering), ICP (co-registration)
