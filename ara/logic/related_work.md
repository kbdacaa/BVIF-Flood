# Related Work — BVIF-Flood

## RW01: EBVIF — Equivariant Bayesian Hyperspectral Imaging
- **Authors**: Dian, R., Wang, N., Guo, A., & Li, S. (2026)
- **DOI**: 10.1109/TPAMI.2026.3682543
- **Venue**: IEEE TPAMI
- **Type**: extends (core framework source)
- **Delta**: BVIF-Flood replaces the hyperspectral Mosaic/PAN fusion problem with flood depth super-resolution; replaces PSF/SRF degradation with hydraulic constraints; reinterprets the f+g decomposition with physical meaning
- **Claims affected**: C01, C02, C03, C06, C08

## RW02: EFN — Equivariant High-Resolution Hyperspectral Imaging
- **Authors**: Wang, N., Guo, A., Dian, R., & Li, S. (2026)
- **DOI**: 10.1109/TIP.2026.3657219
- **Venue**: IEEE TIP
- **Type**: extends (companion work to RW01)
- **Delta**: EFN provides the unsupervised EI training framework and learnable SRF that EBVIF extends with Bayesian VI. BVIF-Flood inherits the EI prior from this lineage.
- **Claims affected**: C03

## RW03: Equivariant Bootstrapping for UQ
- **Authors**: Tachella, J. & Pereyra, M. (2024)
- **DOI**: arXiv:2310.11838
- **Venue**: AISTATS 2024 (Oral), PMLR 238:4141–4149
- **Type**: bounds (theoretical foundation for EI-based UQ)
- **Delta**: Provides theoretical justification for why equivariant priors improve uncertainty calibration. BVIF-Flood applies this principle to flood depth rather than generic imaging inverse problems.
- **Claims affected**: C05

## RW04: BCNN Urban Flood Inundation
- **Authors**: Zheng, X. & Zheng, M. (2024)
- **DOI**: 10.1007/s00477-024-02814-z
- **Venue**: Stochastic Environmental Research and Risk Assessment, 38, 4485–4500
- **Type**: baseline (serves as comparison method)
- **Delta**: BCNN uses MC Dropout for UQ on 2D flood maps. BVIF-Flood adds principled Bayesian VI, sparse residual decomposition, EI prior, and UAV-scale resolution.
- **Claims affected**: C04, C05

## RW05: BNN + SHAP Flood Forecasting
- **Authors**: Chu, W., Zhang, C., Li, H., et al. (2024)
- **DOI**: 10.1016/j.jag.2024.103261
- **Venue**: Intl. J. Applied Earth Observation and Geoinformation
- **Type**: bounds (methodological reference for VI-BNN in hydrology)
- **Delta**: Demonstrates that VI-BNN with spatiotemporal effects achieves state-of-the-art flood forecasting. BVIF-Flood extends VI-BNN to spatial super-resolution rather than temporal forecasting.
- **Claims affected**: C04, C05

## RW06: UAV-FIDM
- **Authors**: Wienhold, K.J., Li, D., Fang, Z.N., et al. (2023)
- **DOI**: 10.3390/hydrology10080160
- **Venue**: Hydrology, 10(8), 160
- **Type**: baseline (two-stage UAV flood mapping)
- **Delta**: UAV-FIDM is a rule-based two-stage method (classify water, subtract DEM). BVIF-Flood is single-stage, Bayesian, and learns the fusion end-to-end.
- **Claims affected**: C04, C07

## RW07: Deep Learning vs. GFI for 3D Flood
- **Authors**: Gebrehiwot, A. & Hashemi-Beni, L. (2022)
- **Venue**: Remote Sensing
- **Type**: bounds (UAV flood DL baseline)
- **Delta**: Demonstrated that deep learning (VGG-16 FCN) achieves 98% flood boundary accuracy from UAV imagery but depth estimation still relies on DEM subtraction. BVIF-Flood unifies these steps.
- **Claims affected**: C04

## RW08: 3D Flood Mapping UAV + LiDAR
- **Authors**: Blay, T. et al. (2024)
- **Venue**: IGARSS 2024
- **Type**: bounds (LiDAR + UAV flood mapping)
- **Delta**: Uses deep learning for extent + LiDAR DEM for depth, similar to RW07. BVIF-Flood jointly uses both modalities in a single Bayesian framework.
- **Claims affected**: C04, C07

## RW09: SRGAN for Flood Image Recognition
- **Authors**: Zeng, S. et al. (2024)
- **Venue**: Journal of Hydrology
- **Type**: bounds (super-resolution in flood context)
- **Delta**: First work to apply SR to flood imagery, but for recognition (classification), not depth regression. BVIF-Flood does SR specifically for depth estimation with UQ.
- **Claims affected**: C04

## RW10: GCRDN — Sparse Attention Remote Sensing SR
- **Authors**: Barman, N. & Deka, B. et al. (2023)
- **DOI**: 10.1109/JSTARS.2023.3273081
- **Venue**: IEEE JSTARS
- **Type**: bounds (sparse representation in remote sensing SR)
- **Delta**: Combines sparse attention with residual learning for remote sensing image super-resolution. BVIF-Flood's sparsity is physical (flood coverage) rather than attention-based.
- **Claims affected**: C01

## RW11: BEW-YOLOv8 Multi-Scale Flood Depth
- **Authors**: Liu, Y. et al. (2024)
- **Venue**: Journal of Hydrology
- **Type**: baseline (YOLO-based depth estimation)
- **Delta**: Object-detection approach to flood depth. BVIF-Flood is a dense prediction approach with Bayesian UQ.
- **Claims affected**: C04

## RW12: CSF LiDAR Ground Filtering
- **Authors**: Zhang, W., Qi, J., Wan, P., et al. (2016)
- **DOI**: 10.3390/rs8060501
- **Venue**: Remote Sensing, 8(6), 501
- **Type**: imports (used in data preprocessing pipeline)
- **Delta**: CSF is used for ground/non-ground classification in LiDAR point clouds to derive DEM and nDSM. Not modified; used as-is in preprocessing.
- **Claims affected**: C07 (data processing)

## RW13: VAE Reparameterization
- **Authors**: Kingma, D.P. & Welling, M. (2014)
- **DOI**: arXiv:1312.6114
- **Venue**: ICLR 2014
- **Type**: imports (foundational method)
- **Delta**: The reparameterization trick enables gradient-based training of the variational posterior. BVIF-Flood uses it for all four sub-networks.
- **Claims affected**: C02, C03

## RW14: Flood Inundation Modelling Review
- **Authors**: Teng, J., Jakeman, A.J., Vaze, J., et al. (2017)
- **DOI**: 10.1016/j.envsoft.2016.11.012
- **Venue**: Environmental Modelling & Software, 90, 201–216
- **Type**: bounds (literature review establishing problem context)
- **Delta**: Comprehensive review of flood inundation methods. BVIF-Flood addresses the "uncertainty analysis" gap identified in this review.
- **Claims affected**: None directly (background context)

## RW15: UAVs in Disaster Management Review
- **Authors**: Munawar, H.S., Ullah, F., Qayyum, S., & Shahzad, D. (2021)
- **DOI**: 10.3390/rs13142747
- **Venue**: Remote Sensing, 13(14), 2747
- **Type**: bounds (application context)
- **Delta**: Review of UAV + DL for disaster management. Identifies multi-modal fusion as a key gap, which BVIF-Flood addresses.
- **Claims affected**: C07 (motivates dataset contribution)
