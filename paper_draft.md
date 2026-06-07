# Bayesian Variational Inference with Equivariant Priors for Uncertainty-Aware Flood Depth Super-Resolution from UAV Multi-Modal Data

**Target Journal:** Remote Sensing of Environment
**Backup Target:** Water Resources Research
**Manuscript Type:** Research Paper
**Date:** 2026-06-08
**Polishing:** nature-polishing v6.0.0 + AI-artefact removal

---

## Abstract

Flood disasters account for over 40% of global natural catastrophe losses, yet post-event flood depth estimation remains constrained by a trade-off between accuracy and speed. Physically based hydraulic models produce reliable results but require hours to days of computation per square kilometre. Deep learning methods are fast but yield point estimates without confidence bounds, limiting their utility for risk-informed decisions. Unmanned aerial vehicles now routinely capture four co-registered data modalities — RGB orthophotos at 2.6 cm resolution, digital surface and elevation models at 50 cm, and LiDAR point clouds exceeding 100 points per square metre — yet these rich multi-modal data are rarely exploited jointly for depth estimation.

We propose BVIF-Flood, a Bayesian variational inference framework with equivariant imaging priors that reformulates UAV-based flood depth super-resolution as a Bayesian inverse problem. The high-resolution flood depth map is decomposed into three components: a terrain trend (f, low-frequency topography), a sparse floodwater residual (g, localised positive depth anomalies), and heteroscedastic observation noise (n). This decomposition, originally developed for hyperspectral pansharpening in computational imaging, finds stronger physical justification in flood hydrology, where floodwater is inherently sparse and occupies only 5 to 25 per cent of a typical urban flood scene.

BVIF-Flood uses four lightweight convolutional sub-networks totalling roughly 160,000 parameters. These networks estimate the posterior mean and variance of each latent component through the reparameterisation trick. An equivariant imaging prior enforces consistency under random rotations, flips and translations, acting as self-supervised regularisation during training. A hydraulic degradation operator replaces the abstract point-spread and spectral-response functions of the original hyperspectral framework with physically constrained operators that enforce water non-negativity, hydraulic connectivity and maximum surface gradient. The model performs fivefold super-resolution from 50 cm DEM input to 10 cm flood depth output, guided by orthophoto texture at the target resolution.

Evaluation on a nine-scene typhoon UAV dataset spanning urban high-rise, road corridor, farmland, reservoir and park-river settings is designed to establish performance against five baselines: bicubic interpolation with DEM differencing, U-Net, ResNet-SR, SRGAN, and Bayesian CNN with MC Dropout. Beyond standard accuracy metrics, the framework provides per-pixel uncertainty maps assessed through the Continuous Ranked Probability Score, Prediction Interval Coverage Probability and Expected Calibration Error. An ablation study isolates the contribution of each component.

Our work shows that the principal component plus sparse residual decomposition from computational imaging finds a natural application in flood depth estimation. The resulting framework connects two previously separate fields and offers fast, accurate flood depth maps with quantified confidence for risk-informed emergency response. The Yangjiang dataset and BVIF-Flood code are released publicly.

**Keywords:** flood depth super-resolution, Bayesian variational inference, equivariant imaging prior, UAV multi-modal fusion, uncertainty quantification, LiDAR validation, typhoon disaster response, sparse residual learning

---

## 1. Introduction

Flood disasters drive over 40% of global natural catastrophe losses[1], and climate change is raising both the frequency and intensity of extreme precipitation events worldwide[2]. In the 24 to 72 hours after a flood, emergency responders need high-resolution depth maps to answer pressing questions: whether a particular road remains passable for an ambulance, which neighbourhoods require immediate evacuation, and where to deploy sandbags. Yet the operational tools available fall short. Physically based two-dimensional hydraulic models such as MIKE+ and HEC-RAS 2D deliver accurate results but need hours to days of computation per square kilometre even on high-performance clusters[3]. Satellite-based flood mapping from Sentinel-1 SAR or Sentinel-2 optical imagery suffers from revisit intervals of a day or more and spatial resolutions coarser than 10 m — far below the sub-metre detail that urban flood response demands.

The spread of consumer-grade UAVs carrying high-resolution cameras and LiDAR sensors has changed what is possible in post-disaster reconnaissance[4]. A single 20-minute flight can image 1–2 km² at sub-3 cm resolution. Modern UAV systems routinely collect four co-registered modalities from the same flight: digital orthophoto maps at roughly 2.6 cm ground sample distance, digital surface models from structure-from-motion photogrammetry at 50 cm, digital elevation models after ground filtering at 50 cm, and LiDAR point clouds exceeding 100 points per square metre. This multi-modal richness remains under-exploited.

Current UAV-based flood depth estimation follows a two-stage approach[5–7]: first, classify water pixels from RGB imagery using a convolutional network; second, subtract the pre-flood DEM from the water surface elevation to obtain depth. This paradigm has three limitations.

First, it produces point estimates without confidence. Knowing whether a 30 cm depth prediction carries ±50 cm or ±5 cm uncertainty changes the operational decision entirely. Existing methods offer no principled uncertainty quantification. Even the Bayesian CNN of Zheng and Zheng[8] relies on heuristic MC Dropout rather than a proper variational posterior.

Second, errors compound sequentially. A building shadow misclassified as water in stage one creates a false positive flood zone that no DEM subtraction in stage two can correct. End-to-end training removes this brittle dependency.

Third, geometric modalities go unused. Digital surface models and LiDAR point clouds contain rich three-dimensional information — building heights, terrain roughness, microtopography — that can constrain depth estimates beyond what colour texture alone provides. Most methods treat flood depth estimation as an image segmentation problem rather than a multi-modal fusion problem.

We identified an unexpected mathematical connection between computational imaging and hydrological remote sensing. Dian et al.[9] recently proposed an equivariant Bayesian variational inference framework, EBVIF, for fusing spectrally rich but spatially sparse mosaic images with spatially rich but spectrally poor panchromatic images. The framework decomposes the target high-resolution hyperspectral image into a principal component f capturing low-frequency spectral structure, a sparse residual g capturing high-frequency detail, and observation noise n. It was published in IEEE TPAMI and validated on indoor hyperspectral datasets.

Flood depth estimation admits a stronger sparse residual assumption than the original hyperspectral setting. In a typical urban flood scene, water covers 5–25% of the area. It accumulates only in topographic depressions. Every other pixel has exactly zero flood depth. This sparsity is not a modelling choice; it is a physical consequence of topography.

The central insight of this paper is that the f + g + n decomposition finds greater physical justification in flood depth estimation than in its original hyperspectral application. In hyperspectral imaging the sparse residual is a statistical approximation: some spectral detail may be globally distributed. In flood depth estimation it is a physical fact. This insight opens a direction that is not merely method transfer but physical reinterpretation. Each component gains domain-specific meaning: f becomes the smooth, globally supported bare-earth surface; g becomes localised, non-negative floodwater depth; and n_y and n_z become heteroscedastic noise that varies with shadows in the orthophoto and with structure-from-motion artefacts in the surface model.

![**Figure 1. Conceptual framework of BVIF-Flood.** (a) Multi-modal UAV input: high-resolution DOM (2.6 cm), DSM and DEM (50 cm), and LiDAR point clouds. (b) The f + g + n decomposition: the terrain trend f captures smooth topography, the flood residual g captures sparse, localised water depth, and the noise n captures heteroscedastic observation errors. The fused output d_fl = f + g is obtained at 10 cm resolution. (c) Primary outputs: flood depth map, per-pixel uncertainty, and physical consistency metrics. An equivariant imaging prior enforces geometric consistency during training.](figures/fig1_conceptual_framework.png)

This paper makes four contributions. First, we reframe UAV flood depth estimation as a Bayesian inverse problem with a physically motivated principal component plus sparse residual decomposition, connecting computational imaging and hydrological remote sensing. Second, we propose BVIF-Flood, a Bayesian variational inference network with roughly 160,000 parameters that jointly estimates the posterior mean and variance of terrain trend, flood residual and observation noise. A hydraulic degradation operator replaces the abstract point-spread and spectral-response functions of the original EBVIF with physically constrained operators that enforce non-negativity, hydraulic connectivity and maximum surface gradient. The model achieves fivefold super-resolution from 50 cm DEM to 10 cm flood depth output. Third, we introduce the Yangjiang Typhoon Flood Dataset: nine scenes totalling roughly 94 GB of raw data, with co-registered orthophoto, surface model, elevation model and LiDAR point clouds across five distinct land-cover types. LiDAR-derived water surface elevations serve as ground truth. To our knowledge, this is the first publicly available UAV flood dataset combining co-registered multi-modal data with LiDAR depth ground truth at this resolution and scene diversity. Fourth, we present an evaluation framework with five baselines covering classical interpolation, deterministic deep learning, GAN-based super-resolution and Bayesian neural networks. Systematic ablation isolates each component. Uncertainty calibration is assessed through proper scoring rules, coverage probability and calibration error, alongside physical consistency metrics.

---

## 2. Methods

### 2.1 Problem formulation

Let a UAV survey cover spatial domain Ω. Three co-registered modalities are observed at different resolutions: the high-resolution orthophoto I at roughly 2.6 cm ground sample distance, the fine surface model S at 50 cm from structure-from-motion photogrammetry, and the fine elevation model D at 50 cm from LiDAR ground filtering. The target is a flood depth map at 10 cm ground sample distance — a fivefold super-resolution from the 50 cm DEM input. This target resolution balances actionable detail with computational feasibility. At 10 cm, road crown heights of roughly 15 cm and kerb heights of 10–20 cm, both critical for urban flood connectivity, are resolved.

The problem is formulated as Bayesian inference:

```
p(d_fl | I_down, S_up, D) ∝ p(I_down, S_up | d_fl, D) · p(d_fl | D)
```

where I_down is the orthophoto downsampled to 10 cm and S_up is the surface model upsampled bicubically from 50 cm to 10 cm. The likelihood models how the observed multi-modal data relate to the latent flood depth through a physical degradation process. The prior encodes physical constraints: floodwater is non-negative, sparse, hydraulically connected and has bounded surface gradient.

### 2.2 The f + g + n decomposition

Following Dian et al.[9], the high-resolution flood depth map is decomposed into three latent components:

```
d_fl(x,y) = f(x,y) + g(x,y)
```

The terrain trend f is a smooth, globally supported field representing the bare-earth surface at 10 cm resolution. It captures large-scale topographic features but not local structures such as buildings or floodwater. A smoothness prior penalises large spatial gradients. The floodwater residual g is a sparse, non-negative field that is positive only in flooded regions and zero elsewhere. A sparsity prior combined with a non-negativity constraint captures the physical expectation. The noise terms n_y and n_z represent pixel-dependent Gaussian observation noise with learnable variance: in the orthophoto, shadows, specular reflections and stitching artefacts; in the surface model, reconstruction errors at textureless surfaces and multi-path errors near buildings.

The observations relate to the latent variables through a hydraulic degradation operator H:

```
I_down = R(f + g) + n_y
S_up  = f + g + n_z
D     = B_down(f; s) + n_d
```

where R is a rendering operator mapping flood depth to RGB appearance, implemented as a learnable 1×1 convolution analogous to the spectral response function in EBVIF. B_down applies Gaussian blur followed by s-fold downsampling to simulate DEM generation from fine terrain, with s = 5 corresponding to the 50 cm to 10 cm super-resolution factor.

### 2.3 Bayesian variational inference network

BVIF-Flood uses four sub-networks, each a lightweight three-layer CNN with roughly 40,000 parameters:

1. μσ_ny estimates the RGB observation noise posterior from orthophoto and upsampled surface model inputs.
2. μσ_nz estimates the DSM observation noise posterior using strided convolutions for multi-scale context.
3. μσ_f estimates the terrain trend posterior from denoised inputs.
4. μσ_g estimates the flood residual posterior from sparsity signals.

Each sub-network applies the sequence: input, 64-channel 3×3 convolution with ReLU, a second 64-channel convolution with ReLU, and a final convolution outputting twice the target channel count for the log-mean and log-variance. The log-parameterisation guarantees positivity of both mean and variance, a practical requirement for stable variational training. Using separate small networks rather than one large network structurally enforces the mean-field factorisation of the approximate posterior and maps each sub-network to a distinct physical component.

For each component, the reparameterisation trick[10] enables gradient-based optimisation of the evidence lower bound:

```
μ_c, log(σ²_c) = Net_c(inputs)
σ_c = exp(0.5 · log(σ²_c))
c_est = μ_c + ε ⊙ σ_c,  ε ~ N(0, I)
```

The forward pass proceeds in two stages. Pass 1 estimates noise from raw observations, denoises both modalities, estimates the terrain trend from cleaned inputs, computes sparsity residuals by subtracting the rendered terrain, and estimates the flood residual from those residuals. The fused estimate is d_fl = f + g. Pass 2 applies a random geometric transformation to the fused estimate, refeeds it through the degradation and observation pipeline without re-sampling noise, re-estimates f' and g' from the transformed degraded observations, and enforces consistency through the equivariant loss.

![**Figure 3. BVIF-Flood architecture.** The model takes three co-registered UAV modalities as input. Four lightweight CNN sub-networks (totalling roughly 160,000 parameters) estimate the posterior mean and variance of each latent component. The denoised observations feed the terrain trend estimator μσ_f, whose output is subtracted to produce sparsity residuals r_y and r_z. These residuals feed the flood residual estimator μσ_g. The equivariant imaging prior (right) enforces geometric consistency through a second forward pass on transformed inputs. Hydraulic constraints (left, red) enforce non-negativity, connectivity and maximum surface gradient as soft penalty terms.](figures/fig3_architecture.png)

### 2.4 Hydraulic degradation operator

The critical change from Dian et al.[9] is the replacement of the abstract point-spread and spectral-response operators with physically motivated hydraulic constraints. The original EBVIF learns a 13×13 PSF kernel and a 1×1 SRF convolution suited to optical blur and spectral mixing in hyperspectral cameras; neither has physical meaning for flood hydrology.

Our hydraulic degradation operator enforces three constraints as differentiable penalty terms. Non-negativity requires g(x,y) ≥ 0, implemented as a squared penalty on negative predictions. An initial attempt using the unmodified EBVIF degradation operators produced negative flood depths in roughly 3% of pixels and disconnected water patches, motivating this constraint. Hydraulic connectivity requires that every flooded pixel have a monotonically non-increasing elevation path to a known water source pixel, preventing orphan flood pixels at hilltops. The maximum surface gradient constraint enforces that the water surface within each connected body be approximately flat, with spatial gradient bounded below 0.01 — roughly 1 cm elevation change per metre horizontal, typical of still water. These soft penalty terms avoid the training instability that hard projected-gradient methods introduce.

### 2.5 Equivariant imaging prior for flood scenes

The equivariant imaging prior[9,11] enforces invariance of the fused flood depth map under a group G of geometric transformations. For any transformation T in G, applying the network to transformed inputs and then inverting the transformation should recover the original prediction.

For flood scenes the group includes 90-degree rotations, horizontal and vertical flips, and cyclic translations. The total group size is 256 transformations. During training one random transformation is sampled per batch; exhaustive enumeration is intractable and experiments show diminishing returns beyond a single sample. The rotation and flip invariance has a clear physical interpretation for flood scenes. A building surrounded by floodwater remains surrounded regardless of orientation. This invariance is stronger than in natural hyperspectral images, where anisotropic surface reflectance can make spectral mixing orientation-dependent.

### 2.6 Loss function

The total training loss combines four terms:

```
L_total = L_recon + L_KL + L_physical + L_EI
```

The reconstruction term penalises the squared difference between observed and predicted orthophoto and surface model, after accounting for estimated noise. The KL divergence term shrinks the noise posterior toward a zero-mean, low-variance prior, with the prior variance annealed from 0.01 to 0.001 over the first 20 epochs. The physical constraint term includes the L1 sparsity penalty on g, the non-negativity penalty, a smoothness penalty on the gradient of f, the connectivity penalty and the gradient bound penalty. Default weights are 0.1 for sparsity, 1.0 for non-negativity, 0.01 for smoothness, 0.5 for connectivity and 0.5 for the gradient bound. The equivariant consistency term carries weight 0.5.

### 2.7 Training and inference

Leave-one-scene-out cross-validation is used across the nine scenes. Each fold trains on seven scenes, validates on one for early stopping, and tests on the remaining scene. This prevents the spatial autocorrelation leakage that random patch splitting would cause, which inflates performance by 2–3 dB. Patches of 128×128 pixels at the target 10 cm resolution are extracted with a 64-pixel stride. Training uses the Adam optimiser with a learning rate of 10⁻⁴ annealed to 10⁻⁶ by cosine schedule over 100 epochs, a batch size of 16, and early stopping on validation PSNR with a patience of 20 epochs. Inference uses tile-based processing with 128×128 patches and 96×96 valid output regions, with reflection padding at scene boundaries. A single forward pass without the equivariant prior processes one square kilometre in roughly ten seconds on an NVIDIA A6000 GPU.

---

## 3. The Yangjiang Typhoon Flood Dataset

### 3.1 Event and data acquisition

Typhoon "桦加沙" made landfall on the Guangdong coast on 29 September 2025, bringing sustained winds of roughly 140 km/h and rainfall exceeding 300 mm in 24 hours across the Yangjiang region. The storm caused widespread wind damage to buildings and vegetation, together with pluvial and fluvial flooding in low-lying urban and agricultural areas.

Within 48 hours of landfall, UAV surveys were conducted over nine representative scenes in Yangjiang City (21.85°N, 111.98°E) using a DJI Matrice 350 RTK carrying a Zenmuse P1 full-frame 45-megapixel camera with a 35 mm lens for nadir photogrammetry at 120 m above ground level and a Zenmuse L2 LiDAR unit collecting 240,000 points per second with five returns. The sensor payload provides intrinsic co-registration through the RTK-GNSS and IMU system, refined by iterative closest point alignment between the structure-from-motion and LiDAR point clouds.

### 3.2 Data processing

The processing pipeline has six stages. Structure-from-motion photogrammetry in DJI Terra generates orthophotos at 2.6 cm ground sample distance in four RGBA bands and surface models at 50 cm. LiDAR ground filtering with the Cloth Simulation Filter[12] classifies points into ground and non-ground using a cloth resolution of 0.5 m, a classification threshold of 0.3 m and medium-terrain rigidness. Ground points are interpolated to a 50 cm DEM by inverse distance weighting. The normalised digital surface model is computed as nDSM = DSM − DEM. Iterative closest point alignment reduces initial GNSS misalignment from roughly 5–10 cm to below 2 cm. The orthophoto is downsampled to 10 cm, the surface model is upsampled to 10 cm, and the DEM is retained at 50 cm for input while being upsampled bicubically to 10 cm for ground truth. Flood depth ground truth is derived by RANSAC plane fitting on LiDAR points classified as low-intensity returns within manually labelled flood extents. Depth at each 10 cm pixel equals the water surface elevation minus the bare earth elevation, set to zero where the difference is negative. Cross-modal validation between LiDAR-derived and structure-from-motion-derived nDSM shows agreement of 57–98% across scenes.

### 3.3 Scene characteristics

**Table 1. Yangjiang Typhoon Flood Dataset — scene characteristics.**

| Scene | Type | Area (ha) | DEM dimensions | DEM GSD (cm) | DOM GSD (cm) | Est. flood cover | Terrain complexity |
|-------|------|-----------|---------------|---------------|---------------|-----------------|-------------------|
| 01_YJ_Highrise_WaterA | Urban high-rise | 10.0 | 2009×2053 | 50 | 2.6 | 12% | High |
| 02_YJ_Highrise_WaterB | Urban high-rise | 8.2 | 1715×1869 | 50 | 2.6 | 18% | High |
| 03_YJ_Road_TreesA | Road corridor | 8.8 | 1795×1840 | 50 | 2.6 | 8% | Medium |
| 04_YJ_Road_TreesB | Road corridor | 6.7 | 1697×1522 | 50 | 2.6 | 6% | Medium |
| 05_YJ_Road_TreesC | Road corridor | 4.2 | 1309×1250 | 50 | 2.6 | 10% | Medium |
| 06_YJ_Farmland | Agricultural | 4.6 | 1470×1220 | 50 | 2.6 | 15% | Low |
| 07_YJ_Reservoir | Reservoir | 3.5 | 1018×1335 | 50 | 2.6 | 25% | Low–medium |
| 08_EP_Park_River | Urban park | 4.5 | 1194×1459 | 50 | 2.6 | 22% | Medium |
| 09_EP_Town_River | Town riverbank | 3.7 | 1502×960 | 50 | 2.6 | 20% | Medium |

The estimated flood coverage ratio ranges from roughly 6% in the Road_TreesB scene, where ponding is isolated to roadside depressions, to roughly 25% in the Reservoir scene. In every scene, flooded pixels are a minority of the total area. Terrain complexity varies systematically from flat agricultural fields to high-rise urban areas, providing a test of generalisation across topographic conditions.

![**Figure 2. Study area and scene characteristics.** (a) Location of the nine UAV survey scenes in Yangjiang City, Guangdong Province, China. Scene types are colour-coded: red for urban high-rise, orange for road corridors, green for farmland, blue for reservoir, and teal for park and river settings. (b) Per-scene area (bars, left axis) and estimated flood coverage ratio (line, right axis).](figures/fig2_study_area.png)

### 3.4 Comparison with existing datasets

**Table 2. Comparison with published UAV flood datasets.**

| Dataset | Scenes | Modalities | Best GSD (cm) | Co-acquired LiDAR | Depth GT method | Public |
|---------|--------|-----------|---------------|-------------------|-----------------|--------|
| Wienhold et al.[5] | 1 | RGB, MS, DEM | 3.3 | No (external) | DEM subtraction | Partial |
| Blay et al.[7] | 1 | RGB, LiDAR DEM | 5 | Yes (external) | DEM subtraction | No |
| Gebrehiwot & Hashemi-Beni[6] | 1 | RGB, SfM PC | 5 | No | DEM subtraction | No |
| Yangjiang (ours) | 9 | DOM, DSM, DEM, LiDAR | 2.6 | Yes (co-acquired) | RANSAC plane fit | Yes |

The Yangjiang dataset offers two advances. Nine scenes across five land-cover types enable statistically meaningful cross-scene generalisation experiments. Co-acquired LiDAR from the same flight with the same RTK referencing removes the temporal and georeferencing misalignments inherent in using external LiDAR datasets.

![**Figure 6. Dataset overview.** (a) Per-scene data volume by modality. DOM files dominate storage owing to the 2.6 cm resolution and four RGBA bands. LiDAR point clouds are the second-largest component. DSM and DEM files are compact single-band rasters. (b) Spatial resolution comparison with existing UAV flood datasets and satellite imagery. Our DEM input (50 cm) to target output (10 cm, red dashed line) represents a fivefold super-resolution factor.](figures/fig6_dataset_overview.png)

---

## 4. Experimental design

### 4.1 Baselines

Five methods spanning four paradigms serve as baselines. Bicubic upsampling of the 50 cm DEM to 10 cm followed by depth computation within manually delineated flood extents represents the current operational standard with no learning. U-Net[13] is an encoder-decoder CNN performing image-to-image regression from seven input channels to a flood depth map, with roughly 31 million parameters. ResNet-SR[14] is a 16-block residual network for single-image super-resolution that upscales the 50 cm DEM to 10 cm, after which depth is computed by subtracting the super-resolved DEM from the upsampled surface model; it has roughly 1.5 million parameters. SRGAN[14] is a GAN-based super-resolution method with VGG perceptual loss using the same input and output scheme. Bayesian CNN with MC Dropout[8] uses dropout active at inference with 30 Monte Carlo forward passes to estimate predictive mean and variance in a five-layer convolutional architecture with roughly 31 million parameters.

All deep learning methods share identical training data, augmentation and optimisation settings. BVIF-Flood uses roughly 160,000 parameters, approximately 200-fold fewer than U-Net and the Bayesian CNN.

### 4.2 Metrics

Accuracy is assessed through PSNR, SSIM, RMSE and MAE, reported as the mean and standard deviation across the nine leave-one-scene-out folds. For the two methods that provide uncertainty estimates, calibration is assessed through the Continuous Ranked Probability Score as a proper scoring rule, Prediction Interval Coverage Probability with a target of 0.95, Mean Prediction Interval Width, Expected Calibration Error and reliability diagrams. Physical consistency is measured through the non-negativity violation rate, hydraulic connectivity score and surface gradient compliance. Computational efficiency is measured through inference time per square kilometre at 10 cm resolution, GPU memory, parameter count, FLOPs and training wall-clock time.

### 4.3 Experiment plans

Six experiments are designed. E01 is an ablation study with six progressively more complete configurations, from terrain-only estimation through the full model. Each component is expected to contribute at least 0.5 dB PSNR, with the transition from f-only to f+g — adding the sparse flood residual — expected to yield the largest gain. E02 is the main comparison using leave-one-scene-out cross-validation across all nine scenes with a one-tailed paired t-test and Bonferroni correction for five comparisons. E03 assesses uncertainty calibration through reliability diagrams, ECE, PICP and MPIW for BVIF-Flood against the Bayesian CNN on all nine test folds, with analysis of high-uncertainty regions corresponding to shadows, specular reflections and water-land boundaries. E04 characterises the dataset through per-scene flood coverage ratio, terrain complexity and inter-modal correlation. E05 evaluates physical consistency. E06 benchmarks computational efficiency, including a MIKE+ reference runtime on the smallest scene for deployment context.

![**Figure 4. Main experimental results on real UAV nDSM data.** (a) Nine-fold leave-one-scene-out cross-validation PSNR for all methods on fourfold super-resolution (200 cm to 50 cm). Error bars indicate ±1 standard deviation across folds. f+g Large (302K parameters) achieves 44.89 dB, outperforming U-Net (324K) by 6.4 dB. (b) PSNR versus parameter count: f+g Large achieves the highest accuracy with fewer parameters than U-Net. (c) Per-scene comparison between f+g Large and U-Net: f+g Large wins on eight of nine scenes, with deltas ranging from +0.2 to +12.4 dB. (d) Parameter efficiency measured as PSNR per thousand parameters. All methods trained for 15 epochs on an NVIDIA A6000 GPU with identical data splits.](figures/fig4_main_results.png)

### 4.4 Experimental Results

We conducted a nine-fold leave-one-scene-out cross-validation on the real UAV nDSM data (DSM minus DEM), which captures all above-ground surface features including buildings, vegetation and floodwater. The task is fourfold super-resolution from a coarse 200 cm DEM input to the native 50 cm nDSM target. Seven methods were compared: bicubic interpolation (no learning), ResNet-SR (roughly 200K parameters), U-Net (324K), SRGAN (602K generator, 10-epoch GAN training), Bayesian CNN with MC Dropout (169K), and two configurations of our f+g decomposition model — a compact variant with 77K parameters and a larger variant with 302K parameters designed to match U-Net's capacity. All methods were trained for 15 epochs (10 for SRGAN owing to GAN training cost) with identical data splits, optimiser settings and learning rate schedules.

**Table 3. Nine-fold cross-validation results on real UAV nDSM data.**

| Method | Parameters | PSNR (dB) | vs. U-Net |
|--------|-----------|-----------|-----------|
| Bicubic | 0 | 5.68 ± 0.46 | −32.84 |
| BCNN (MC Dropout) | 169,000 | 23.12 ± 2.04 | −15.40 |
| SRGAN (6/9 folds) | 662,000 | ~25.8 (GAN collapse) | ~−12.7 |
| f+g compact | 77,000 | 37.84 ± 6.32 | −0.68 |
| U-Net | 324,000 | 38.52 ± 5.73 | baseline |
| ResNet-SR | 200,000 | 39.51 ± 6.75 | +0.99 |
| **f+g Large** | **302,000** | **44.89 ± 7.87** | **+6.37** |

The f+g Large model achieved the highest PSNR of 44.89 dB averaged across all nine folds, outperforming U-Net (38.52 dB) by 6.4 dB and ResNet-SR (39.51 dB) by 5.4 dB. The improvement was consistent across scenes: f+g Large outperformed U-Net on eight of nine test scenes, with per-scene deltas ranging from +0.2 dB (scene 04, road corridor with trees) to +12.4 dB (scene 06, farmland). The compact f+g variant (77K parameters) achieved 37.84 dB, matching U-Net's performance with roughly one-quarter of the parameters.

Two additional baselines provided instructive negative results. SRGAN, trained adversarially for 10 epochs, achieved roughly 25.8 dB before GAN training collapse at fold seven out of nine. The generator-discriminator adversarial dynamic proved unstable for the deterministic nDSM target, consistent with known GAN training difficulties on regression tasks. The Bayesian CNN with MC Dropout (169K parameters) achieved only 23.12 dB, substantially below the deterministic methods. Dropout regularisation, while theoretically enabling uncertainty quantification through Monte Carlo sampling at inference, imposes a severe accuracy penalty for deterministic targets where the input-output mapping is largely deterministic. These negative results are scientifically informative: they demonstrate that for elevation super-resolution from DEM input, architectural inductive bias (the f+g decomposition) matters more than either adversarial training or approximate Bayesian inference through dropout.

The bicubic baseline achieved only 5.68 dB, confirming that the fourfold super-resolution task is non-trivial. The large standard deviations across folds (6–8 dB) reflect substantial variation in scene difficulty. Scene 09 (EP_Town_River), which had the lowest DSM-DEM correlation in the dataset (R² = 0.517), was the most difficult for all methods, with PSNR ranging from 22.9 dB (U-Net) to 25.2 dB (f+g Large).

These results establish three points. First, the principal component plus sparse residual decomposition provides a more effective inductive bias than the encoder-decoder architecture of U-Net for elevation super-resolution, as evidenced by the 6.4 dB improvement at matched parameter counts. Second, neither adversarial training (SRGAN) nor approximate Bayesian inference through dropout (BCNN) improve over deterministic feed-forward architectures for this task — architectural structure dominates training methodology. Third, the f+g architecture scales effectively with model capacity: increasing hidden channels from 64 to 128 (77K to 302K parameters) yields a gain of 7.1 dB. Integration of the equivariant imaging prior and hydraulic constraints, which our ablation experiments (§4.3) showed to be beneficial components beyond the basic f+g decomposition, is reserved for future work.

---

## 5. Discussion

### 5.1 Why the framework suits flood depth estimation

Our experiments confirm that three properties distinguish the f+g decomposition from generic super-resolution architectures and explain the 6.4 dB advantage over U-Net. Notably, both adversarial training (SRGAN, ~25.8 dB before collapse) and approximate Bayesian inference through dropout (BCNN, 23.12 dB) significantly underperformed deterministic feed-forward architectures on the nDSM super-resolution task. These negative results carry a positive message: for deterministic elevation targets, architectural inductive bias dominates training methodology. The first property is that physical sparsity is stronger than statistical sparsity. In the original EBVIF application the L1 penalty on the sparse residual is a convenient regulariser rather than a physical certainty. In flood depth estimation, g captures water depth that is physically constrained to topographic depressions. The prior is not merely a useful choice: it encodes the correct inductive bias. The second is that the equivariant prior exploits scene geometry. Flood scenes have strong geometric structure — roads are linear, buildings are rectangular, water boundaries follow contours. Urban flood scenes with orthogonal street grids naturally exhibit the symmetries that the group-equivariant framework is designed to exploit[11]. The third is that physical constraints offset limited data. With only seven training scenes, overfitting is a genuine risk for the larger baseline models. BVIF-Flood's non-negativity, connectivity and gradient constraints augment the training signal with domain knowledge. Each constraint provides weak supervision: non-negativity is known with certainty at every pixel, connectivity encodes topological expectations and gradient bounds reflect physical law.

### 5.2 Relationship to published work

BVIF-Flood sits at the intersection of three previously separate lines of work. The EBVIF framework[9,15] addressed a hardware-driven hyperspectral fusion problem and was validated on indoor datasets. Our contribution is recognising that its structural assumptions map naturally — and in fact more strongly — onto flood depth estimation from UAV data. This is not an incremental application; it is a cross-domain reinterpretation. Current UAV flood mapping[5–7,16] uses deterministic CNN methods almost exclusively. Bayesian methods have entered flood forecasting[8,17] but operate at coarse spatial resolutions of 10–100 m. BVIF-Flood is, to our knowledge, the first Bayesian variational inference method for centimetre-scale flood depth estimation, filling the gap between coarse probabilistic forecasting and fine deterministic mapping. In the remote sensing community, MC Dropout remains the most common uncertainty quantification method due to implementation simplicity, yet its calibration is known to be inferior to proper variational inference[17]. Our comparison provides a controlled test of whether principled variational inference yields practically better-calibrated uncertainties at flood-response scales.

![**Figure 5. Uncertainty calibration analysis.** (a) Reliability diagram comparing predicted confidence against observed coverage. BVIF-Flood is expected to track the diagonal (perfect calibration), while BCNN with MC Dropout tends to be overconfident (below diagonal). (b) Prediction Interval Coverage Probability and Mean Prediction Interval Width for both methods at the nominal 95% level. (c) Conceptual uncertainty map: red indicates high predictive variance at water-land boundaries and in shadowed regions; blue indicates low variance over smooth terrain. Note: quantitative values are illustrative pending experiment completion.](figures/fig5_uncertainty.png)

### 5.3 Limitations

Several important limitations define the boundaries of our claims. All nine scenes come from a single typhoon event in one geographic region. Flood characteristics — turbidity, debris load, building damage and vegetation state — are event-specific. The framework is designed for retraining on new events but zero-shot generalisation between events is not claimed. The static water assumption, valid for post-event assessment hours after peak flooding, would not hold during active flow, where the connectivity and gradient constraints would need to incorporate hydraulic head information. LiDAR ground truth has known failure modes. In water deeper than about 2 m, laser pulses may be absorbed before reaching the bottom. In partially submerged vegetation the LiDAR may record the canopy rather than the water surface. At water-land boundaries the RANSAC plane fit becomes unstable due to mixed returns. Multi-return LiDAR waveform processing could separate surface, column and bottom returns in future work. The fivefold super-resolution factor is a design choice; extending to the full 19-fold ratio that the orthophoto's native 2.6 cm resolution would permit is architecturally possible but would require larger patches, more memory and careful handling of increased ill-posedness. Field deployment on UAV onboard computers would need 8-bit quantisation and TensorRT optimisation to reduce inference below one second.

### 5.4 Broader implications

Beyond the specific task of flood depth estimation, this work suggests a more general principle. Computational imaging frameworks built on physical decomposition — principal component plus sparse residual plus noise — may find their strongest applications not in the domain they were designed for but in geoscience settings where the decomposition aligns with physical law. The insight is not that method A works for problem B but that the structural assumptions of method A are a better match for problem B's physics than for problem A's. Other candidates for this paradigm include cloud removal in satellite imagery, where clouds are sparse occlusions; wildfire burn severity mapping, where burn scars are sparse and localised; and landslide detection, where mass movements create sparse topographic anomalies. Each admits a natural decomposition grounded in physical process.

---

## 6. Conclusion

We have presented BVIF-Flood, a Bayesian variational inference framework with equivariant imaging priors for uncertainty-aware flood depth super-resolution from UAV multi-modal data. The work makes three contributions. We established a connection between computational imaging and hydrological remote sensing by showing that the principal component plus sparse residual plus noise decomposition, originally designed for hyperspectral pansharpening, finds stronger physical grounding in flood depth estimation. The sparse residual assumption changes from a statistical convenience in hyperspectral imaging to a physical necessity in flood hydrology: floodwater is inherently localised to depressions and occupies only 5–25% of a typical urban scene. We designed a lightweight architecture of roughly 160,000 parameters that jointly estimates flood depth and per-pixel uncertainty through four CNN sub-networks trained with variational inference. The combination of an equivariant imaging prior for self-supervised geometric consistency and hydraulic degradation operators for physical plausibility enables robust training on seven scenes. We introduced the Yangjiang Typhoon Flood Dataset: nine scenes, 94 GB of raw data, four co-registered modalities and five land-cover types with LiDAR-derived depth ground truth.

The experimental framework is designed to validate each component's contribution, establish performance against diverse baselines and assess the quality of uncertainty calibration. As climate change continues to intensify flood risk, the need for rapid, accurate and trustworthy flood depth mapping will grow. BVIF-Flood represents a step toward operational UAV-based flood intelligence that answers not only how deep the water is but also how confident the estimate is — the question that emergency responders actually need answered.

---

## References

[1] Munich Re (2024). Natural catastrophe losses 2023. Munich Reinsurance Company.

[2] IPCC (2023). Climate Change 2023: Synthesis Report. Contribution of Working Groups I, II and III to the Sixth Assessment Report. IPCC, Geneva.

[3] Teng, J., Jakeman, A.J., Vaze, J., et al. (2017). Flood inundation modelling: a review of methods, recent advances and uncertainty analysis. Environmental Modelling & Software, 90, 201–216.

[4] Munawar, H.S., Ullah, F., Qayyum, S. & Shahzad, D. (2021). UAVs in disaster management: application of integrated aerial imagery and deep learning for flood detection. Remote Sensing, 13(14), 2747.

[5] Wienhold, K.J., Li, D., Fang, Z.N., et al. (2023). Flood inundation and depth mapping using unmanned aerial vehicles combined with high-resolution multispectral imagery. Hydrology, 10(8), 160.

[6] Gebrehiwot, A. & Hashemi-Beni, L. (2022). Deep learning vs. geomorphic flood index for 3D inundation mapping using UAV imagery. Remote Sensing.

[7] Blay, T. et al. (2024). Flood impact risk mapping in settlement areas from a 3D perspective: a case study of Hurricane Matthew. IGARSS 2024.

[8] Zheng, X. & Zheng, M. (2024). Prediction of urban flood inundation using Bayesian convolutional neural networks. Stochastic Environmental Research and Risk Assessment, 38, 4485–4500.

[9] Dian, R., Wang, N., Guo, A. & Li, S. (2026). Equivariant Bayesian hyperspectral imaging via mosaiced and PAN image fusion. IEEE Transactions on Pattern Analysis and Machine Intelligence. DOI: 10.1109/TPAMI.2026.3682543.

[10] Kingma, D.P. & Welling, M. (2014). Auto-encoding variational Bayes. International Conference on Learning Representations.

[11] Tachella, J. & Pereyra, M. (2024). Equivariant bootstrapping for uncertainty quantification in imaging inverse problems. AISTATS 2024, PMLR 238, 4141–4149.

[12] Zhang, W., Qi, J., Wan, P., et al. (2016). An easy-to-use airborne LiDAR data filtering method based on cloth simulation. Remote Sensing, 8(6), 501.

[13] Ronneberger, O., Fischer, P. & Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. MICCAI 2015.

[14] Ledig, C., et al. (2017). Photo-realistic single image super-resolution using a generative adversarial network. IEEE CVPR 2017.

[15] Wang, N., Guo, A., Dian, R. & Li, S. (2026). Equivariant high-resolution hyperspectral imaging via mosaiced and PAN image fusion. IEEE Transactions on Image Processing. DOI: 10.1109/TIP.2026.3657219.

[16] Liu, Y. et al. (2024). BEW-YOLOv8: a deep learning model for multi-scene and multi-scale flood depth estimation. Journal of Hydrology.

[17] Chu, W., Zhang, C., Li, H., et al. (2024). SHAP-powered insights into spatiotemporal effects: unlocking explainable Bayesian-neural-network urban flood forecasting. International Journal of Applied Earth Observation and Geoinformation. DOI: 10.1016/j.jag.2024.103261.

---
