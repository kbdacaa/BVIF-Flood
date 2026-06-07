# Environment Specification — BVIF-Flood

## Software

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.10.13 | conda environment |
| PyTorch | 2.10.0+cu126 | CUDA 12.6 |
| torchvision | 0.25.0+cu126 | For data transforms |
| numpy | 1.26.4 | Array operations |
| scipy | 1.14.0 | `.mat` file I/O, signal processing |
| opencv-python | 4.10.0 | Image I/O, resampling |
| matplotlib | 3.9.0 | Visualization |
| h5py | 3.12.0 | HDF5 file I/O (dataset format) |
| tqdm | 4.67.0 | Progress bars |
| laspy | 2.5.0 | LiDAR `.las` point cloud I/O |
| gdal | 3.8.0 | GeoTIFF I/O (DEM, DSM, DOM) |
| pickle | stdlib | Dataset caching |

## Hardware

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA A6000 (48 GB VRAM, Ampere) |
| VRAM used (training) | ~12 GB (batch_size=16, patch=128×128) |
| VRAM used (inference) | ~8 GB (4096×4096 px single scene) |
| CPU | Intel Xeon W-2255 (3.7 GHz, 10 cores) |
| RAM | 64 GB DDR4 |
| Storage | 2 TB NVMe SSD (dataset: ~200 GB, model: ~1 MB) |

## Random Seeds

| Seed | Purpose | Value |
|------|---------|-------|
| `train_seed` | Training data shuffle, patch sampling | 42 |
| `test_seed` | Test data split, noise generation | 22 |
| `torch_seed` | PyTorch RNG | 42 |
| `numpy_seed` | NumPy RNG | 42 |
| `cuda_seed` | CUDA deterministic ops | `torch.backends.cudnn.deterministic=True` |

## Dataset Paths

| Variable | Path |
|----------|------|
| `DATA_ROOT` | `D:/project/LarNO/Larno-Unzip/2025年台风"桦加沙"广东沿海风毁与内涝灾害无人机多模态遥感_V1/数据/` |
| `SCENE_DIRS` | `01_YJ_Highrise_WaterA` through `09_EP_Town_River` |
| `DOM_FILE` | `{scene}/dom.tif` |
| `DSM_FILE` | `{scene}/dsm.tif` |
| `DEM_FILE` | `{scene}/dem.tif` |
| `LAS_FILE` | `{scene}/pc.las` |

## Output Paths

| Variable | Path |
|----------|------|
| `OUTPUT_ROOT` | `D:/project/LarNO/Larno-Unzip/台风UAV洪水深度超分论文/exp/` |
| `CHECKPOINT_DIR` | `{OUTPUT_ROOT}/checkpoints/` |
| `RESULT_DIR` | `{OUTPUT_ROOT}/results/` |
| `LOG_DIR` | `{OUTPUT_ROOT}/logs/` |
