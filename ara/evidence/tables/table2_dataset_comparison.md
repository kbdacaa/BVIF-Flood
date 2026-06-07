# Table 2: Comparison of UAV Flood Datasets

**Source**: paper_draft.md Table 2 (§3.4)
**Status**: ✅ Populated
**Claims verified**: C07 (dataset contribution — establishes novelty vs. existing datasets)

| Dataset | Scenes | Modalities | Best GSD (cm) | Co-acquired LiDAR? | Flood Depth GT Method | Public Release | Limitations |
|---------|--------|-----------|---------------|---------------------|----------------------|----------------|-------------|
| Wienhold et al. (2023) — Hurricane Zeta | 1 (Mississippi, USA) | RGB, multispectral (OCN), external LiDAR DEM | 3.3 (RGB), 5.5 (MS) | No (external pre-flood LiDAR) | DEM subtraction within classified extent | Partial | Single scene; no co-acquired LiDAR; rule-based water classification |
| Blay et al. (2024) — Hurricane Matthew | 1 (North Carolina, USA) | RGB, external LiDAR DEM | ~5 | No (external USGS LiDAR) | DEM subtraction within DL-classified extent | No | Single scene; external LiDAR with unknown temporal offset |
| Gebrehiwot & Hashemi-Beni (2022) | 1 (Texas, USA) | RGB, SfM point cloud | ~5 | No (SfM only) | DEM subtraction within DL-classified extent | No | Single scene; no LiDAR; SfM point cloud artifacts in water areas |
| **Yangjiang (Ours)** | **9 (Guangdong, China)** | **DOM (2.6 cm RGB), DSM (50 cm), DEM (50 cm), LiDAR PC (>100 pts/m²)** | **2.6** | **Yes (Zenmuse L2, co-acquired same flight)** | **RANSAC plane-fit on LiDAR water returns** | **Yes (planned)** | Single typhoon event; static water assumption; LiDAR limited in deep/turbid water |
