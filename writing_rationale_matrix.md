# Writing Rationale Matrix — UAV多模态贝叶斯融合洪水深度超分辨率

## 整体工作框架论证

**论文类型**: 方法论文（Methodological + Application），IMRaD 结构
**目标期刊**: RSE (Remote Sensing of Environment, IF=13.5) 第一志愿；WRR (Water Resources Research, IF=6.5) 备选
**核心叙事**: 贝叶斯变分推断 + 等变先验（来自高光谱计算成像）→ 首次迁移到洪水遥感 → 天然物理契合（洪水稀疏性）+ 逐像素不确定性量化 → 应急决策可解释性

### 为什么这个框架

传统洪水深度估计方法有两类：(1) 物理模型（MIKE+/HEC-RAS）精度高但计算慢，无法实时；(2) 数据驱动方法（CNN/U-Net）速度快但是点估计，缺乏置信度。UAV 多模态数据（DOM+DSM+DEM+LiDAR）丰富但未被充分联合利用——现有方法要么只用 RGB 做语义分割，要么只用 DEM 做差值，没有联合纹理+结构+几何三模态的统一框架。

EBVIF（Dian et al., 2026, TPAMI）的贝叶斯变分推断框架解决的是完全不同的问题（高光谱 Mosaic/PAN 融合），但其核心洞察——将目标分解为"主成分 f + 稀疏残差 g + 噪声 n"——**在洪水深度估计中比原论文更自然**：
- f = 地形趋势面（基于粗 DEM 的低频高程场）
- g = 洪水淹没深度（天然稀疏、局部突变、有界正值）
- n = 观测噪声（DOM 阴影、镜面反射导致的异方差噪声）

这个"巧合"是本文的核心方法论卖点。

---
## 写作单元矩阵

| # | 单元类型 | 主题 | 动机（Why this unit） | 参考文献/SOTA | 目标场景 | 证据（来自数据/实验） | 文本衔接锚点 |
|---|---------|------|---------------------|--------------|---------|-------------------|------------|
| U1 | Claim | 洪水深度具有天然稀疏性——淹没区占场景比例通常 < 20% | 建立"稀疏残差"假设的物理基础，区别于 EBVIF 原论文纯粹的数据驱动稀疏性 | Gebrehiwot & Hashemi-Beni (2022): 洪水边界 ~98% 精度但深度仍需 DEM 减法 | 9 台风 UAV 场景的统计分布 | 统计 9 场景中水淹面积占比：06_Farmland 水淹比 < 15% | → U2 (从稀疏性引出分解框架) |
| U2 | Evidence→Model | 提出 f+g+n 分解框架：主成分 f = 地形趋势（平滑 DEM），稀疏残差 g = 水深度（正值稀疏），噪声 n = 异方差观测噪声 | 将 EBVIF 的框架重新赋予物理意义，建立问题的数学表述 | Dian et al. (2026, TPAMI): HR-HSI = f + g + n; Zheng & Zheng (2024): BCNN flood inundation with predictive variance | 将问题定义为从 (DOM, 粗DEM, 细DSM) → 细水深度图 + 逐像素方差的完整概率图模型 | 推导似然函数 p(y,z|f,g) = N(y; SRF(f+g)+ny, σy²) · N(z; BDM(f+g)+nz, σz²) | → U3 (从分解到贝叶斯VI) |
| U3 | Model | 贝叶斯变分推断网络架构：4 个子网络 (μσ_ny, μσ_nz, μσ_f, μσ_g)，共享编码器 | 展示从物理模型到神经网络的具体映射，核心架构设计 | Dian et al. (2026): CNNs_v1/v2 双分支; Chu et al. (2024): VI-BNN for flood forecasting | 定义每个子网络的输入输出关系 | 架构图 + 前向传播伪代码 | → U4 (从网络到等变先验) |
| U4 | Model | 等变成像先验（EI Prior）的自监督约束：双前向传播 + 几何变换一致性 | 这是本文最关键的方法创新——将原 EBVIF 的旋转/翻转/平移不变性适配到洪水场景 | Tachella & Pereyra (2024, AISTATS): equivariant bootstrapping for UQ; Dian et al. (2026): EI prior in Bayesian framework | 洪水水面边界不应随无人机拍摄角度（旋转、翻转）而改变 | 消融实验：w/ vs w/o EI prior → PSNR 和校准曲线对比 | → U5 (从先验到物理退化模型) |
| U5 | Model | 物理约束退化模型：水力约束替代 PSF/SRF——水往低处流、连通性约束 | 将原 EBVF 的可学习 PSF/SRF 退化模型替换为符合洪水物理的退化算子 | Wienhold et al. (2023): UAV-FIDM with DEM integration; Zhang et al. (2016): CSF ground filtering | 定义水力退化算子 H(f+g; DEM)：水深度 = max(0, 水面高程 - DEM) | 对比实验：纯数据驱动退化 vs 物理约束退化 → 物理一致性评分 | → U6 (从模型到损失函数) |
| U6 | Model | 全损失函数：重建损失 + KL 正则化（μ→0, σ→σ₀）+ EI 一致性损失 + 物理约束惩罚 | 确保训练的稳定性和输出的物理合理性 | Kingma & Welling (2014, ICLR): VAE reparameterization; Dian et al. (2026): EI consistency loss | 损失函数各分量的权重分析 | Loss curve + 各分量贡献的饼图 | → U7 (从损失到数据集) |
| U7 | Data | 台风 UAV 多模态数据集：9 场景 × 4 模态（DOM/DSM/DEM/LiDAR） | 数据集本身是贡献之一——目前公开的台风 UAV 多模态洪水数据集极少 | Wienhold et al. (2023): Hurricane Zeta UAV; Blay et al. (2024): Hurricane Matthew UAV | 数据统计表格 + 样例可视化 | 表格：9 场景的空间范围、分辨率、模态完整性 | → U8 (从数据到实验设置) |
| U8 | Experiment | 主实验：与 5 类 baseline 对比（Bicubic+DEM-diff, U-Net, ResNet-SR, SRGAN, BCNN） | 证明方法的优越性，覆盖经典、深度、贝叶斯三类基线 | Liu et al. (2024): BEW-YOLOv8; Zeng et al. (2024): SRGAN flood recognition; Zheng & Zheng (2024): BCNN | 定量指标 + 定性可视化 | PSNR/SSIM/RMSE 表格 + 深度图对比 + 残差图 | → U9 (从主实验到不确定性分析) |
| U9 | Experiment | 不确定性校准分析：校准曲线、置信区间覆盖率、尖锐度 | 证明贝叶斯框架输出的不确定性是有意义的、可信的 | Chu et al. (2024): CRPS/PICP/MPIW metrics; Tachella & Pereyra (2024): UQ calibration | 校准曲线 + 可靠性图 | 不确定性图可视化（蓝色=确定，红色=不确定）+ 置信区间 vs 实际误差散点图 | → U10 (从UQ到消融) |
| U10 | Experiment | 消融实验：f-only, f+g, f+g+n, f+g+n+EI, 完整模型 | 证明每个组件的贡献 | Dian et al. (2026): 类似消融结构 | 表格：各消融配置的性能退化 | 条形图：各组件对 PSNR/SSIM 的增量贡献 | → U11 |
| U11 | Claim→Conclusion | 本研究的方法论贡献 + 对洪水应急响应的实际意义 | 升华论文价值：不仅是方法迁移，还揭示了洪水遥感与计算成像之间的深层数学联系 | 所有引用综合 | 结论段 | 未来展望：扩展到卫星数据（Sentinel-2/SAR）、多台风事件验证 |

---
## 参考文献清单（已验证真实存在）

### 核心方法基础
1. **Dian, R., Wang, N., Guo, A., & Li, S. (2026).** Equivariant Bayesian Hyperspectral Imaging via Mosaiced and PAN Image Fusion. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*. DOI: 10.1109/TPAMI.2026.3682543
2. **Wang, N., Guo, A., Dian, R., & Li, S. (2026).** Equivariant High-Resolution Hyperspectral Imaging via Mosaiced and PAN Image Fusion. *IEEE Transactions on Image Processing (TIP)*. DOI: 10.1109/TIP.2026.3657219
3. **Tachella, J. & Pereyra, M. (2024).** Equivariant Bootstrapping for Uncertainty Quantification in Imaging Inverse Problems. *AISTATS 2024*, PMLR 238:4141-4149. arXiv: 2310.11838

### 贝叶斯深度学习 + 洪水
4. **Zheng, X. & Zheng, M. (2024).** Prediction of urban flood inundation using Bayesian convolutional neural networks. *Stochastic Environmental Research and Risk Assessment*, 38, 4485–4500. DOI: 10.1007/s00477-024-02814-z
5. **Chu, W., Zhang, C., Li, H., et al. (2024).** SHAP-powered insights into spatiotemporal effects: Unlocking explainable Bayesian-neural-network urban flood forecasting. *International Journal of Applied Earth Observation and Geoinformation*. DOI: 10.1016/j.jag.2024.103261

### UAV 洪水遥感
6. **Wienhold, K.J., Li, D., Fang, Z.N., et al. (2023).** Flood Inundation and Depth Mapping Using Unmanned Aerial Vehicles Combined with High-Resolution Multispectral Imagery. *Hydrology*, 10(8), 160. DOI: 10.3390/hydrology10080160
7. **Gebrehiwot, A. & Hashemi-Beni, L. (2022).** Deep Learning vs. Geomorphic Flood Index for 3D Inundation Mapping Using UAV Imagery. *Remote Sensing*.
8. **Blay, T. et al. (2024).** Flood Impact Risk Mapping in Settlement Areas from a 3D Perspective: A Case Study of Hurricane Matthew. *IGARSS 2024*.

### 超分辨率 + 遥感
9. **Zeng et al. (2024).** A novel AI-based model for real-time flooding image recognition using super-resolution generative adversarial network. *Journal of Hydrology*.
10. **Barman, Deka, et al. (2023).** GCRDN: Global Context-Driven Residual Dense Network for Remote Sensing Image Super-Resolution. *IEEE JSTARS*. DOI: 10.1109/JSTARS.2023.3273081
11. **Liu et al. (2024).** BEW-YOLOv8: A deep learning model for multi-scene and multi-scale flood depth estimation. *Journal of Hydrology*.

### LiDAR 处理
12. **Zhang, W., Qi, J., Wan, P., et al. (2016).** An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation. *Remote Sensing*, 8(6), 501. DOI: 10.3390/rs8060501

### 基础方法
13. **Kingma, D.P. & Welling, M. (2014).** Auto-Encoding Variational Bayes. *ICLR 2014*. arXiv: 1312.6114

### 水文背景
14. **Teng, J., Jakeman, A.J., Vaze, J., et al. (2017).** Flood inundation modelling: A review of methods, recent advances and uncertainty analysis. *Environmental Modelling & Software*, 90, 201-216.
15. **Munawar, H.S., Ullah, F., Qayyum, S., & Shahzad, D. (2021).** UAVs in Disaster Management: Application of Integrated Aerial Imagery and Deep Learning for Flood Detection. *Remote Sensing*, 13(14), 2747.
