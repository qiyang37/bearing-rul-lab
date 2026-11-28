# 数据集说明（只发脚本，不发数据）

本仓库不含任何原始数据集。复现实验请按下列指引自行获取，并遵守各数据集的引用与使用条款。

## 1. XJTU-SY Bearing Datasets（主评估数据）

- **用途**：全部 RUL 评估（15 轴承 LOBO）；本仓库主结果表均基于此数据
- **规模**：3 工况 × 5 轴承 = 15 个全寿命（run-to-failure）轴承；每 10 秒一条快照，每条 32768 点 × 2 通道振动（25.6 kHz）
- **获取**：联系西安交通大学机械工程学院原作者（数据集主页/论文附带申请方式）
- **引用**：Wang B., Lei Y., Li N., Li N. (2020). *A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings.* IEEE Transactions on Reliability.
- **结构约定**（本仓库加载器按此读取）：

```
XJTU-SY_Bearing_Datasets/
├── 35Hz12kN/Bearing1_1..Bearing1_5/1.csv..N.csv
├── 37.5Hz11kN/Bearing2_1..Bearing2_5/...
└── 40Hz10kN/Bearing3_1..Bearing3_5/...
```

## 2. IMS（NASA 轴承数据集）（SSL 预训练）

- **用途**：SimCLR 跨装置预训练（`simclr_pretrain.py` 的可选数据池）
- **规模**：1st_test 2156 条 + 2nd_test 984 条快照，每条 20480 点 × 8 通道（20 kHz，每 10 分钟一条）
- **获取**：NASA Prognostics Data Repository（公共下载）
- **许可**：NASA 公共域数据集，使用时请注明出处（NASA Ames Prognostics Data Repository）
- **本仓库用法**：取前 2 通道，仅用于自监督预训练，不参与 RUL 监督评估

## 3. FEMTO / IEEE PHM 2012（SSL 预训练）

- **用途**：SimCLR 跨装置预训练
- **规模**：Learning_set 3 个全寿命轴承（Bearing1_1 / 2_1 / 3_1），每条 2560 点 × 2 通道（25.6 kHz，每 10 秒一条）
- **获取**：IEEE PHM 2012 Data Challenge 官方发布包
- **引用**：Nectoux P., et al. (2012). *PRONOSTIA: An experimental platform for bearings accelerated degradation tests.* IEEE International Conference on Prognostics and Health Management (PHM'12).
- **本仓库用法**：取横/纵振动两列，仅用于自监督预训练

## 4. CWRU（仅诊断线参考，本仓库不使用）

- 设备听诊诊断线曾使用（SVM 故障分类）；RUL 研究线不涉及，列出仅供完整溯源
- 获取：Case Western Reserve University Bearing Data Center

---

**合规提示**：转发本仓库时请保留本文件；如你在论文/报告中使用本仓库的数字，请同时引用上述对应数据集。
