#!/usr/bin/env bash
# 一键复现 v2 双窗集成预注册实验（3-seed LOBO，约 4h GPU / 12h CPU）
# 前置：数据就位（见 data/DATASETS.md）、torch + scikit-learn + numpy
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-../data}
RAW_CACHE=src/pipeline/data/raw_cache   # build_raw_cache 默认输出

echo "== 1/3 构建原始缓存（约 5 分钟） =="
$PY src/pipeline/build_raw_cache.py "$DATA_ROOT/XJTU-SY_Bearing_Datasets"

echo "== 2/3 提取手工特征（约 6 分钟） =="
$PY src/pipeline/features_extract.py "$DATA_ROOT/XJTU-SY_Bearing_Datasets/35Hz12kN"  --out src/pipeline/data/features
$PY src/pipeline/features_extract.py "$DATA_ROOT/XJTU-SY_Bearing_Datasets/37.5Hz11kN" --out src/pipeline/data/features
$PY src/pipeline/features_extract.py "$DATA_ROOT/XJTU-SY_Bearing_Datasets/40Hz10kN"   --out src/pipeline/data/features

echo "== 3/3 v2 双窗 3-seed LOBO（每 seed 约 80 分钟） =="
for SEED in 42 43 44; do
  $PY src/pipeline/train_cnn_lobo.py --models dual --window 10 --window2 20 --batch 64 --seed $SEED
done

echo "完成。结果应与 results/v2_dual_3seed/ 中的档案一致（GPU 随机性下 MAE 允许 ±2 漂移）。"
