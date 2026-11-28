#!/usr/bin/env bash
# 30 分钟快验：冻结 SSL 探针（零泄漏 IMS+FEMTO 预训练 → XJTU LOBO）
# 用途：验证代码链路通、感受数据流；不产生可发布结论
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-../data}

$PY src/pipeline/build_raw_cache.py "$DATA_ROOT/XJTU-SY_Bearing_Datasets"
$PY src/pipeline/build_raw_cache_x.py            # 需 IMS/FEMTO 原始数据（可选，见 DATASETS.md）
$PY src/pipeline/simclr_pretrain.py               # ~6 分钟
$PY src/pipeline/train_cnn_lobo.py --models fusion --window 20 --batch 64 --norm snapshot \
    --frozen-encoder src/pipeline/deploy_ssl/encoder_ssl.npz --seed 42   # ~3 分钟
echo "快验完成。参考档案：results/ledger/（冻结探针 avg≈38.1 vs hand 40.3）。"
