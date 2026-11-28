# pipeline/ — as-run experiment scripts

本目录为实验**原样存档**（与 results/ 数字逐一对应），未做接口改造：
- train_cnn_lobo.py — LOBO 主管线（--models dual 即 v2）
- train_cnn_features.py — 编码器训练与嵌入提取
- train_lstm.py — 手工特征基线（LSTM/GBDT/分段指标）
- numpy_inference.py — 纯 numpy 推理（RulPredictor）
- simclr_pretrain.py — 跨装置 SSL（负结果归档）
- build_raw_cache.py / build_raw_cache_x.py — 原始 CSV → 二进制缓存
- features_extract.py — rms/kurt/env/D 特征（A 段口径）
- run_baselines.py — 三行基线

路径约定：默认相对脚本位置找 ../data/；--data-root 等参数见各文件 argparse。
