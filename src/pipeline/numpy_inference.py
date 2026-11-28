#!/usr/bin/env python3
"""纯 numpy CNN 编码器 + GBDT 推理 — 不依赖 torch，demo venv（numpy+sklearn）可直接运行。

模型结构（与 train_cnn_features.ConvEncoder 逐层一致）：
  Conv1d(2→32,k128,s8)→BN→ReLU → Conv1d(32→64,k64,s4)→BN→ReLU →
  Conv1d(64→96,k32,s4)→BN→ReLU → Conv1d(96→128,k16,s4)→BN→ReLU →
  GAP → Linear(128→32) = 嵌入；Linear(32→1) 为预训练头（推理只用嵌入）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from joblib import load as joblib_load

DEPLOY_DIR = Path(__file__).resolve().parent / "deploy"


def conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """x:(C,L) w:(C_out,C_in,k) b:(C_out,) -> (C_out,L_out)，无 padding。"""
    c_in, length = x.shape
    c_out, c_w, k = w.shape
    assert c_in == c_w
    l_out = (length - k) // stride + 1
    cols = np.stack([x[:, i : i + l_out * stride : stride] for i in range(k)], axis=0)
    cols = cols.transpose(1, 0, 2).reshape(c_in * k, l_out)
    return w.reshape(c_out, -1) @ cols + b[:, None]


def batchnorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float) -> np.ndarray:
    return (x - mean[:, None]) / np.sqrt(var[:, None] + eps) * w[:, None] + b[:, None]


class NumpyEncoder:
    def __init__(self, deploy_dir: Path | str = DEPLOY_DIR) -> None:
        z = np.load(Path(deploy_dir) / "encoder_weights.npz")
        self.z = z
        self.in_mean = z["in_mean"]
        self.in_std = z["in_std"]
        self.eps = float(z["bn_eps"])

    def embed(self, x: np.ndarray) -> np.ndarray:
        """x:(N,32768,2) 或 (32768,2) 原始波形 -> (N,32) 或 (32,) 嵌入。"""
        single = x.ndim == 2
        arr = x[None] if single else x
        out = np.empty((arr.shape[0], 32), dtype=np.float32)
        for n in range(arr.shape[0]):
            out[n] = self._embed_one(arr[n])
        return out[0] if single else out

    def _embed_one(self, x: np.ndarray) -> np.ndarray:
        z = self.z
        h = ((x - self.in_mean) / self.in_std).T.astype(np.float32)  # (2, 32768)
        for ci in (1, 2, 3, 4):
            h = conv1d(h, z[f"conv{ci}_w"], z[f"conv{ci}_b"], 8 if ci == 1 else 4)
            h = batchnorm(h, z[f"bn{ci}_w"], z[f"bn{ci}_b"], z[f"bn{ci}_mean"], z[f"bn{ci}_var"], self.eps)
            h = np.maximum(h, 0.0)
        h = h.mean(axis=1)  # GAP -> (128,)
        return (z["proj_w"] @ h + z["proj_b"]).astype(np.float32)


class RulPredictor:
    """手工特征窗 + CNN 嵌入窗 → 双 GBDT + 平均融合。"""

    def __init__(self, deploy_dir: Path | str = DEPLOY_DIR) -> None:
        deploy_dir = Path(deploy_dir)
        self.encoder = NumpyEncoder(deploy_dir)
        self.gbdt_hand = joblib_load(deploy_dir / "gbdt_hand.joblib")
        self.gbdt_emb = joblib_load(deploy_dir / "gbdt_emb.joblib")
        with (deploy_dir / "meta.json").open(encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.window = int(self.meta["window"])
        self.cap = float(self.meta["rul_cap"])

    def predict_from_windows(self, hand_window: np.ndarray, emb_window: np.ndarray) -> dict[str, float]:
        """hand_window:(40,) 手工特征窗；emb_window:(320,) 嵌入窗。返回三路预测。"""
        p_hand = float(np.clip(self.gbdt_hand.predict(hand_window[None])[0], 0.0, self.cap))
        p_emb = float(np.clip(self.gbdt_emb.predict(emb_window[None])[0], 0.0, self.cap))
        return {"gbdt_hand": p_hand, "gbdt_emb": p_emb, "gbdt_avg": (p_hand + p_emb) / 2.0}

    def embed_snapshot(self, raw: np.ndarray) -> np.ndarray:
        """(32768,2) 单快照 -> (32,) 嵌入。"""
        return self.encoder.embed(raw)
