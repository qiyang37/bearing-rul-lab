"""ConvEncoder：1D-CNN 振动编码器（torch 训练 + 纯 numpy 推理双实现）。

结构与 experiments/ 训练产物逐层对齐（对拍误差 < 5e-6）：
    Conv1d(2→32,k128,s8)→BN→ReLU → Conv1d(32→64,k64,s4)→BN→ReLU →
    Conv1d(64→96,k32,s4)→BN→ReLU → Conv1d(96→128,k16,s4)→BN→ReLU →
    GAP → Linear(128→32) = 嵌入
输入 (B, L, 2) 或 (L, 2)；L 任意（GAP 自适应），短于 3544 时建议 reflect 填充。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # 纯 numpy 部署环境
    HAS_TORCH = False

EMB_DIM = 32
MIN_LEN = 3600  # 第4层 conv(k=16) 对输入长度的下限
BN_EPS = 1e-5


if HAS_TORCH:

    class ConvEncoder(nn.Module):
        def __init__(self, emb_dim: int = EMB_DIM) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(2, 32, 128, stride=8), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
                nn.Conv1d(32, 64, 64, stride=4), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
                nn.Conv1d(64, 96, 32, stride=4), nn.BatchNorm1d(96), nn.ReLU(inplace=True),
                nn.Conv1d(96, 128, 16, stride=4), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
            )
            self.proj = nn.Linear(128, emb_dim)
            self.head = nn.Linear(emb_dim, 1)  # 预训练专用，推理不用

        def embed(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.features(x).squeeze(-1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.embed(x)).squeeze(-1)

    _NPZ_TO_STATE = {
        "conv1_w": "features.0.weight", "conv1_b": "features.0.bias",
        "bn1_w": "features.1.weight", "bn1_b": "features.1.bias",
        "bn1_mean": "features.1.running_mean", "bn1_var": "features.1.running_var",
        "conv2_w": "features.3.weight", "conv2_b": "features.3.bias",
        "bn2_w": "features.4.weight", "bn2_b": "features.4.bias",
        "bn2_mean": "features.4.running_mean", "bn2_var": "features.4.running_var",
        "conv3_w": "features.6.weight", "conv3_b": "features.6.bias",
        "bn3_w": "features.7.weight", "bn3_b": "features.7.bias",
        "bn3_mean": "features.7.running_mean", "bn3_var": "features.7.running_var",
        "conv4_w": "features.9.weight", "conv4_b": "features.9.bias",
        "bn4_w": "features.10.weight", "bn4_b": "features.10.bias",
        "bn4_mean": "features.10.running_mean", "bn4_var": "features.10.running_var",
        "proj_w": "proj.weight", "proj_b": "proj.bias",
    }

    def load_torch_encoder(npz_path: str | Path) -> ConvEncoder:
        """从 npz（见 encoder_state_npz 的键名约定）装载 torch 编码器。"""
        z = np.load(npz_path)
        sd = {state_key: torch.tensor(z[npz_key]) for npz_key, state_key in _NPZ_TO_STATE.items() if npz_key in z}
        model = ConvEncoder()
        model.load_state_dict(sd, strict=False)  # head 预训练专用
        model.eval()
        return model


def conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """numpy Conv1d：x(C,L) w(C_out,C_in,k) b(C_out,) → (C_out,L_out)，无 padding。"""
    c_in, length = x.shape
    c_out, _, k = w.shape
    l_out = (length - k) // stride + 1
    cols = np.stack([x[:, i : i + l_out * stride : stride] for i in range(k)], axis=0)
    cols = cols.transpose(1, 0, 2).reshape(c_in * k, l_out)
    return w.reshape(c_out, -1) @ cols + b[:, None]


def batchnorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = BN_EPS) -> np.ndarray:
    return (x - mean[:, None]) / np.sqrt(var[:, None] + eps) * w[:, None] + b[:, None]


class NumpyEncoder:
    """纯 numpy 前向——无需 torch 的部署推理。npz 键名见 module docstring/exports。"""

    def __init__(self, npz_path: str | Path) -> None:
        self.z = np.load(npz_path)

    def embed(self, x: np.ndarray) -> np.ndarray:
        """x: (N, L, 2) 或 (L, 2) 原始波形 → (N, 32) 或 (32,)。"""
        single = x.ndim == 2
        arr = x[None] if single else x
        out = np.empty((arr.shape[0], EMB_DIM), dtype=np.float32)
        for n in range(arr.shape[0]):
            out[n] = self._embed_one(arr[n])
        return out[0] if single else out

    def _embed_one(self, x: np.ndarray) -> np.ndarray:
        z = self.z
        m, s = z.get("in_mean"), z.get("in_std")
        h = ((x - m) / s if m is not None else x).T.astype(np.float32)  # (2, L)
        for ci in (1, 2, 3, 4):
            h = conv1d(h, z[f"conv{ci}_w"], z[f"conv{ci}_b"], 8 if ci == 1 else 4)
            h = batchnorm(h, z[f"bn{ci}_w"], z[f"bn{ci}_b"], z[f"bn{ci}_mean"], z[f"bn{ci}_var"])
            h = np.maximum(h, 0.0)
        h = h.mean(axis=1)
        return (z["proj_w"] @ h + z["proj_b"]).astype(np.float32)


def encoder_state_npz(model, in_mean=None, in_std=None) -> dict:
    """torch ConvEncoder → 可被 NumpyEncoder/load_torch_encoder 读取的 npz 键值字典。"""
    sd = model.state_dict()
    out = {}
    for npz_key, state_key in _NPZ_TO_STATE.items():
        out[npz_key] = sd[state_key].cpu().numpy()
    if in_mean is not None:
        out["in_mean"] = np.asarray(in_mean)
        out["in_std"] = np.asarray(in_std)
    out["bn_eps"] = np.float32(BN_EPS)
    return out
