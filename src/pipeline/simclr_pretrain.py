#!/usr/bin/env python3
"""P2-1 SimCLR 对比学习预训练（振动快照 → 32 维嵌入编码器）。

- 数据：raw_cache_x（IMS+FEMTO，零 XJTU 泄漏探信号）或加 --xjtu 全池
- 增广：高斯噪声 / 幅值缩放 / 时移 / FFT 频带抑制 / 通道交换（每视图随机取 2 种）
- 损失：NT-Xent（温度 0.2）；投射头（32→128→32）仅预训练用，下游丢弃
- 输入归一：每快照逐通道 z-score（与 v1 全局归一不同，冻结评估须同口径）
- 产出：deploy_ssl/encoder_ssl.npz（主干权重）+ 预训练元信息与损失曲线
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEPLOY = Path(__file__).resolve().parent / "deploy_ssl"
RAW_X = Path(__file__).resolve().parent / "data" / "raw_cache_x"
RAW = Path(__file__).resolve().parent / "data" / "raw_cache"
BATCH = 64
EPOCHS = 100
LR = 1e-3
TEMP = 0.2
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvEncoder(nn.Module):
    """与 train_cnn_features.ConvEncoder 主干同构（GAP 任意长度）。"""

    def __init__(self, emb_dim: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 128, stride=8), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 64, stride=4), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 96, 32, stride=4), nn.BatchNorm1d(96), nn.ReLU(inplace=True),
            nn.Conv1d(96, 128, 16, stride=4), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(128, emb_dim)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x).squeeze(-1))


class Projector(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(inplace=True), nn.Linear(128, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def load_pool(with_xjtu: bool) -> list[tuple[str, np.ndarray, float]]:
    pool: list[tuple[str, np.ndarray, float]] = []
    idx = json.load((RAW_X / "index.json").open(encoding="utf-8"))
    for m in idx["datasets"]:
        pool.append((m["name"], np.load(RAW_X / f"{m['name']}.npy"), float(m["fs_hz"])))
    if with_xjtu:
        for f in sorted(RAW.glob("*.npy")):
            pool.append((f.stem, np.load(f), 25600.0))
    return pool


def augment(view: torch.Tensor, fs: float, gen: torch.Generator) -> torch.Tensor:
    """view: (B, L, 2)；随机叠加 2 种增广。"""
    x = view
    ops = ["noise", "scale", "roll", "bandstop", "swap"]
    for _ in range(2):
        op = ops[int(torch.randint(0, len(ops), (1,), generator=gen))]
        if op == "noise":
            sigma = x.std(dim=1, keepdim=True) * float(torch.empty(1).uniform_(0.02, 0.12, generator=gen))
            x = x + torch.randn(x.shape, generator=gen).to(x.device) * sigma
        elif op == "scale":
            x = x * float(torch.empty(1).uniform_(0.8, 1.25, generator=gen))
        elif op == "roll":
            shift = int(float(torch.empty(1).uniform_(-0.05, 0.05, generator=gen)) * x.shape[1])
            x = torch.roll(x, shifts=shift, dims=1)
        elif op == "bandstop":
            spec = torch.fft.rfft(x, dim=1)
            freqs = torch.fft.rfftfreq(x.shape[1], d=1.0 / fs).to(x.device)
            f1 = float(torch.empty(1).uniform_(200, fs / 2 - 800, generator=gen))
            bw = float(torch.empty(1).uniform_(200, 1200, generator=gen))
            mask = ((freqs >= f1) & (freqs <= f1 + bw)).to(spec.dtype)
            spec = spec * (1.0 - mask[None, :, None])
            x = torch.fft.irfft(spec, n=x.shape[1], dim=1)
        else:
            if float(torch.empty(1).uniform_(0, 1, generator=gen)) < 0.5:
                x = torch.flip(x, dims=[2])
    return x


MIN_LEN = 3600  # 第4层 conv(k=16) 对输入长度的下限（FEMTO 2560 需填充）


def pad_min(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] >= MIN_LEN:
        return x
    return F.pad(x, (0, 0, 0, MIN_LEN - x.shape[1]), mode="reflect")


def nt_xent(z: torch.Tensor, temp: float = TEMP) -> torch.Tensor:
    """z: (2B, D) 已 L2 归一；正对 = (i, i+B)。"""
    n = z.shape[0] // 2
    sim = z @ z.t() / temp
    sim.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def main() -> int:
    set_all = [torch.manual_seed(SEED), np.random.seed(SEED)]
    del set_all
    gen = torch.Generator().manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    DEPLOY.mkdir(parents=True, exist_ok=True)

    pool = load_pool(with_xjtu=False)
    total = sum(a.shape[0] for _, a, _ in pool)
    print(f"pool: {[(n, a.shape[0]) for n, a, _ in pool]} total={total} device={DEVICE}")

    enc = ConvEncoder().to(DEVICE)
    proj = Projector().to(DEVICE)
    opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=LR)
    t0 = time.time()
    losses = []
    enc.train()
    for ep in range(EPOCHS):
        ep_loss, steps = 0.0, 0
        order = np.random.permutation(len(pool))
        for si in order:
            name, arr, fs = pool[si]
            n = arr.shape[0]
            perm = np.random.permutation(n)
            for i in range(0, n - BATCH + 1, BATCH):
                idx = perm[i : i + BATCH]
                snap = torch.tensor(arr[idx], dtype=torch.float32, device=DEVICE)
                mean = snap.mean(dim=1, keepdim=True)
                std = snap.std(dim=1, keepdim=True) + 1e-6
                snap = (snap - mean) / std  # 每快照逐通道 z-score
                v1 = pad_min(augment(snap, fs, gen))
                v2 = pad_min(augment(snap, fs, gen))
                z = proj(enc.embed(torch.cat([v1, v2]).transpose(1, 2)))
                loss = nt_xent(F.normalize(z, dim=1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.detach())
                steps += 1
        losses.append(ep_loss / max(steps, 1))
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep+1}/{EPOCHS} nt_xent={losses[-1]:.4f} ({time.time()-t0:.0f}s)")

    sd = enc.state_dict()
    np.savez_compressed(
        DEPLOY / "encoder_ssl.npz",
        conv1_w=sd["features.0.weight"].cpu().numpy(), conv1_b=sd["features.0.bias"].cpu().numpy(),
        bn1_w=sd["features.1.weight"].cpu().numpy(), bn1_b=sd["features.1.bias"].cpu().numpy(),
        bn1_mean=sd["features.1.running_mean"].cpu().numpy(), bn1_var=sd["features.1.running_var"].cpu().numpy(),
        conv2_w=sd["features.3.weight"].cpu().numpy(), conv2_b=sd["features.3.bias"].cpu().numpy(),
        bn2_w=sd["features.4.weight"].cpu().numpy(), bn2_b=sd["features.4.bias"].cpu().numpy(),
        bn2_mean=sd["features.4.running_mean"].cpu().numpy(), bn2_var=sd["features.4.running_var"].cpu().numpy(),
        conv3_w=sd["features.6.weight"].cpu().numpy(), conv3_b=sd["features.6.bias"].cpu().numpy(),
        bn3_w=sd["features.7.weight"].cpu().numpy(), bn3_b=sd["features.7.bias"].cpu().numpy(),
        bn3_mean=sd["features.7.running_mean"].cpu().numpy(), bn3_var=sd["features.7.running_var"].cpu().numpy(),
        conv4_w=sd["features.9.weight"].cpu().numpy(), conv4_b=sd["features.9.bias"].cpu().numpy(),
        bn4_w=sd["features.10.weight"].cpu().numpy(), bn4_b=sd["features.10.bias"].cpu().numpy(),
        bn4_mean=sd["features.10.running_mean"].cpu().numpy(), bn4_var=sd["features.10.running_var"].cpu().numpy(),
        proj_w=sd["proj.weight"].cpu().numpy(), proj_b=sd["proj.bias"].cpu().numpy(),
        bn_eps=np.float32(1e-5), norm=np.array("per_snapshot_zscore"),
    )
    with (DEPLOY / "pretrain_meta.json").open("w", encoding="utf-8") as fh:
        json.dump({
            "method": "SimCLR-NT-Xent", "temp": TEMP, "batch": BATCH, "epochs": EPOCHS,
            "pool": [(n, int(a.shape[0])) for n, a, _ in pool],
            "augmentations": ["noise", "scale", "roll", "bandstop", "swap"],
            "input_norm": "per_snapshot_per_channel_zscore",
            "final_loss": losses[-1], "loss_curve": losses,
        }, fh, ensure_ascii=False, indent=2)
    print(f"final nt_xent={losses[-1]:.4f} -> {DEPLOY / 'encoder_ssl.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
