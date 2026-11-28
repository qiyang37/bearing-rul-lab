#!/usr/bin/env python3
"""特征线 B：1D-CNN 从原始 32768×2 波形学表示，对比手工特征天花板。

协议（沿用 DSH 固定测试集）：
- 训练池 12 轴承 / 固定测试集 Bearing1_5, Bearing2_4, Bearing3_3
- 编码器：Conv1d(2→32→64→96→128) + GAP + Linear(128→32)，单快照→32维嵌入
- 预训练任务：单快照 RUL 回归（min(RUL,125)），编码器端到端训练
- 评估对比（同测试窗、同段指标）：
  1. GBDT(手工4维窗)   —— 参照基线
  2. GBDT(CNN嵌入窗)
  3. LSTM(CNN嵌入窗)
  4. Transformer(CNN嵌入窗)
主指标：退化段(y<125) MAE + PHM08。
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from train_lstm import (
    FEATS,
    FEATURES_DIR,
    OUT_DIR,
    RUL_CAP,
    WINDOW,
    load_bearings,
    make_windows,
    seg_metrics,
    set_seed,
)

RAW_CACHE = Path(__file__).resolve().parent / "data" / "raw_cache"
TEST_BEARINGS = ("Bearing1_5", "Bearing2_4", "Bearing3_3")
EMB_DIM = 32
BATCH = 32
LR = 1e-3
EPOCHS = 60
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvEncoder(nn.Module):
    """(B, 2, 32768) -> (B, EMB_DIM)"""

    def __init__(self, emb_dim: int = EMB_DIM) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=128, stride=8),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=64, stride=4),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 96, kernel_size=32, stride=4),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Conv1d(96, 128, kernel_size=16, stride=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(128, emb_dim)
        self.head = nn.Linear(emb_dim, 1)
        self.head_d = nn.Linear(emb_dim, 1)  # 多任务预训练用：退化指标 D 头

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).squeeze(-1)
        return self.proj(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x)).squeeze(-1)

    def forward_multi(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.embed(x)
        return self.head(z).squeeze(-1), self.head_d(z).squeeze(-1)


class EmbLSTM(nn.Module):
    def __init__(self, n_feats: int = EMB_DIM, hidden: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_feats, hidden, 1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class EmbTransformer(nn.Module):
    def __init__(self, n_feats: int = EMB_DIM, d_model: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(n_feats, d_model)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, d_model))
        layer = nn.TransformerEncoderLayer(d_model, 4, 64, 0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + self.pos
        h = self.encoder(h)
        return self.head(h[:, -1]).squeeze(-1)


_RAW_MEMO: dict[str, np.ndarray] = {}


def load_raw(name: str) -> np.ndarray:
    if name not in _RAW_MEMO:
        _RAW_MEMO[name] = np.load(RAW_CACHE / f"{name}.npy")  # (N, 32768, 2)
    return _RAW_MEMO[name]


def bearing_names() -> list[str]:
    with (RAW_CACHE / "index.json").open(encoding="utf-8") as fh:
        return sorted(json.load(fh).keys())


def snapshot_labels(n: int) -> np.ndarray:
    return np.array([min(float(n - 1 - t), RUL_CAP) for t in range(n)], dtype=np.float64)


def d_labels(name: str) -> np.ndarray:
    """features.csv 的 D 列（坏的程度），行序=快照序。"""
    with (FEATURES_DIR / name / "features.csv").open(encoding="utf-8") as fh:
        return np.array([float(r["D"]) for r in csv.DictReader(fh)], dtype=np.float64)


def baseline_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每轴承早期基线：前 max(3, N//10) 个快照的逐通道 mean/std（与 D 的基线规则同源）。"""
    k = max(3, x.shape[0] // 10)
    head = x[:k].reshape(-1, 2)
    return head.mean(axis=0), head.std(axis=0) + 1e-6


def normalize_snapshots(x: np.ndarray, norm: str, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> np.ndarray:
    if norm == "baseline":
        m, s = baseline_stats(x)
        return (x - m) / s
    if norm == "snapshot":
        m = x.mean(axis=1, keepdims=True)
        s = x.std(axis=1, keepdims=True) + 1e-6
        return (x - m) / s
    return (x - mean) / std


def load_torch_from_npz_path(path: Path | str) -> ConvEncoder:
    z = np.load(path)
    model = ConvEncoder()
    sd = {}
    mapping = {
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
    for k, t in mapping.items():
        sd[t] = torch.tensor(z[k])
    model.load_state_dict(sd, strict=False)  # head 为预训练专用，推理不用
    model.eval()
    return model


def train_encoder(train_names: list[str], pretext: str = "rul", norm: str = "global", seed: int | None = None, init_state: dict | None = None) -> tuple[ConvEncoder, np.ndarray | None, np.ndarray | None]:
    use_seed = SEED if seed is None else seed
    set_seed(use_seed)
    torch.cuda.manual_seed_all(use_seed)
    torch.backends.cudnn.benchmark = True  # 固定输入形状，自动选最快卷积算法
    xs, ys, ys_d = [], [], []
    for name in train_names:
        x = load_raw(name)
        if norm == "baseline":
            x = normalize_snapshots(x, norm)
        xs.append(x)
        ys_d.append(d_labels(name))
        ys.append(snapshot_labels(x.shape[0]) if pretext != "d" else d_labels(name))
    x_all = np.concatenate(xs)  # (M, 32768, 2)
    y_all = np.concatenate(ys)
    y_d_all = np.concatenate(ys_d)
    if norm == "baseline":
        mean = std = None
    else:
        mean = x_all.reshape(-1, 2).mean(axis=0)
        std = x_all.reshape(-1, 2).std(axis=0) + 1e-8
        x_all = (x_all - mean) / std
    print(f"train snapshots={len(y_all)} pretext={pretext} norm={norm}")

    # 转置只算一次，整批驻留 GPU
    x_norm = x_all.transpose(0, 2, 1).copy()  # (M, 2, 32768)
    del x_all
    x_gpu = torch.from_numpy(x_norm).to(DEVICE)
    del x_norm
    y_gpu = torch.from_numpy(y_all.astype(np.float32)).to(DEVICE)
    yd_gpu = torch.from_numpy(y_d_all.astype(np.float32)).to(DEVICE)

    model = ConvEncoder().to(DEVICE)
    if init_state is not None:
        model.load_state_dict(init_state, strict=False)  # SSL 初始化，head 随机
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    multi = pretext == "multi"
    n = len(y_all)
    t0 = time.time()
    model.train()
    for ep in range(EPOCHS):
        perm = torch.from_numpy(np.random.RandomState(use_seed + ep).permutation(n)).to(DEVICE)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            xb = x_gpu[idx]
            yb = y_gpu[idx]
            opt.zero_grad()
            if multi:
                p_rul, p_d = model.forward_multi(xb)
                loss = loss_fn(p_rul, yb) + loss_fn(p_d, yd_gpu[idx])
            else:
                loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep+1}/{EPOCHS} mse={total/n:.2f} ({time.time()-t0:.0f}s)")
    model.eval()
    return model, mean, std


@torch.no_grad()
def extract_embeddings(
    model: ConvEncoder,
    mean: np.ndarray | None,
    std: np.ndarray | None,
    names: list[str],
    norm: str = "global",
) -> dict[str, np.ndarray]:
    embs = {}
    for name in names:
        x = load_raw(name)
        x = normalize_snapshots(x, norm, mean, std)
        out = []
        for i in range(0, len(x), 64):
            xb = torch.tensor(x[i : i + 64].transpose(0, 2, 1), dtype=torch.float32).to(DEVICE)
            out.append(model.embed(xb).cpu().numpy())
        embs[name] = np.concatenate(out)
    return embs


def train_seq_model(model_cls, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int) -> np.ndarray:
    set_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0) + 1e-8
    xtr = torch.tensor((x_train - mean) / std, dtype=torch.float32).reshape(-1, WINDOW, x_train.shape[1] // WINDOW).to(DEVICE)
    ytr = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
    xte = torch.tensor((x_test - mean) / std, dtype=torch.float32).reshape(-1, WINDOW, x_train.shape[1] // WINDOW).to(DEVICE)
    model = model_cls().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xtr, ytr), batch_size=64, shuffle=True, generator=gen)
    model.train()
    for _ in range(150):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(xte).cpu().numpy()
    return np.clip(pred, 0.0, RUL_CAP)


def build_windows_for(names: list[str], feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for name in names:
        x, y = make_windows(feats[name], WINDOW)
        xs.append(x)
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def main() -> int:
    global SEED, EPOCHS
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    SEED, EPOCHS = args.seed, args.epochs

    torch.set_num_threads(2)
    all_names = bearing_names()
    train_names = [n for n in all_names if n not in TEST_BEARINGS]
    test_names = list(TEST_BEARINGS)
    print(f"device={DEVICE} train={len(train_names)} test={test_names}")

    encoder, in_mean, in_std = train_encoder(train_names)
    print("extracting embeddings ...")
    embs = extract_embeddings(encoder, in_mean, in_std, all_names)
    hand = load_bearings()  # {name: (N,4)}

    tr_x, tr_y = build_windows_for(train_names, embs)
    te_x, te_y = build_windows_for(test_names, embs)
    hand_tr_x, hand_tr_y = build_windows_for(train_names, hand)
    hand_te_x, hand_te_y = build_windows_for(test_names, hand)

    preds = {}
    gbdt = HistGradientBoostingRegressor(random_state=SEED)
    gbdt.fit(hand_tr_x, hand_tr_y)
    preds["gbdt_hand"] = np.clip(gbdt.predict(hand_te_x), 0.0, RUL_CAP)

    gbdt2 = HistGradientBoostingRegressor(random_state=SEED)
    gbdt2.fit(tr_x, tr_y)
    preds["gbdt_emb"] = np.clip(gbdt2.predict(te_x), 0.0, RUL_CAP)

    preds["lstm_emb"] = train_seq_model(EmbLSTM, tr_x, tr_y, te_x, seed=SEED)
    preds["tf_emb"] = train_seq_model(EmbTransformer, tr_x, tr_y, te_x, seed=SEED)

    results = {}
    print(f"\n=== fixed test set {test_names}, n={len(te_y)} windows ===")
    for key, pred in preds.items():
        m = seg_metrics(pred, te_y)
        results[key] = m
        print(
            f"{key:12s} all={m['all']['mae']:7.2f} deg={m['degradation']['mae']:7.2f} "
            f"cap={m['capped']['mae']:7.2f} phm08(deg)={m['degradation']['phm08']:.3e}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_seed{SEED}" if SEED != 42 else ""
    with (OUT_DIR / f"cnn_features_result{tag}.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol": "fixed-testset DSH v2; encoder trained on 12 bearings, per-snapshot RUL pretext",
                "test_bearings": test_names,
                "emb_dim": EMB_DIM,
                "seed": SEED,
                "encoder_epochs": EPOCHS,
                "device": str(DEVICE),
                "results": results,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    print(f"written: {OUT_DIR / f'cnn_features_result{tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
