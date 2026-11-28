#!/usr/bin/env python3
"""LSTM RUL baseline vs GBDT — 留一轴承 LOBO，三段指标（DSH 修订验收 v2）。

口径：
- 窗口 W=10 × (rms, kurt, env, D) → RUL = min((N-1)-t, 125)
- 主指标 = 退化段(y<125) MAE；门禁 ≤40.6 且 ≥10/15 轴承赢 GBDT
- 必报 all / degradation / capped 三行 + 逐轴承胜负表
- GBDT 在同一折内重算（本方值对拍，不引用外部结果）
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES_DIR = Path(__file__).resolve().parent / "data" / "features"
OUT_DIR = Path(__file__).resolve().parent / "results"
WINDOW = 10
RUL_CAP = 125.0
FEATS = ("rms", "kurt", "env", "D")
SEED = 42
HIDDEN = 64
LAYERS = 1
EPOCHS = 150
BATCH = 64
LR = 1e-3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMRegressor(nn.Module):
    def __init__(self, n_feats: int = 4, hidden: int = HIDDEN, layers: int = LAYERS) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_feats, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def load_bearings() -> dict[str, np.ndarray]:
    data: dict[str, np.ndarray] = {}
    for f in sorted(FEATURES_DIR.glob("*/features.csv")):
        with f.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        arr = np.array([[float(r[k]) for k in FEATS] for r in rows], dtype=np.float64)
        if arr.shape[0] >= WINDOW:
            data[f.parent.name] = arr
    return data


def make_windows(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    n = arr.shape[0]
    xs, ys = [], []
    for t in range(window - 1, n):
        xs.append(arr[t - window + 1 : t + 1].reshape(-1))
        ys.append(min(float(n - 1 - t), RUL_CAP))
    return np.asarray(xs), np.asarray(ys)


def phm08_scores(pred: np.ndarray, true: np.ndarray) -> float:
    e = pred - true
    a = np.where(e <= 0, np.exp(-e / 13.0) - 1.0, np.exp(e / 10.0) - 1.0)
    return float(np.sum(a))


def seg_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, dict]:
    out: dict[str, dict] = {}
    masks = {
        "all": np.ones(true.shape, dtype=bool),
        "degradation": true < RUL_CAP,
        "capped": true == RUL_CAP,
    }
    for name, m in masks.items():
        p, t = pred[m], true[m]
        if t.size == 0:
            out[name] = {"mae": float("nan"), "rmse": float("nan"), "phm08": float("nan"), "n": 0}
            continue
        err = p - t
        out[name] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "phm08": phm08_scores(p, t),
            "n": int(t.size),
        }
    return out


def train_lstm(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int, epochs: int) -> np.ndarray:
    set_seed(seed)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0) + 1e-8
    xtr = torch.tensor((x_train - mean) / std, dtype=torch.float32).reshape(-1, WINDOW, len(FEATS))
    ytr = torch.tensor(y_train, dtype=torch.float32)
    xte = torch.tensor((x_test - mean) / std, dtype=torch.float32).reshape(-1, WINDOW, len(FEATS))

    model = LSTMRegressor()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xtr, ytr), batch_size=BATCH, shuffle=True, generator=gen
    )
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(xte).numpy()
    return np.clip(pred, 0.0, RUL_CAP)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=0, help="仅跑前 N 折（0=全部15折）")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    epochs = args.epochs

    torch.set_num_threads(4)
    bearings = load_bearings()
    names = sorted(bearings)
    if args.folds:
        names = names[: args.folds]
    print(f"bearings={len(bearings)} folds={len(names)} window={WINDOW} cap={RUL_CAP} epochs={epochs}")

    per_bearing = []
    t0 = time.time()
    for i, target in enumerate(names):
        train_x, train_y, test_x, test_y = [], [], None, None
        for name in sorted(bearings):
            x, y = make_windows(bearings[name], WINDOW)
            if name == target:
                test_x, test_y = x, y
            else:
                train_x.append(x)
                train_y.append(y)
        train_x = np.vstack(train_x)
        train_y = np.concatenate(train_y)

        lstm_pred = train_lstm(train_x, train_y, test_x, seed=SEED + i, epochs=epochs)
        gbdt = HistGradientBoostingRegressor(random_state=SEED)
        gbdt.fit(train_x, train_y)
        gbdt_pred = np.clip(gbdt.predict(test_x), 0.0, RUL_CAP)

        lm = seg_metrics(lstm_pred, test_y)
        gm = seg_metrics(gbdt_pred, test_y)
        per_bearing.append({"bearing": target, "lstm": lm, "gbdt": gm})
        print(
            f"[{i+1}/{len(names)}] {target:12s} "
            f"lstm(deg)={lm['degradation']['mae']:7.2f} gbdt(deg)={gm['degradation']['mae']:7.2f} "
            f"lstm(all)={lm['all']['mae']:7.2f} gbdt(all)={gm['all']['mae']:7.2f} "
            f"({time.time()-t0:.0f}s)"
        )

    summary = []
    for seg in ("all", "degradation", "capped"):
        for model in ("lstm", "gbdt"):
            seg_rows = [r for r in per_bearing if r[model][seg]["n"] > 0]
            maes = [r[model][seg]["mae"] for r in seg_rows]
            rmses = [r[model][seg]["rmse"] for r in seg_rows]
            ns = [r[model][seg]["n"] for r in seg_rows]
            summary.append(
                {
                    "segment": seg,
                    "model": model,
                    "mean_bearing_mae": float(np.mean(maes)) if maes else float("nan"),
                    "mean_bearing_rmse": float(np.mean(rmses)) if rmses else float("nan"),
                    "phm08_total": float(sum(r[model][seg]["phm08"] for r in seg_rows)),
                    "n": int(sum(ns)),
                }
            )
            print(f"ALL {seg:12s} {model:6s} meanMAE={np.mean(maes) if maes else float('nan'):7.2f} meanRMSE={np.mean(rmses) if rmses else float('nan'):7.2f} n={sum(ns) if ns else 0}")

    wins, losses = [], []
    for r in per_bearing:
        lm = r["lstm"]["degradation"]["mae"]
        gm = r["gbdt"]["degradation"]["mae"]
        row = [r["bearing"], round(lm, 1), round(gm, 1)]
        (losses if lm >= gm else wins).append(row)
    print(f"degradation LSTM wins {len(wins)}/{len(per_bearing)}: {wins}")
    print(f"degradation LSTM losses {len(losses)}: {losses}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "lstm_segments_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "window": WINDOW,
                "rul_cap": RUL_CAP,
                "epochs": epochs,
                "hidden": HIDDEN,
                "note": "degradation = y < 125; capped = y == 125; gbdt recomputed in-fold",
                "summary": summary,
                "degradation_lstm_wins_vs_gbdt": wins,
                "degradation_lstm_losses_vs_gbdt": losses,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    with (OUT_DIR / "lstm_lobo.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bearing", "model", "segment", "mae", "rmse", "phm08", "n"])
        for r in per_bearing:
            for model in ("lstm", "gbdt"):
                for seg in ("all", "degradation", "capped"):
                    m = r[model][seg]
                    writer.writerow([r["bearing"], model, seg, m["mae"], m["rmse"], m["phm08"], m["n"]])
    print(f"written: {OUT_DIR / 'lstm_segments_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
