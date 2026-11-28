#!/usr/bin/env python3
"""RUL 三行基线：常数 / 寿命中位数-TIS / GBDT，留一轴承交叉验证。

任务口径（与 DSH 对齐，checkpoint v1）：
- 输入：最近 W=10 个巡检点的特征向量 (rms, kurt, env, D)，展平成 40 维
- 标签：RUL(t) = min((N-1) - t, CAP=125)，分段线性封顶（PHM08/FEMTO 惯例）
- 评估：留一轴承（LOBO），逐轴承 MAE/RMSE + PHM08 score
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES_DIR = Path(__file__).resolve().parent / "data" / "features"
OUT_DIR = Path(__file__).resolve().parent / "results"
WINDOW = 10
RUL_CAP = 125.0
FEATS = ("rms", "kurt", "env", "D")
SEED = 42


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
    """返回 (X[n, window*4], y[n])；样本 t=window-1..N-1，y=min((N-1)-t, RUL_CAP)。"""
    n = arr.shape[0]
    xs, ys = [], []
    for t in range(window - 1, n):
        xs.append(arr[t - window + 1 : t + 1].reshape(-1))
        ys.append(min(float(n - 1 - t), RUL_CAP))
    return np.asarray(xs), np.asarray(ys)


def phm08_scores(pred: np.ndarray, true: np.ndarray) -> float:
    """PHM08 非对称评分（Saxena 2008）：late(pred>true) 罚 10，early 罚 13；完美=0，越小越好。"""
    e = pred - true
    a = np.where(e <= 0, np.exp(-e / 13.0) - 1.0, np.exp(e / 10.0) - 1.0)
    return float(np.sum(a))


def evaluate(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    err = pred - true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "phm08": phm08_scores(pred, true),
        "bias": float(np.mean(err)),
        "n": int(true.size),
    }


def run_lobo(bearings: dict[str, np.ndarray]) -> list[dict]:
    names = sorted(bearings)
    rows = []
    for target in names:
        train_x, train_y, test_x, test_y = [], [], None, None
        train_lives = []
        for name in names:
            x, y = make_windows(bearings[name], WINDOW)
            if name == target:
                test_x, test_y = x, y
            else:
                train_x.append(x)
                train_y.append(y)
                train_lives.append(bearings[name].shape[0])
        train_x = np.vstack(train_x)
        train_y = np.concatenate(train_y)
        assert test_x is not None and test_y is not None

        tis_raw = np.maximum(0.0, float(np.median(train_lives)) - (np.arange(WINDOW - 1, bearings[target].shape[0], dtype=np.float64)))
        preds = {
            "const_mean": np.full_like(test_y, float(np.mean(train_y))),
            "tis_median_life": np.minimum(RUL_CAP, tis_raw),
        }
        model = HistGradientBoostingRegressor(random_state=SEED)
        model.fit(train_x, train_y)
        preds["gbdt"] = np.clip(model.predict(test_x), 0.0, RUL_CAP)

        for key, pred in preds.items():
            m = evaluate(pred, test_y)
            rows.append({"bearing": target, "model": key, **m})
            print(f"{target:12s} {key:18s} MAE={m['mae']:8.2f} RMSE={m['rmse']:8.2f} PHM08={m['phm08']:10.2f} n={m['n']}")
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    agg = []
    for key in ("const_mean", "tis_median_life", "gbdt"):
        sub = [r for r in rows if r["model"] == key]
        mae = np.mean([r["mae"] for r in sub])
        rmse = np.mean([r["rmse"] for r in sub])
        phm = sum(r["phm08"] for r in sub)
        n = sum(r["n"] for r in sub)
        agg.append({"model": key, "mean_bearing_mae": float(mae), "mean_bearing_rmse": float(rmse), "phm08_total": float(phm), "n": n})
        print(f"ALL          {key:18s} meanMAE={mae:8.2f} meanRMSE={rmse:8.2f} PHM08={phm:10.2f} n={n}")
    return agg


def main() -> int:
    bearings = load_bearings()
    print(f"bearings={len(bearings)} window={WINDOW}")
    for name, arr in sorted(bearings.items()):
        print(f"  {name}: N={arr.shape[0]}")
    rows = run_lobo(bearings)
    agg = aggregate(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "baselines_lobo.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT_DIR / "baselines_agg.json").open("w", encoding="utf-8") as fh:
        json.dump({"window": WINDOW, "rul_cap": RUL_CAP, "labels": "RUL(t)=min((N-1)-t, 125) cycles", "aggregate": agg}, fh, ensure_ascii=False, indent=2)
    print(f"written: {OUT_DIR / 'baselines_lobo.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
