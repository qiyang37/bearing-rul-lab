#!/usr/bin/env python3
"""P2-0 数据适配器：IMS + FEMTO 原始快照 → 统一预训练缓存（raw_cache_x/）。

- IMS：raw/{1st,2nd}_test 时间戳命名 ASCII，20480×8（20kHz），取前 2 通道对
- FEMTO：Learning_set/BearingX_Y/acc_*.csv，2560×6（时标+横纵振动），取 5,6 列
- 编码器尾部 GAP 支持任意长度，不做重采样；每来源一个 .npy + index.json 记口径
- 仅用于 SSL 预训练（无监督）；RUL 监督评估仍只用 XJTU
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

IMS_ROOT = Path(r"D:\轴承数据\IMS\raw")
FEMTO_ROOT = Path(r"D:\轴承数据\FEMTO\Learning_set")
OUT_DIR = Path(__file__).resolve().parent / "data" / "raw_cache_x"


def build_ims() -> list[dict]:
    meta = []
    for test in ("1st_test", "2nd_test"):
        d = IMS_ROOT / test
        files = sorted(d.iterdir(), key=lambda p: p.name)  # 时间戳命名，字典序=时序
        arrays = []
        for f in files:
            a = pd.read_csv(f, sep="\t", header=None, dtype=np.float32).values
            arrays.append(a[:, :2])  # 前 2 通道（竖直/水平）
        stack = np.stack(arrays)
        np.save(OUT_DIR / f"IMS_{test}.npy", stack)
        meta.append({
            "name": f"IMS_{test}", "source": "IMS", "snapshots": int(stack.shape[0]),
            "points": int(stack.shape[1]), "channels": 2, "fs_hz": 20000,
            "interval": "10min", "note": "R2F 测试段，快照时序=文件名字典序；仅用于 SSL 预训练",
        })
        print(f"IMS_{test}: {stack.shape} {stack.nbytes/1e6:.0f}MB")
    return meta


def build_femto() -> list[dict]:
    meta = []
    for bearing in ("Bearing1_1", "Bearing2_1", "Bearing3_1"):
        d = FEMTO_ROOT / bearing
        files = sorted(d.glob("acc_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
        arrays = []
        for f in files:
            a = pd.read_csv(f, header=None, dtype=np.float32).values
            arrays.append(a[:, 4:6])  # 横/纵振动
        stack = np.stack(arrays)
        np.save(OUT_DIR / f"FEMTO_{bearing}.npy", stack)
        meta.append({
            "name": f"FEMTO_{bearing}", "source": "FEMTO/IEEE-PHM2012", "snapshots": int(stack.shape[0]),
            "points": int(stack.shape[1]), "channels": 2, "fs_hz": 25600,
            "interval": "10s", "note": "R2F 学习集；仅用于 SSL 预训练",
        })
        print(f"FEMTO_{bearing}: {stack.shape} {stack.nbytes/1e6:.0f}MB")
    return meta


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = build_ims() + build_femto()
    with (OUT_DIR / "index.json").open("w", encoding="utf-8") as fh:
        json.dump({"datasets": meta, "usage": "SSL pretraining only; RUL eval stays XJTU-only"}, fh, ensure_ascii=False, indent=2)
    total = sum(m["snapshots"] for m in meta)
    print(f"done: {len(meta)} units, {total} snapshots ({time.time()-t0:.0f}s) -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
