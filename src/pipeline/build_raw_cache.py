#!/usr/bin/env python3
"""把 XJTU-SY 原始振动 CSV 一次性转成每轴承 .npy 缓存（float32, shape=(N, 32768, 2)）。

特征线 B（CNN 编码器）的前置步骤：训练时直接读二进制，不再解析 2.4GB CSV 文本。
只读原始数据，不改动 D:\\轴承数据 下任何文件。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

DATA_ROOT = Path(r"D:\轴承数据\XJTU-SY_Bearing_Datasets")
OUT_DIR = Path(__file__).resolve().parent / "data" / "raw_cache"
CONDITIONS = ("35Hz12kN", "37.5Hz11kN", "40Hz10kN")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    t0 = time.time()
    for cond in CONDITIONS:
        for bearing_dir in sorted((DATA_ROOT / cond).iterdir()):
            if not bearing_dir.is_dir() or not bearing_dir.name.startswith("Bearing"):
                continue
            files = sorted(bearing_dir.glob("*.csv"), key=lambda p: int(p.stem))
            arrays = []
            for f in files:
                arr = np.loadtxt(f, delimiter=",", skiprows=1, dtype=np.float32)
                arrays.append(arr)
            stack = np.stack(arrays)  # (N, 32768, 2)
            out = OUT_DIR / f"{bearing_dir.name}.npy"
            np.save(out, stack)
            meta[bearing_dir.name] = {
                "condition": cond,
                "snapshots": int(stack.shape[0]),
                "points": int(stack.shape[1]),
                "channels": int(stack.shape[2]),
                "file": out.name,
            }
            print(f"{cond}/{bearing_dir.name}: {stack.shape} {stack.nbytes/1e6:.0f}MB ({time.time()-t0:.0f}s)")
    with (OUT_DIR / "index.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    total = sum(m["snapshots"] for m in meta.values())
    print(f"done: bearings={len(meta)} snapshots={total} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
