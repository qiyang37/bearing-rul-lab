"""v2 双窗预测集成（预注册主模型）。

pred = mean( mean(hand@W10, emb@W10), mean(hand@W20, emb@W20) )，裁剪 [0, RUL_CAP]。

评估注意：W10 与 W20 预测点数不同，集成必须对齐到双窗重叠时段（t ≥ w2-1），
所有模型统一在同一时段上计分——这是时间轴的数学必需，不是调参。
"""
from __future__ import annotations

import numpy as np

RUL_CAP = 125.0
W1, W2 = 10, 20
FEATS = ("rms", "kurt", "env", "D")


def make_windows(features: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """features: (N, F) → 滑窗 (n, window*F) + 标签 min((N-1)-t, RUL_CAP)。"""
    n = features.shape[0]
    xs, ys = [], []
    for t in range(window - 1, n):
        xs.append(features[t - window + 1 : t + 1].reshape(-1))
        ys.append(min(float(n - 1 - t), RUL_CAP))
    return np.asarray(xs), np.asarray(ys)


def clip125(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 0.0, RUL_CAP)


class DualWindowEnsemble:
    """由四个已拟合模型组成的 v2 推理器。"""

    def __init__(self, hand_w1, emb_w1, hand_w2, emb_w2, w1: int = W1, w2: int = W2):
        self.models = {"h1": hand_w1, "e1": emb_w1, "h2": hand_w2, "e2": emb_w2}
        self.w1, self.w2 = w1, w2

    def predict(self, hand_x1, emb_x1, hand_x2, emb_x2) -> dict[str, np.ndarray]:
        avg1 = clip125((clip125(self.models["h1"].predict(hand_x1)) + clip125(self.models["e1"].predict(emb_x1))) / 2.0)
        avg2 = clip125((clip125(self.models["h2"].predict(hand_x2)) + clip125(self.models["e2"].predict(emb_x2))) / 2.0)
        L = len(avg2)
        dual = clip125((avg1[-L:] + avg2) / 2.0)
        return {"avg_w1": avg1[-L:], "avg_w2": avg2, "dual": dual}


def align_labels(y_w1: np.ndarray, w2: int) -> np.ndarray:
    """把 W1 标签切到双窗重叠时段，供统一计分。"""
    return y_w1[-(len(y_w1) - w2 + 1):]
