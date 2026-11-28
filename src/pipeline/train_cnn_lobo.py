#!/usr/bin/env python3
"""特征线 B 官方门禁评估：LOBO 全协议，CNN 嵌入模型 vs GBDT(hand)。

每折：在其余 14 轴承上训练 CNN 编码器（单快照 RUL 预训练）→ 提嵌入 →
下游模型训练 → 测试轴承上出三段指标。
门禁（DSH 口径，对照 GBDT(hand)）：退化段 MAE<40.6、PHM08≤4.49e6、胜场≥10/15。
路径 C（多种子）：--models gbdt 只跑 gbdt_hand+gbdt_emb，--seed 指定种子。
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from train_cnn_features import (
    EmbLSTM,
    EmbTransformer,
    bearing_names,
    extract_embeddings,
    train_encoder,
    train_seq_model,
)
from train_lstm import (
    FEATS,
    OUT_DIR,
    SEED,
    WINDOW,
    load_bearings,
    make_windows,
    seg_metrics,
    set_seed,
)


def build_windows_for(names: list[str], feats: dict[str, np.ndarray], window: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    w = WINDOW if window is None else window
    xs, ys = [], []
    for name in names:
        x, y = make_windows(feats[name], w)
        xs.append(x)
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def oof_hand_residuals(train_names: list[str], hand: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """内层留一：对每个训练轴承，用其余轴承训 gbdt_hand 预测它；残差 = y - pred（防泄漏）。"""
    resid: dict[str, np.ndarray] = {}
    for b in train_names:
        sub = [n for n in train_names if n != b]
        sx, sy = build_windows_for(sub, hand)
        bx, by = build_windows_for([b], hand)
        m = HistGradientBoostingRegressor(random_state=SEED)
        m.fit(sx, sy)
        resid[b] = by - np.clip(m.predict(bx), 0.0, 125.0)
    return resid


def cond_onehot(name: str) -> np.ndarray:
    v = np.zeros(3, dtype=np.float64)
    v[int(name[len("Bearing")]) - 1] = 1.0
    return v


def build_windows_cond(names: list[str], feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """嵌入窗 + 工况 one-hot（3列），仅喂嵌入侧。"""
    xs, ys = [], []
    for name in names:
        x, y = make_windows(feats[name], WINDOW)
        xs.append(np.hstack([x, np.tile(cond_onehot(name), (len(y), 1))]))
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def window_stats(hand_win: np.ndarray) -> np.ndarray:
    """手工窗（10×4 展平）→ 元特征：末D/D斜率/D均值/D线性度/末kurt/末rms/末env。"""
    w = hand_win.reshape(WINDOW, len(FEATS))
    d = w[:, 3]
    t = np.arange(WINDOW, dtype=np.float64)
    tc = t - t.mean()
    denom = float((tc**2).sum())
    slope = float((tc * (d - d.mean())).sum() / denom) if denom > 0 else 0.0
    ss_tot = float(((d - d.mean()) ** 2).sum())
    resid_var = float(((d - (d.mean() + slope * tc)) ** 2).sum())
    linearity = 1.0 - resid_var / ss_tot if ss_tot > 1e-12 else 1.0
    return np.array([d[-1], d[-1] - d[0], float(d.mean()), linearity, w[-1, 1], w[-1, 0], w[-1, 2]], dtype=np.float64)


def oof_stack_features(train_names, hand, embs):
    """内层留一：每个训练轴承的 hand/emb out-of-fold 预测 + 窗口统计 → 元训练集（含逐轴承均衡权重）。"""
    rows, targets, weights = [], [], []
    for b in train_names:
        sub = [n for n in train_names if n != b]
        h_sx, h_sy = build_windows_for(sub, hand)
        e_sx, _ = build_windows_for(sub, embs)
        h_bx, y_b = build_windows_for([b], hand)
        e_bx, _ = build_windows_for([b], embs)
        m_h = HistGradientBoostingRegressor(random_state=SEED).fit(h_sx, h_sy)
        m_e = HistGradientBoostingRegressor(random_state=SEED).fit(e_sx, h_sy)
        p_h = np.clip(m_h.predict(h_bx), 0.0, 125.0)
        p_e = np.clip(m_e.predict(e_bx), 0.0, 125.0)
        for i in range(len(y_b)):
            s = window_stats(h_bx[i])
            rows.append(np.concatenate([[p_h[i], p_e[i], p_h[i] - p_e[i], p_h[i] / (p_e[i] + 1.0)], s]))
        targets.append(y_b)
        weights.append(np.full(len(y_b), 1.0 / len(y_b)))  # 逐轴承均衡：每轴承总权重=1
    return np.asarray(rows), np.concatenate(targets), np.concatenate(weights)


def main() -> int:
    import argparse

    import train_cnn_features as tcf

    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=0, help="仅跑前 N 折（0=全部15折）")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖编码器 epochs（默认60）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", choices=("all", "gbdt", "fusion", "resid", "stack", "gate", "bag", "dual"), default="all", help="dual=双窗预测集成（预注册主模型）")
    parser.add_argument("--pretext", choices=("rul", "d", "multi"), default="rul", help="multi=RUL+D双头多任务预训练")
    parser.add_argument("--norm", choices=("global", "baseline", "snapshot"), default="global", help="snapshot=每快照逐通道z-score（SSL口径）")
    parser.add_argument("--cond", action="store_true", help="工况one-hot(3列)拼到嵌入窗（仅嵌入侧）")
    parser.add_argument("--frozen-encoder", type=str, default=None, help="冻结编码器npz路径（跳过每折训练，一次性提取）")
    parser.add_argument("--init-encoder", type=str, default=None, help="SSL初始化npz路径（每折监督微调前加载权重）")
    parser.add_argument("--window", type=int, default=None, help="下游窗长（默认10，P0扫描用20/30）")
    parser.add_argument("--window2", type=int, default=None, help="第二窗长（dual-window 预测集成模式）")
    parser.add_argument("--batch", type=int, default=None, help="编码器batch（默认32；新协议可加大提升GPU利用率）")
    args = parser.parse_args()
    if args.epochs is not None:
        tcf.EPOCHS = args.epochs
    if args.batch is not None:
        tcf.BATCH = args.batch
    global WINDOW
    if args.window is not None:
        WINDOW = args.window
        import train_lstm as _tl
        _tl.WINDOW = args.window
    seed = args.seed
    tcf.SEED = seed

    torch.set_num_threads(2)
    set_seed(seed)
    all_names = bearing_names()
    if args.folds:
        all_names = all_names[: args.folds]
    hand = load_bearings()
    if args.models == "gbdt":
        models = ("gbdt_hand", "gbdt_emb")
    elif args.models == "fusion":
        models = ("gbdt_hand", "gbdt_emb", "gbdt_fusion", "gbdt_avg")
    elif args.models == "resid":
        models = ("gbdt_hand", "gbdt_emb", "gbdt_avg", "gbdt_resid")
    elif args.models == "stack":
        models = ("gbdt_hand", "gbdt_emb", "gbdt_avg", "gbdt_stack")
    elif args.models == "gate":
        models = ("gbdt_hand", "gbdt_emb", "gbdt_avg", "gbdt_min", "gbdt_stack")
    elif args.models == "bag":
        models = ("gbdt_hand", "gbdt_emb", "gbdt_avg", "gbdt_emb_bag", "gbdt_avg_bag")
    elif args.models == "dual":
        models = ("gbdt_hand", "gbdt_hand_w2", "gbdt_avg", "gbdt_avg_w2", "gbdt_dual")
    else:
        models = ("gbdt_hand", "gbdt_emb", "lstm_emb", "tf_emb")
    primary = {"fusion": "gbdt_fusion", "resid": "gbdt_resid", "stack": "gbdt_stack", "gate": "gbdt_min", "bag": "gbdt_avg_bag", "dual": "gbdt_dual"}.get(args.models, "gbdt_emb")
    variant = "" if (args.pretext == "rul" and args.norm == "global") else f"_{args.pretext}-{args.norm}"
    if args.cond:
        variant += "_cond"
    if args.frozen_encoder:
        variant += "_frozen"
    if args.init_encoder:
        variant += "_sslinit"
    if args.window is not None and args.window != 10:
        variant += f"_w{args.window}"
    if args.batch is not None and args.batch != 32:
        variant += f"_b{args.batch}"
    print(f"LOBO-CNN: bearings={len(all_names)} seed={seed} models={models} variant={variant or 'v1'}"
          f"{' frozen=' + args.frozen_encoder if args.frozen_encoder else ''}")

    frozen_embs = None
    init_state = None
    if args.frozen_encoder:
        from train_cnn_features import load_torch_from_npz_path
        fz = load_torch_from_npz_path(args.frozen_encoder).to(__import__("train_cnn_features", fromlist=["DEVICE"]).DEVICE)
        frozen_embs = extract_embeddings(fz, None, None, all_names, norm=args.norm)
        print(f"frozen encoder loaded, embeddings extracted once for {len(all_names)} bearings")
    if args.init_encoder:
        from train_cnn_features import load_torch_from_npz_path
        init_state = load_torch_from_npz_path(args.init_encoder).state_dict()
        print(f"SSL init state loaded: {args.init_encoder}")

    rows = []
    t0 = time.time()
    for i, target in enumerate(all_names):
        train_names = [n for n in all_names if n != target]
        embs_bag = None
        if frozen_embs is not None:
            embs = frozen_embs
        elif args.models == "bag":
            emb_sets = []
            for k in range(3):
                enc, m, s = train_encoder(train_names, pretext=args.pretext, norm=args.norm, seed=seed + 7919 * k, init_state=init_state)
                emb_sets.append(extract_embeddings(enc, m, s, all_names, norm=args.norm))
            embs = emb_sets[0]
            embs_bag = {n: np.mean([e[n] for e in emb_sets], axis=0) for n in all_names}
        else:
            encoder, in_mean, in_std = train_encoder(train_names, pretext=args.pretext, norm=args.norm, init_state=init_state)
            embs = extract_embeddings(encoder, in_mean, in_std, all_names, norm=args.norm)

        emb_builder = build_windows_cond if args.cond else build_windows_for
        tr_x, tr_y = emb_builder(train_names, embs)
        te_x, te_y = emb_builder([target], embs)
        hand_tr_x, hand_tr_y = build_windows_for(train_names, hand)
        hand_te_x, hand_te_y = build_windows_for([target], hand)

        preds = {}
        gbdt_hand = HistGradientBoostingRegressor(random_state=seed)
        gbdt_hand.fit(hand_tr_x, hand_tr_y)
        preds["gbdt_hand"] = np.clip(gbdt_hand.predict(hand_te_x), 0.0, 125.0)
        gbdt_emb = HistGradientBoostingRegressor(random_state=seed)
        gbdt_emb.fit(tr_x, tr_y)
        preds["gbdt_emb"] = np.clip(gbdt_emb.predict(te_x), 0.0, 125.0)
        if "gbdt_fusion" in models:
            fu_tr = np.hstack([hand_tr_x, tr_x])
            fu_te = np.hstack([hand_te_x, te_x])
            gbdt_fu = HistGradientBoostingRegressor(random_state=seed)
            gbdt_fu.fit(fu_tr, tr_y)
            preds["gbdt_fusion"] = np.clip(gbdt_fu.predict(fu_te), 0.0, 125.0)
        if "gbdt_avg" in models:
            preds["gbdt_avg"] = np.clip((preds["gbdt_hand"] + preds["gbdt_emb"]) / 2.0, 0.0, 125.0)
        if "gbdt_dual" in models:
            w2 = args.window2 or 20
            h2_tr_x, h2_tr_y = build_windows_for(train_names, hand, window=w2)
            h2_te_x, _ = build_windows_for([target], hand, window=w2)
            e2_tr_x, _ = build_windows_for(train_names, embs, window=w2)
            e2_te_x, _ = build_windows_for([target], embs, window=w2)
            g2h = HistGradientBoostingRegressor(random_state=seed).fit(h2_tr_x, h2_tr_y)
            g2e = HistGradientBoostingRegressor(random_state=seed).fit(e2_tr_x, h2_tr_y)
            p2h = np.clip(g2h.predict(h2_te_x), 0.0, 125.0)
            preds["gbdt_hand_w2"] = p2h
            preds["gbdt_avg_w2"] = np.clip((p2h + np.clip(g2e.predict(e2_te_x), 0.0, 125.0)) / 2.0, 0.0, 125.0)
            preds["gbdt_dual"] = np.clip((preds["gbdt_avg"][-len(preds["gbdt_avg_w2"]):] + preds["gbdt_avg_w2"]) / 2.0, 0.0, 125.0)
            # 时间轴对齐：所有模型统一评估在双窗重叠时段（t ≥ w2-1）
            L = len(preds["gbdt_avg_w2"])
            for k in list(preds):
                preds[k] = preds[k][-L:]
            te_y = te_y[-L:]
        if "gbdt_resid" in models:
            oof = oof_hand_residuals(train_names, hand)
            resid_y = np.concatenate([oof[n] for n in train_names])
            gbdt_res = HistGradientBoostingRegressor(random_state=seed)
            gbdt_res.fit(tr_x, resid_y)
            preds["gbdt_resid"] = np.clip(preds["gbdt_hand"] + gbdt_res.predict(te_x), 0.0, 125.0)
        if "gbdt_stack" in models:
            meta_x, meta_y, meta_w = oof_stack_features(train_names, hand, embs)
            gbdt_meta = HistGradientBoostingRegressor(random_state=seed, max_depth=3)
            gbdt_meta.fit(meta_x, meta_y, sample_weight=meta_w)
            te_hx, _ = build_windows_for([target], hand)
            p_h, p_e = preds["gbdt_hand"], preds["gbdt_emb"]
            test_feats = np.column_stack([
                p_h,
                p_e,
                p_h - p_e,
                p_h / (p_e + 1.0),
                np.stack([window_stats(te_hx[i]) for i in range(len(te_hx))]),
            ])
            preds["gbdt_stack"] = np.clip(gbdt_meta.predict(test_feats), 0.0, 125.0)
        if "gbdt_min" in models:
            preds["gbdt_min"] = np.clip(np.minimum(preds["gbdt_hand"], preds["gbdt_emb"]), 0.0, 125.0)
        if "gbdt_emb_bag" in models and embs_bag is not None:
            bag_tr_x, bag_tr_y = build_windows_for(train_names, embs_bag)
            bag_te_x, bag_te_y = build_windows_for([target], embs_bag)
            gbdt_emb_bag = HistGradientBoostingRegressor(random_state=seed)
            gbdt_emb_bag.fit(bag_tr_x, bag_tr_y)
            preds["gbdt_emb_bag"] = np.clip(gbdt_emb_bag.predict(bag_te_x), 0.0, 125.0)
            preds["gbdt_avg_bag"] = np.clip((preds["gbdt_hand"] + preds["gbdt_emb_bag"]) / 2.0, 0.0, 125.0)
        if "lstm_emb" in models:
            preds["lstm_emb"] = train_seq_model(EmbLSTM, tr_x, tr_y, te_x, seed=seed + i)
        if "tf_emb" in models:
            preds["tf_emb"] = train_seq_model(EmbTransformer, tr_x, tr_y, te_x, seed=seed + i)

        fold = {"bearing": target}
        for key, pred in preds.items():
            fold[key] = seg_metrics(pred, te_y)
        rows.append(fold)
        el = time.time() - t0
        eta = el / (i + 1) * (len(all_names) - i - 1)
        print(
            f"[{i+1}/{len(all_names)}] {target:12s} "
            f"{primary}(deg)={fold[primary]['degradation']['mae']:7.2f} "
            f"gbdt_hand(deg)={fold['gbdt_hand']['degradation']['mae']:7.2f} "
            f"({el/60:.1f}m elapsed, ETA {eta/60:.1f}m)"
        )

    print("\n=== LOBO-CNN aggregate (mean bearing MAE) ===")
    summary = []
    for seg in ("all", "degradation", "capped"):
        for model in models:
            seg_rows = [r for r in rows if r[model][seg]["n"] > 0]
            maes = [r[model][seg]["mae"] for r in seg_rows]
            summary.append(
                {
                    "segment": seg,
                    "model": model,
                    "mean_bearing_mae": float(np.mean(maes)) if maes else float("nan"),
                    "phm08_total": float(sum(r[model][seg]["phm08"] for r in seg_rows)),
                    "n": int(sum(r[model][seg]["n"] for r in seg_rows)),
                }
            )
            print(f"{seg:12s} {model:12s} meanMAE={np.mean(maes) if maes else float('nan'):7.2f}")

    wins, losses = [], []
    for r in rows:
        m = r[primary]["degradation"]["mae"]
        base = r["gbdt_hand"]["degradation"]["mae"]
        row = [r["bearing"], round(m, 1), round(base, 1)]
        (losses if m >= base else wins).append(row)
    print(f"degradation {primary} vs GBDT(hand): wins {len(wins)}/{len(rows)}")
    print(f"wins: {wins}")
    print(f"losses: {losses}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.models == "fusion":
        json_stem = csv_stem = f"cnn_lobo_fusion{variant}_seed{seed}"
    elif args.models == "dual":
        json_stem = csv_stem = f"cnn_lobo_dual_w{args.window or 10}-{args.window2 or 20}_b{args.batch or 32}_seed{seed}"
    elif args.models in ("resid", "stack", "gate", "bag"):
        json_stem = csv_stem = f"cnn_lobo_{args.models}{variant}_seed{seed}"
    elif variant:
        json_stem = csv_stem = f"cnn_lobo{variant}_seed{seed}"
    elif seed == 42:
        json_stem, csv_stem = "cnn_lobo_summary", "cnn_lobo"
    else:
        json_stem = csv_stem = f"cnn_lobo_seed{seed}"
    with (OUT_DIR / f"{json_stem}.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol": "LOBO; per-fold CNN encoder (60ep) + downstream; gate vs gbdt_hand",
                "seed": seed,
                "pretext": args.pretext,
                "norm": args.norm,
                "models": list(models),
                "summary": summary,
                "primary": primary,
                "primary_wins_vs_gbdt_hand": wins,
                "primary_losses_vs_gbdt_hand": losses,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    with (OUT_DIR / f"{csv_stem}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bearing", "model", "segment", "mae", "rmse", "phm08", "n"])
        for r in rows:
            for model in models:
                for seg in ("all", "degradation", "capped"):
                    m = r[model][seg]
                    writer.writerow([r["bearing"], model, seg, m["mae"], m["rmse"], m["phm08"], m["n"]])
    print(f"written: {OUT_DIR / f'{json_stem}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
