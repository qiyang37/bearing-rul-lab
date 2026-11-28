# bearing-rul-lab

> **Honest benchmark & full experiment ledger for bearing RUL prediction** — including the failures.
>
> v2 dual-window ensemble is the only model in this repo to pass the pre-registered gate (**3 seeds × 3 criteria**). It is *not* a SOTA claim: it wins exactly 10/15 bearings, and we document why the rest are unwinnable on this data.

[中文 README](README.zh-CN.md) · [Model Card](MODEL_CARD.md) · [Experiment Ledger](docs/experiment-ledger.md) · [Statistical Boundary](docs/statistical-boundary.md)

## Honest boundaries (read this first)

| Fact | Numbers |
|---|---|
| Win count is **exactly at the line**, not a blowout | 10/15 in every seed (3/3 seeds pass, none dominates) |
| 3 bearings are **unbeatable on this data** | 1_2 / 2_2 / 3_4: hand features reach MAE 12–14 (noise floor); every fusion/ensemble/SSL variant loses there |
| All models sit between two **trivial yardsticks** | Constant-62.5 "no-skill" line in the degradation segment scores MAE 32.4 (not deployable — it knows it's in the final segment) |
| Evaluation is **last-window replay**, not live inference | Predictions replay the tail of known run-to-failure sequences |
| GPU nondeterminism is real | Same seed re-runs differ ~±1.7 MAE; every claim carries 3-seed error bars |

## Main result (pre-registered, gates frozen before runs)

15-fold leave-one-bearing-out on XJTU-SY (15 run-to-failure bearings, 9216 snapshots):

| seed | Degradation MAE | PHM08 | Wins vs GBDT(hand) | Gates ①<40.6 ②≥10/15 ③≤4.49e6 |
|---|---|---|---|---|
| 42 | 33.48 | 6.04e5 | 10/15 | ✓✓✓ |
| 43 | 38.72 | 3.23e6 | 10/15 | ✓✓✓ |
| 44 | 35.67 | 1.17e6 | 10/15 | ✓✓✓ |

Reference baseline GBDT(hand): MAE 40.59 / PHM08 4.49e6 (the gate thresholds are its numbers).

## What's inside

```
src/        feature extraction · 1D-CNN encoder (torch + pure-numpy inference) · LOBO pipeline · v2 dual-window
configs/    v2 pre-registered configuration
results/    v2 3-seed · baselines · 9-battle ledger · references (62.5 yardstick, scaling curve, manifests)
docs/       story · experiment ledger · statistical boundary · open problems · PREREG
data/       DATASETS.md (how to obtain XJTU-SY / IMS / FEMTO — no raw data in repo)
scripts/    reproduce_v2.sh · reproduce_probe.sh
```

## The journey in one table

| # | Attempt | Wins | Verdict |
|---|---|---|---|
| 1 | LSTM / Transformer on hand features | 6–9/15 | Ties GBDT after 3-seed error bars; PHM08 worse |
| — | Data-scaling curve | — | Gap does not open with more bearings → **data volume is not the bottleneck, features are** |
| 2 | CNN embeddings from raw signal | 8/15 | MAE/PHM08 big gains, coverage uneven |
| 3 | Prediction averaging (v1) | 10/9/11 | First gate contact; variance on marginal bearings |
| 4–8 | concat fusion · baseline-norm + D-pretext · residual · stacking · min-rule · bagging | 7–9/15 | All negative; recorded with per-bearing numbers |
| 9 | Window sweep (W=20/30) | 10–11/15 | Quality up, win-count still coin-flips |
| 10 | Condition features / multi-task pretext | 11/9/15 | Margins do not widen |
| 11 | SimCLR on IMS+FEMTO + 2×2 norm ablation | — | External SSL adds nothing over random init |
| 12 | **v2 dual-window ensemble** | **10/10/10** | **3/3 seeds × 3 criteria — pre-registered pass** |

Full per-bearing win/loss matrices, the 62.5 no-skill calibration, margin categories, and open problems live in `docs/`.

## Quick start

```bash
# 1. Get data (see data/DATASETS.md) → <data-root>/XJTU-SY_Bearing_Datasets/...
# 2. Env: Python 3.10+, torch (CPU/GPU), scikit-learn, numpy
pip install torch scikit-learn numpy

# 3. Build raw cache (CSV → binary, ~5 min)
python scripts/build_raw_cache.py --data-root <data-root>

# 4. Extract features + run the pre-registered v2 evaluation (~4 h GPU)
bash scripts/reproduce_v2.sh

# 30-minute quick probe (frozen-encoder path):
bash scripts/reproduce_probe.sh
```

## Why publish the failures?

Because the interesting question was never "can we beat GBDT" — it was **"what is the statistical ceiling of this problem?"** Twelve attempts later we can answer it precisely: on 15 run-to-failure bearings with 4 hand-crafted features and raw-signal embeddings, per-bearing win counts are decided by 0.5–5 MAE margins that flip with random seed, and the strictest sensible gate (3/3 seeds ≥ 10/15) is passable only by variance-reducing ensembles sitting exactly on the threshold. If you're building RUL models on small bearing datasets, we hope the ledger saves you a few weekends.

## Citation & license

Apache-2.0. When using numbers from this repo, please also cite the datasets you ran on (see `data/DATASETS.md`).
