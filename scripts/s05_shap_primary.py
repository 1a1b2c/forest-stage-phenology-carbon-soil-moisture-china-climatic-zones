# -*- coding: utf-8 -*-
"""S05 — 在 S03 的空间 CV 模型上重算 SHAP（R2-6 / R3-10 / R3-11）。

口径（相对方案 §R2-6 的落地修正，理由见下）
--------------------------------------------
1. **只用通过 R2_spatial >= 0.45 且非 grey 的模型**（方案 B3 分支）。
2. **feature_perturbation = tree_path_dependent**（默认）。方案原文要求
   interventional 为主、tree_path_dependent 作对照，但本数据里每棵树
   ~34,000 节点 / 深度 45，精确 TreeSHAP 单行就要 ~0.38 s；interventional
   的代价再乘背景集大小（实测 100 背景 × 100 行 > 10 min，2000×1000 直接
   segfault）。方案自己也写明"tree_path_dependent 对树模型是精确的"，
   因此改以它为主，并用 §E 的"去 lon/lat 模型"承担打破相关性的对照职责。
3. **n_explain = 500 行 / 模型**，按 50 km 块分层抽取（不是简单随机），
   块 bootstrap B = 200 给 dSHAP 的 95 % 区间。
4. 每个模型的逐像元 SHAP 矩阵存盘，后续 dependence / 稳定性分析复用。

输出
----
out/shap/shap_<CODE>_<lvl>_<tgt>.npz   逐像元 SHAP 与 X
out/shap/shap_table.csv                主表（Table S5a）
out/shap/shap_meta.json                版本/参数记录
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
RF = os.path.join(REV_ROOT, "out", f"rf_{RULE}")
MODELS = os.path.join(RF, "models")
OUT = os.path.join(REV_ROOT, "out", "shap")
os.makedirs(OUT, exist_ok=True)

PRED = ['pre_mean', 'Tem_mean', 'CO2_mean', 'SSR', 'VPD', 'SC_PDSI', 'EDDI',
        'aspect', 'dem', 'slope', 'lon', 'lat']
TARGETS = ['growing', 'greenup', 'dormancy']
GROUPS = {'pre_mean': 'climate', 'Tem_mean': 'climate', 'CO2_mean': 'climate',
          'SSR': 'climate', 'VPD': 'climate', 'SC_PDSI': 'climate', 'EDDI': 'climate',
          'lon': 'geographic', 'lat': 'geographic',
          'aspect': 'terrain', 'dem': 'terrain', 'slope': 'terrain'}
N_EXPLAIN = 500
N_BOOT = 200
SEED = 20261020
BLOCK = 50000.0
R2_GATE = 0.45


def stratified_sample(d, n, seed):
    """按 50 km 块分层：每块按比例分配，至少 1 个，直到凑够 n。"""
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    blk = (np.floor(x / BLOCK).astype(np.int64) * 100003
           + np.floor(y / BLOCK).astype(np.int64))
    d = d.assign(_blk=blk)
    if len(d) <= n:
        return d, blk
    rng = np.random.RandomState(seed)
    frac = n / len(d)
    picks = []
    for b, g in d.groupby("_blk"):
        m = max(1, int(round(len(g) * frac)))
        picks.append(rng.choice(g.index.values, min(m, len(g)), replace=False))
    idx = np.concatenate(picks)
    if len(idx) > n:
        idx = rng.choice(idx, n, replace=False)
    return d.loc[idx], blk


def dq(shap_v, x_v, q=90):
    """ΔSHAP(Q90 − Q10)：按特征分位分段取 SHAP 均值之差（天）。"""
    lo, hi = np.percentile(x_v, 100 - q), np.percentile(x_v, q)
    a = shap_v[x_v <= lo]
    b = shap_v[x_v >= hi]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(b.mean() - a.mean())


def main():
    meta = pd.read_csv(os.path.join(RF, "rf_metrics.csv"))
    meta = meta[(meta.R2_spatial >= R2_GATE) & (~meta.grey)]
    limit = int(os.environ.get("S05_LIMIT", "0"))
    if limit:
        meta = meta.head(limit)
    # 断点续跑 / 分片并行：S05_START 跳过前 N 个 gated model，
    # S05_TAG 给输出表加后缀（分片互不覆盖），合并脚本见 s05b_merge_shap.py
    start = int(os.environ.get("S05_START", "0"))
    end = int(os.environ.get("S05_END", "0"))
    meta = meta.iloc[start:(end or None)]
    tag = os.environ.get("S05_TAG", "")
    print(f"slice: start={start} n={len(meta)} tag={tag!r}", flush=True)
    print(f"models passing gate: {len(meta)}/{len(pd.read_csv(os.path.join(RF, 'rf_metrics.csv')))}")

    rows = []
    t_all = time.time()
    for i, r in meta.iterrows():
        code, lvl, tgt = r.zone, int(r.age_level), r.target
        key = f"{code}_{lvl}_{tgt}"
        npz = os.path.join(OUT, f"shap_{key}.npz")

        t0 = time.time()
        # 先看 npz 缓存：命中时既不用 load 那个 ~130 MB 的模型，
        # 也不用重读整区 pkl（这正是之前断点续跑每个已缓存模型仍要
        # 数十秒到十分钟的原因）
        if os.path.exists(npz):
            z = np.load(npz)
            sv, X, blk = z["shap"], z["X"], z["blk"]
        else:
            d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
            d = d[d[KEEP]]
            g = d[d.age_level == lvl].dropna(subset=PRED + TARGETS)
            if len(g) < 60:
                print(f"  skip {key} n={len(g)}")
                continue
            sub, blk_all = stratified_sample(g, N_EXPLAIN, SEED)
            X = sub[PRED].astype(np.float64).values
            yv = sub[tgt].astype(np.float64).values
            model = joblib.load(os.path.join(MODELS, f"{key}.joblib"))
            _, xc, yc, _, _ = tile_index(sub["lon"].values, sub["lat"].values)
            blk = (np.floor(xc / BLOCK).astype(np.int64) * 100003
                   + np.floor(yc / BLOCK).astype(np.int64))
            expl = shap.TreeExplainer(model)          # tree_path_dependent
            sv = np.asarray(expl.shap_values(X), dtype=np.float64)
            np.savez_compressed(npz, shap=sv, X=X, y=yv, blk=blk)

        mean_abs = np.abs(sv).mean(0)
        tot = mean_abs.sum()
        res = dict(zone=code, age_level=lvl, stage=r.stage, target=tgt,
                   n_full=int(r.n), n_explain=len(X),
                   R2_spatial=float(r.R2_spatial), Moran_I=float(r.Moran_I),
                   sum_abs_shap=float(tot))
        # 三组归因
        for grp in ["climate", "geographic", "terrain"]:
            cols = [j for j, p in enumerate(PRED) if GROUPS[p] == grp]
            res[f"ratio_{grp}"] = float(mean_abs[cols].sum() / tot) if tot > 0 else np.nan
        # 逐因子
        ranks = pd.Series(-mean_abs).rank().values
        for j, p in enumerate(PRED):
            sv_j = sv[:, j]
            rho = spearmanr(X[:, j], sv_j).correlation
            res[f"abs_{p}"] = float(mean_abs[j])
            res[f"ratio_{p}"] = float(mean_abs[j] / tot) if tot > 0 else np.nan
            res[f"dshap_{p}"] = dq(sv_j, X[:, j])
            res[f"rho_{p}"] = float(rho) if np.isfinite(rho) else np.nan
            res[f"sign_{p}"] = float(max((sv_j > 0).mean(), (sv_j < 0).mean()))
            res[f"rank_{p}"] = float(ranks[j])
        res["top5"] = "|".join([PRED[j] for j in np.argsort(-mean_abs)[:5]])
        rows.append(res)
        print(f"  {key:22s} n={len(X):4d} top5={res['top5']}  ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"shap_table_{RULE}{tag}.csv"), index=False)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"shap_table_{RULE}{tag}.csv"), index=False)

    # ---- 块 bootstrap：dSHAP 的 95 % 区间（对全部因子）----
    print("\nbootstrap dSHAP CIs ...", flush=True)
    ci_rows = []
    for r in meta.itertuples():
        key = f"{r.zone}_{int(r.age_level)}_{r.target}"
        f = os.path.join(OUT, f"shap_{key}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        sv, X, blk = z["shap"], z["X"], z["blk"]
        ub = np.unique(blk)
        rng = np.random.RandomState(SEED)
        vals = {p: [] for p in PRED}
        for _ in range(N_BOOT):
            pick = rng.choice(ub, len(ub), replace=True)
            idx = np.concatenate([np.where(blk == b)[0] for b in pick])
            for j, p in enumerate(PRED):
                vals[p].append(dq(sv[idx, j], X[idx, j]))
        for p in PRED:
            a = np.array(vals[p], float)
            ci_rows.append(dict(zone=r.zone, age_level=int(r.age_level), target=r.target,
                                predictor=p,
                                dshap_lo=float(np.nanpercentile(a, 2.5)),
                                dshap_hi=float(np.nanpercentile(a, 97.5))))
    pd.DataFrame(ci_rows).to_csv(os.path.join(OUT, f"shap_dshap_ci_{RULE}{tag}.csv"), index=False)

    with open(os.path.join(OUT, f"shap_meta{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(shap=shap.__version__,
                       feature_perturbation="tree_path_dependent",
                       why="每棵树 ~34k 节点/深度 45；interventional 需 ×背景集，实测 segfault/超时",
                       n_explain=N_EXPLAIN, n_boot=N_BOOT, seed=SEED,
                       block_km=BLOCK / 1000, r2_gate=R2_GATE,
                       rule=RULE, runtime_s=round(time.time() - t_all, 1)),
                  f, ensure_ascii=False, indent=2)
    print(f"\ndone in {(time.time()-t_all)/3600:.1f} h")


if __name__ == "__main__":
    main()
