# -*- coding: utf-8 -*-
"""S55 — 为 21 个未过 R2_spatial >= 0.45 门槛的模型补算 SHAP（Fig. 4 用）。

为什么要补算
------------
s05 只对通过门槛的 63 个模型算 SHAP。用户要求 Fig. 4 把失败的 21 个也画出来
并加说明。这 21 个模型都已拟合并保存在 `out/rf_primary/models/`，只是没进
s05 的 gated 子集，因此可以按完全相同的抽样与解释口径补算。

口径与 s05 完全一致（不可改动，否则与通过组不可比）
--------------------------------------------------
* 特征顺序 PRED、`keep_frac` 筛选、50 km 块分层抽样、SEED=20261020、n_explain=500。
* `feature_perturbation = tree_path_dependent`（s05 同一选择）。

输出目录与 s05 分开
------------------
`out/shap_failed/`。**不能写进 out/shap/**：s54_absshap_bootstrap_ci.py、Fig. 4/5
等多处脚本用 `glob("out/shap/*.npz")` 或断言 63 个单元，混入会使下游口径失守。

产物
----
out/shap_failed/shap_<CODE>_<lvl>_<tgt>.npz   逐像元 SHAP / X / y / blk
out/shap_failed/shap_table_failed.csv         与 shap_table_primary.csv 同列
out/shap_failed/shap_meta_failed.json         参数记录
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index  # noqa: E402

RF = os.path.join(REV_ROOT, "out", "rf_primary")
MODELS = os.path.join(RF, "models")
OUT = os.path.join(REV_ROOT, "out", "shap_failed")
os.makedirs(OUT, exist_ok=True)

PRED = ['pre_mean', 'Tem_mean', 'CO2_mean', 'SSR', 'VPD', 'SC_PDSI', 'EDDI',
        'aspect', 'dem', 'slope', 'lon', 'lat']
GROUPS = {'pre_mean': 'climate', 'Tem_mean': 'climate', 'CO2_mean': 'climate',
          'SSR': 'climate', 'VPD': 'climate', 'SC_PDSI': 'climate', 'EDDI': 'climate',
          'lon': 'geographic', 'lat': 'geographic',
          'aspect': 'terrain', 'dem': 'terrain', 'slope': 'terrain'}
TARGETS = ['growing', 'greenup', 'dormancy']
KEEP = "keep_frac"
N_EXPLAIN = 500
SEED = 20261020
BLOCK = 50000.0
R2_GATE = 0.45


def stratified_sample(d, n, seed):
    """与 s05 逐行一致，勿改。"""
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
    lo, hi = np.percentile(x_v, 100 - q), np.percentile(x_v, q)
    a = shap_v[x_v <= lo]
    b = shap_v[x_v >= hi]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(b.mean() - a.mean())


def run_zone(args):
    zone, rows = args
    d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{zone}.pkl"))
    d = d[d[KEEP]]
    out = []
    for r in rows:
        lvl, tgt = int(r["age_level"]), r["target"]
        key = f"{zone}_{lvl}_{tgt}"
        t0 = time.time()
        g = d[d.age_level == lvl].dropna(subset=PRED + TARGETS)
        if len(g) < 60:
            print(f"  skip {key} n={len(g)}", flush=True)
            continue
        sub, _ = stratified_sample(g, N_EXPLAIN, SEED)
        X = sub[PRED].astype(np.float64).values
        yv = sub[tgt].astype(np.float64).values
        _, xc, yc, _, _ = tile_index(sub["lon"].values, sub["lat"].values)
        blk = (np.floor(xc / BLOCK).astype(np.int64) * 100003
               + np.floor(yc / BLOCK).astype(np.int64))
        model = joblib.load(os.path.join(MODELS, f"{key}.joblib"))
        sv = np.asarray(shap.TreeExplainer(model).shap_values(X), dtype=np.float64)
        np.savez_compressed(os.path.join(OUT, f"shap_{key}.npz"),
                            shap=sv, X=X, y=yv, blk=blk)

        mean_abs = np.abs(sv).mean(0)
        tot = mean_abs.sum()
        res = dict(zone=zone, age_level=lvl, stage=r["stage"], target=tgt,
                   n_full=int(r["n"]), n_explain=len(X),
                   R2_spatial=float(r["R2_spatial"]), Moran_I=float(r["Moran_I"]),
                   sum_abs_shap=float(tot))
        for grp in ("climate", "geographic", "terrain"):
            cols = [j for j, p in enumerate(PRED) if GROUPS[p] == grp]
            res[f"ratio_{grp}"] = float(mean_abs[cols].sum() / tot) if tot > 0 else np.nan
        ranks = pd.Series(-mean_abs).rank().values
        for j, p in enumerate(PRED):
            sv_j = sv[:, j]
            res[f"abs_{p}"] = float(mean_abs[j])
            res[f"ratio_{p}"] = float(mean_abs[j] / tot) if tot > 0 else np.nan
            res[f"dshap_{p}"] = dq(sv_j, X[:, j])
            res[f"rho_{p}"] = float(spearmanr(X[:, j], sv_j).correlation)
            res[f"rank_{p}"] = float(ranks[j])
        res["top5"] = "|".join([PRED[j] for j in np.argsort(-mean_abs)[:5]])
        out.append(res)
        print(f"  {key:22s} n={len(X):4d} R2={res['R2_spatial']:+.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    m = pd.read_csv(os.path.join(RF, "rf_metrics.csv"))
    failed = m[(m.R2_spatial < R2_GATE) & (~m.grey)]
    assert len(failed) == 21, len(failed)
    jobs = [(z, [r for _, r in failed[failed.zone == z].iterrows()])
            for z in failed.zone.unique()]

    t0 = time.time()
    with Pool(min(3, len(jobs))) as pool:
        chunks = pool.map(run_zone, jobs)
    rows = [r for ch in chunks for r in ch]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "shap_table_failed.csv"),
                              index=False)
    with open(os.path.join(OUT, "shap_meta_failed.json"), "w", encoding="utf-8") as f:
        json.dump(dict(shap=shap.__version__,
                       feature_perturbation="tree_path_dependent",
                       n_explain=N_EXPLAIN, seed=SEED, block_km=BLOCK / 1000,
                       r2_gate=R2_GATE, rule="primary",
                       n_models=len(rows), runtime_s=round(time.time() - t0, 1)),
                  f, ensure_ascii=False, indent=2)
    print(f"\nwrote {len(rows)} models in {(time.time()-t0)/60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
