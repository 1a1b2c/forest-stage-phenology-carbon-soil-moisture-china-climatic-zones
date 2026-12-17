# -*- coding: utf-8 -*-
"""S18 — R3-8 §4 方案 A 的两组敏感性（Table S4d）：粗分辨率变量是否在制造伪分辨率。

审稿人 R3-8 的指控
------------------
把 0.5° / 0.1° 的场双线性到 3 km 不会增加信息，只会造出不存在的梯度；
在 RF 里还会造成**伪重复**（一个 0.5° 单元覆盖约 20×20 个 3 km 像元），
使 SHAP/重要性被系统性放大。

四个变体（同一区 × stage × 目标，除采样外一切相同）
--------------------------------------------------
    FULL   12 个预测因子，全部像元                       —— 与 S03 同口径
    SA     **剔除粗于 0.1° 的变量**（CO2_mean、SSR）       —— 方案 S-a
    SB05   12 个预测因子，**每个 0.5° 单元只随机留 1 个像元** —— 方案 S-b（CO2 原生支撑）
    SB01   12 个预测因子，**每个 0.1° 单元只随机留 1 个像元** —— 方案 S-b（0.1° 原生支撑）

为什么 S-b 跑两个尺度：方案只写"每个粗单元"，而粗变量跨 0.1°（VPD/EDDI/SC_PDSI）
与 0.5°（CO2）两档，只按最粗的 0.5° 抽样会把样本砍到个位数。两档都报，
回复信可以说"在 0.1° 与 0.5° 两种原生支撑下排序都稳定（或都不稳定）"。

单元编号用经纬度直接算（0.5° × 0.625°、0.1° × 0.1°），与 CO2/CHM_Drought 的
原生格点一致；格点原点不完全对齐不影响"每单元留一个"的目的。

评价
----
- R² 与 RMSE：随机 80/20（random_state 42）与 **5 折 50 km 块 GroupKFold** 各一套。
- 排序：**排列重要性**（permutation importance, n_repeats=5，在留出集上算），
  比不纯度重要性稳健，也不受变量单位影响。
- 判据（方案 §6 分支）：top-5 集合不变 → 排序稳健；某区首位改变 → 该区改写。

用法
----
    python s18_resampling_test.py            # 四个变体全跑
    S18_VARIANTS=SA,SB01 python s18_resampling_test.py

输出
----
out/rf_primary/r38_sensitivity_metrics.csv
out/rf_primary/r38_sensitivity_importance.csv
out/rf_primary/r38_top5_compare.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = os.environ.get("S18_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
# S18_OUT：整轮约 1 小时，超出单次后台时限会被杀；按区分片跑时各写各的目录，
# 再用 s18b_merge_resampling_parts.py 合并（met/imps/cmp 三个列表每次运行都从空开始，
# 逐区覆盖写，所以绝不能共用一个 OUT）。
OUT = os.environ.get("S18_OUT", os.path.join(REV_ROOT, "out", f"rf_{RULE}"))
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S18_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
VARIANTS = os.environ.get("S18_VARIANTS", "FULL,SA,SB05,SB01").split(",")
NJ = int(os.environ.get("S18_NJOBS", "4"))
SEED = int(os.environ.get("S18_SEED", "42"))
NPERM = int(os.environ.get("S18_NPERM", "5"))
MIN_N = 100
BLOCK = 50000.0
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
TARGETS = ["growing", "greenup", "dormancy"]

PRED = ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD", "SC_PDSI", "EDDI",
        "aspect", "dem", "slope", "lon", "lat"]
# 原生分辨率（度）：只用于 S-a 的"粗于 0.1°"判定，与方案 §2 的表一致
NATIVE_DEG = {"CO2_mean": 0.5, "SSR": 0.25, "VPD": 0.1, "EDDI": 0.1,
              "SC_PDSI": 0.1, "pre_mean": 1 / 111.0, "Tem_mean": 1 / 111.0,
              "aspect": 15 / 3600.0, "dem": 15 / 3600.0, "slope": 15 / 3600.0,
              "lon": 0.027, "lat": 0.027}
COARSE = [p for p in PRED if NATIVE_DEG.get(p, 0) > 0.1]     # CO2_mean, SSR
KEEP_SA = [p for p in PRED if p not in COARSE]


def subsample(d, lon_deg, lat_deg, seed):
    """每个 lon_deg × lat_deg 单元只随机留 1 个像元。"""
    cell = (np.floor((d.lon.values + 180.0) / lon_deg).astype(np.int64) * 100003
            + np.floor((d.lat.values + 90.0) / lat_deg).astype(np.int64))
    d = d.assign(_cell=cell)
    # 先整体打乱再去重，等价于"每单元随机留一个"，比 groupby.apply 快得多
    take = d.sample(frac=1.0, random_state=seed).drop_duplicates(
        subset="_cell", keep="first")
    return take.drop(columns=["_cell"])


def evaluate(X, y, groups, preds):
    """随机 80/20 + 5 折块空间 CV；返回指标与排列重要性。"""
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                      random_state=SEED)
    m = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=NJ)
    m.fit(X[idx_tr], y[idx_tr])
    p_te = m.predict(X[idx_te])
    r2r = r2_score(y[idx_te], p_te)
    rmr = float(np.sqrt(mean_squared_error(y[idx_te], p_te)))

    imp = permutation_importance(m, X[idx_te], y[idx_te], n_repeats=NPERM,
                                 random_state=SEED, n_jobs=NJ)
    perm = dict(zip(preds, imp.importances_mean))

    nb = len(np.unique(groups))
    k = min(5, nb)
    oof = np.full(len(y), np.nan)
    if k >= 2:
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups=groups):
            mm = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=NJ)
            mm.fit(X[tr], y[tr])
            oof[te] = mm.predict(X[te])
    ok = np.isfinite(oof)
    r2s = r2_score(y[ok], oof[ok]) if ok.sum() > 10 else np.nan
    rms = float(np.sqrt(mean_squared_error(y[ok], oof[ok]))) if ok.sum() > 10 else np.nan
    return r2r, rmr, r2s, rms, perm


def main():
    met, imps, cmp_rows = [], [], []
    t0 = time.time()
    for code in CODES:
        df = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        df = df[df[KEEP]].copy()
        _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
        df["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                      + np.floor(y / BLOCK).astype(np.int64))
        print(f"\n{code}: n={len(df)}", flush=True)
        for lvl, g0 in df.groupby("age_level"):
            for tgt in TARGETS:
                base = dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                            target=tgt, rule=RULE)
                tops = {}
                for var in VARIANTS:
                    preds = KEEP_SA if var == "SA" else PRED
                    g = g0.dropna(subset=preds + [tgt])
                    if var == "SB05":
                        g = subsample(g, 0.625, 0.5, SEED)
                    elif var == "SB01":
                        g = subsample(g, 0.1, 0.1, SEED)
                    flag = "grey" if len(g) < MIN_N else ""
                    if len(g) < 30:
                        print(f"   {code} {STAGE[int(lvl)]} {tgt} {var}: n={len(g)} 跳过",
                              flush=True)
                        continue
                    X = g[preds].astype(np.float64).values
                    yv = g[tgt].astype(np.float64).values
                    r2r, rmr, r2s, rms, perm = evaluate(X, yv, g["_blk"].values, preds)
                    met.append(dict(**base, variant=var, n=len(g), n_pred=len(preds),
                                    flag=flag, R2_random=r2r, RMSE_random=rmr,
                                    R2_spatial=r2s, RMSE_spatial=rms))
                    for p, v in perm.items():
                        imps.append(dict(**base, variant=var, predictor=p,
                                         perm_importance=float(v)))
                    order = sorted(perm, key=perm.get, reverse=True)
                    tops[var] = order
                    print(f"   {STAGE[int(lvl)]:11s} {tgt:9s} {var:5s} n={len(g):6d} "
                          f"R2r={r2r:+.3f} R2s={r2s:+.3f} top3={order[:3]}",
                          flush=True)
                # 与 FULL 比 top-5
                if "FULL" in tops:
                    ref = tops["FULL"][:5]
                    for var in VARIANTS:
                        if var == "FULL" or var not in tops:
                            continue
                        cur = tops[var][:5]
                        cmp_rows.append(dict(**base, variant=var,
                                             top1_full=ref[0], top1_var=cur[0],
                                             top1_same=ref[0] == cur[0],
                                             overlap5=len(set(ref) & set(cur[:5])),
                                             top5_full=";".join(ref),
                                             top5_var=";".join(cur)))
        # ---- zone 级合并（stage 池化）----
        # 0.5° 抽样在 stage 内会把 n 砍到几十，模型不可用（TZ 冒烟测试 n=35）；
        # 回复信里"按原生支撑抽样"的检验必须在 zone 级做，n 才够。
        for tgt in TARGETS:
            base = dict(zone=code, stage="ALL", age_level=0, target=tgt, rule=RULE)
            tops = {}
            for var in VARIANTS:
                preds = KEEP_SA if var == "SA" else PRED
                g = df.dropna(subset=preds + [tgt])
                if var == "SB05":
                    g = subsample(g, 0.625, 0.5, SEED)
                elif var == "SB01":
                    g = subsample(g, 0.1, 0.1, SEED)
                if len(g) < 30:
                    continue
                X = g[preds].astype(np.float64).values
                yv = g[tgt].astype(np.float64).values
                r2r, rmr, r2s, rms, perm = evaluate(X, yv, g["_blk"].values, preds)
                met.append(dict(**base, variant=var, n=len(g), n_pred=len(preds),
                                flag="pooled", R2_random=r2r, RMSE_random=rmr,
                                R2_spatial=r2s, RMSE_spatial=rms))
                for p, v in perm.items():
                    imps.append(dict(**base, variant=var, predictor=p,
                                     perm_importance=float(v)))
                order = sorted(perm, key=perm.get, reverse=True)
                tops[var] = order
                print(f"   ALL         {tgt:9s} {var:5s} n={len(g):6d} "
                      f"R2r={r2r:+.3f} R2s={r2s:+.3f} top3={order[:3]}", flush=True)
            if "FULL" in tops:
                ref = tops["FULL"][:5]
                for var in VARIANTS:
                    if var == "FULL" or var not in tops:
                        continue
                    cur = tops[var][:5]
                    cmp_rows.append(dict(**base, variant=var, top1_full=ref[0],
                                         top1_var=cur[0], top1_same=ref[0] == cur[0],
                                         overlap5=len(set(ref) & set(cur)),
                                         top5_full=";".join(ref),
                                         top5_var=";".join(cur)))

        pd.DataFrame(met).to_csv(os.path.join(OUT, "r38_sensitivity_metrics.csv"), index=False)
        pd.DataFrame(imps).to_csv(os.path.join(OUT, "r38_sensitivity_importance.csv"), index=False)
        pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT, "r38_top5_compare.csv"), index=False)
        print(f"   [{code} 完成, {(time.time()-t0)/60:.1f} min]", flush=True)

    met = pd.DataFrame(met)
    cmp = pd.DataFrame(cmp_rows)
    print("\n== 与 FULL 的 top-5 重叠 ==")
    if len(cmp):
        summ = (cmp.groupby("variant")
                .agg(groups=("overlap5", "size"),
                     top1_same=("top1_same", "sum"),
                     mean_overlap5=("overlap5", "mean"),
                     full5=("overlap5", lambda s: int((s == 5).sum()))))
        print(summ.to_string())
    print("\n== R² 变化 ==")
    piv = met.pivot_table(index=["zone", "stage", "target"], columns="variant",
                          values="R2_spatial")
    if len(piv.columns) > 1:
        print(piv.describe().to_string())
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
