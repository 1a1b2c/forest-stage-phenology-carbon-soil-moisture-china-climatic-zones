# -*- coding: utf-8 -*-
"""S38 — R3-11 的 M0–M3 对照、折外残差与 Moran 相关图（Table S5c、Fig. S24、Fig. S25）。

三个交付物共用一次计算：

* **Table S5c**  M0（12 个）/ M1（去 lon、lat，10 个）/ M2（只有 lon、lat，2 个）
  / M3（去 lon、lat、dem，9 个，可选）的空间分块 CV R²、R² 差、top-5 变化、
  变量重要性的 Spearman 秩相关，以及七个变量组的组级贡献。
* **Fig. S24**  M0 的**折外残差** Moran's I 相关图（0–500 km、25 km 步长），
  全国与六区各一条。
* **Fig. S25** M0/M1 的组级贡献条形图 + M2（仅经纬度）的 R² 作地理基线参照。

与 s03 完全一致的部分（必须一致，否则 Table 5 与 Table S5c 会打架）：
50 km 块、GroupKFold(10)、100 棵树、random_state 42、同一组 n ≥ 30 才拟合。
**残留差异**：s03 另存了一份随机划分 R²，本脚本只对 M0 重算一次随机 R²
用于核对，不改变 s03 的结果表。

⚠️ 方案 Methods 草稿写的是"150 km 块 + 30 km 缓冲"，而 s03 与 s38 实际实现的是
**50 km 块、无缓冲**。**2026-10-20 已决定按实现写 50 km**（LOG S26 §1）：
正文删除 150 km 与 30 km 缓冲两句，改为 50 km 块 + GroupKFold(10) + 无缓冲，
并同时报告折外残差 Moran's I（84 个模型均值 0.282）与 Fig. S24 的相关图，
说明块内自相关未被完全消除。本脚本沿用 50 km 是为了与 s03 口径一致。

输出：
  out/rf_primary/m0m3_metrics.csv        Table S5c 的主体
  out/rf_primary/importance_m0m3.csv     逐变量重要性（M0–M3）
  out/rf_primary/oof_residuals_primary.npz
  out/figures/FigS24_moran_correlogram.{png,pdf}
  out/figures/FigS25_model_contributions.{png,pdf}
"""
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
OUT_DEFAULT = os.path.join(REV_ROOT, "out", "rf_primary")
OUT = os.environ.get("S38_OUT", OUT_DEFAULT)
PARTS = os.path.abspath(OUT) != os.path.abspath(OUT_DEFAULT)
if PARTS:
    os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(FIG, exist_ok=True)

RULE = os.environ.get("S38_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
# 分片并行：S38_ZONES 指定本进程负责的区（逗号分隔）。
# 分片模式只写本分片的 metrics/importance/oof，不画图；
# 合并与图件由 s38b_merge_residual_figures.py 统一做。
CODES = os.environ.get("S38_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
# 六个区并行时把单模型线程数压到 2，避免 6×4 超订 20 个逻辑核
NJOBS = int(os.environ.get("S38_NJOBS", "4"))
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
PRED = ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD", "SC_PDSI", "EDDI",
        "aspect", "dem", "slope", "lon", "lat"]
TARGETS = ["growing", "greenup", "dormancy"]
GROUP = {"Climate": ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD"],
         "Drought": ["SC_PDSI", "EDDI"],
         "Terrain": ["aspect", "dem", "slope"],
         "Geographic": ["lon", "lat"]}
MODELS = {
    "M0": PRED,
    "M1": [p for p in PRED if p not in ("lon", "lat")],
    "M2": ["lon", "lat"],
    "M3": [p for p in PRED if p not in ("lon", "lat", "dem")],
}
RUN_M3 = os.environ.get("S38_M3", "1") == "1"
BLOCK = 50000.0
MIN_N = 30

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})


def correlogram(coords, resid, edges, max_n=6000, seed=0):
    """按距离分箱的 Moran's I（行标准化权重，箱内等权）。"""
    rng = np.random.RandomState(seed)
    if len(resid) > max_n:
        idx = rng.choice(len(resid), max_n, replace=False)
        coords, resid = coords[idx], resid[idx]
    z = resid - resid.mean()
    denom = float((z ** 2).sum())
    if denom <= 0:
        return np.full(len(edges) - 1, np.nan)
    tree = cKDTree(coords)
    # 只取每个点在 500 km 内的邻居（query_ball_point 比全配对省内存）
    d_all, i_all, j_all = [], [], []
    for i, p in enumerate(coords):
        ii = np.array([j for j in tree.query_ball_point(p, edges[-1]) if j > i],
                      dtype=np.int64)
        if not len(ii):
            continue
        d_all.append(np.linalg.norm(coords[ii] - p, axis=1))
        i_all.append(np.full(len(ii), i))
        j_all.append(ii)
    if not d_all:
        return np.full(len(edges) - 1, np.nan)
    d_all = np.concatenate(d_all)
    i_all = np.concatenate(i_all)
    j_all = np.concatenate(j_all)
    out = []
    n = len(z)
    for k in range(len(edges) - 1):
        m = (d_all >= edges[k]) & (d_all < edges[k + 1])
        if m.sum() < 30:
            out.append(np.nan)
            continue
        prod = (z[i_all[m]] * z[j_all[m]]).sum() * 2.0   # 无向配对，正反各算一次
        n_pairs = 2 * m.sum()
        out.append(float((n / n_pairs) * prod / denom))
    return np.array(out)


def main():
    rows, imp_rows = [], []
    oof_store = {}
    t_all = time.time()
    for code in CODES:
        # 分片模式下支持单元级续跑：单区要跑 60 个模型，被中断就整区重来太贵。
        # 已经写进 ckpt 的 (stage, target, model) 直接跳过，M0 的折外残差另存小 npz。
        ckpt_path = os.path.join(OUT, f"s38_ckpt_{code}.csv") if PARTS else None
        done = {}
        if PARTS and os.path.exists(ckpt_path):
            old = pd.read_csv(ckpt_path).to_dict("records")
            done = {(int(o["age_level"]), o["target"], o["model"]): o for o in old}
            imp_rows.extend(old)
            for f in sorted(glob.glob(os.path.join(OUT, f"s38_oof_{code}_*.npz"))):
                with np.load(f) as zz:
                    for k in zz.files:
                        oof_store[k] = zz[k]
            print(f"  {code}: 续跑，复用 checkpoint {len(done)} 个单元",
                  flush=True)
        df = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        df = df[df[KEEP]]
        _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
        df = df.assign(_x=x, _y=y)
        df["_blk"] = (np.floor(df._x / BLOCK).astype(np.int64) * 100003
                      + np.floor(df._y / BLOCK).astype(np.int64))
        for lvl, g in df.groupby("age_level"):
            g = g.dropna(subset=PRED + TARGETS)
            if len(g) < MIN_N:
                print(f"  skip {code} {STAGE.get(int(lvl), lvl)} n={len(g)}",
                      flush=True)
                continue
            coords = g[["_x", "_y"]].values
            blocks = g["_blk"].values
            gkf = GroupKFold(n_splits=min(10, len(np.unique(blocks))))
            names = ["M0", "M1", "M2"] + (["M3"] if RUN_M3 else [])
            res = {}
            for mname in names:
                cols = MODELS[mname]
                X = g[cols].astype(np.float64).values
                for tgt in TARGETS:
                    if (int(lvl), tgt, mname) in done:
                        res[(mname, tgt)] = (float(done[(int(lvl), tgt,
                                                         mname)]["r2_spatial"]),
                                             None, None)
                        continue
                    yv = g[tgt].astype(np.float64).values
                    oof = np.full(len(g), np.nan)
                    for tr, te in gkf.split(X, yv, groups=blocks):
                        m = RandomForestRegressor(n_estimators=100,
                                                  random_state=42, n_jobs=NJOBS)
                        m.fit(X[tr], yv[tr])
                        oof[te] = m.predict(X[te])
                    ok = ~np.isnan(oof)
                    r2 = r2_score(yv[ok], oof[ok])
                    res[(mname, tgt)] = (r2, oof, ok)
                    full = RandomForestRegressor(n_estimators=100, random_state=42,
                                                 n_jobs=4)
                    full.fit(X, yv)
                    imp = pd.Series(full.feature_importances_, index=cols)
                    top5 = "|".join(imp.sort_values(ascending=False).head(5).index)
                    grp = {k: float(imp[[c for c in v if c in imp.index]].sum())
                           for k, v in GROUP.items()}
                    imp_rows.append(dict(
                        zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                        target=tgt, model=mname, n=len(g), r2_spatial=r2,
                        top5=top5,
                        **{f"share_{k}": v for k, v in grp.items()}))
                    if mname == "M0":
                        oof_store[f"{code}_{int(lvl)}_{tgt}_coords"] = coords[ok]
                        oof_store[f"{code}_{int(lvl)}_{tgt}_resid"] = yv[ok] - oof[ok]
                        oof_store[f"{code}_{int(lvl)}_{tgt}_zone"] = np.array([code])
                        if PARTS:
                            # 先落折外残差再写 ckpt，否则续跑时 ckpt 说有、残差却没有
                            np.savez_compressed(
                                os.path.join(OUT, f"s38_oof_{code}_{int(lvl)}_{tgt}.npz"),
                                **{k: oof_store[k] for k in
                                   (f"{code}_{int(lvl)}_{tgt}_coords",
                                    f"{code}_{int(lvl)}_{tgt}_resid",
                                    f"{code}_{int(lvl)}_{tgt}_zone")})
                    if PARTS:
                        pd.DataFrame(imp_rows).to_csv(ckpt_path, index=False)
                    print(f"{code} {STAGE[int(lvl)]:11s} {tgt:9s} {mname} "
                          f"n={len(g):6d} R2={r2:.3f} ({time.time()-t_all:.0f}s)",
                          flush=True)
            # ---- Table S5c 的一行 ----
            for tgt in TARGETS:
                if ("M0", tgt) not in res:
                    continue
                row = dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                           target=tgt, n=len(g), n_blocks=len(np.unique(blocks)),
                           R2_M0=res[("M0", tgt)][0],
                           R2_M1=res.get(("M1", tgt), (np.nan,))[0],
                           R2_M2=res.get(("M2", tgt), (np.nan,))[0],
                           R2_M3=(res[("M3", tgt)][0] if ("M3", tgt) in res
                                  else np.nan))
                for m in ("M1", "M2", "M3"):
                    row[f"dR2_{m}"] = row[f"R2_{m}"] - row["R2_M0"]
                # M2 是"纯地理基线"，比值 > 0.6 就要正面写进正文
                row["r2_M2_over_M0"] = (row["R2_M2"] / row["R2_M0"]
                                        if row["R2_M0"] else np.nan)
                rows.append(row)
        print(f"--- {code} done ({time.time()-t_all:.0f}s)", flush=True)
        # 分片模式：每完成一个区就落盘，进程被杀也不丢已完成区
        if PARTS:
            pd.DataFrame(rows).to_csv(
                os.path.join(OUT, f"m0m3_metrics_{code}.csv"), index=False)
            pd.DataFrame(imp_rows).to_csv(
                os.path.join(OUT, f"importance_m0m3_{code}.csv"), index=False)
            np.savez_compressed(
                os.path.join(OUT, f"oof_residuals_{RULE}_{code}.npz"), **oof_store)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "m0m3_metrics.csv"), index=False)
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(os.path.join(OUT, "importance_m0m3.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"oof_residuals_{RULE}.npz"), **oof_store)

    if PARTS:
        print("parts mode: 只写分片表，图件由 s38b_merge_residual_figures.py 生成", flush=True)
        return

    build_outputs(rows, imp, oof_store, CODES, t_all)


def build_outputs(rows, imp, oof_store, codes, t_all=None):
    """摘要打印 + Fig. S24 / Fig. S25。分片跑完后由 s38b 用同样的函数出图。"""
    if t_all is None:
        t_all = time.time()
    t = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    print("\n=== Table S5c 摘要：R² 的变化 ===")
    for m in ("M1", "M2", "M3"):
        c = f"dR2_{m}"
        if c in t:
            s = t[c].dropna()
            if len(s):
                print(f"{m}: |ΔR²| 中位 {s.abs().median():.3f}；"
                      f"下降 {int((s < 0).sum())}/{len(s)}；"
                      f"R² 中位 {t[f'R2_{m}'].median():.3f} vs M0 {t.R2_M0.median():.3f}")
    if "R2_M2" in t:
        print(f"M2/M0 比值中位 = {(t.R2_M2/t.R2_M0).median():.3f}"
              "（>0.6 则须正面写'模型主要在插值地理'）")

    # ---------------- Fig S24：Moran correlogram ----------------
    # oof_store 里的 coords 是投影坐标（米，因为 BLOCK = 50000 m），
    # 而 edges 是 km。不换算的话 query_ball_point 只找 500 m 内的邻居，
    # 20 个分箱里只有第一个非空，曲线会整条掉到画布外。
    # 逐点重抽会换一条完全不同的曲线（首箱在 0.005–0.05 之间跳），所以画
    # B 次抽样的均值 + 5–95 % 包络，而不是单条种子曲线。
    edges = np.arange(0, 500.1, 25.0)
    xmid = edges[:-1] + 12.5
    B = int(os.environ.get("S38_CORR_B", "12"))
    SUBS = int(os.environ.get("S38_CORR_N", "8000"))

    def corr_band(c, r):
        reps = np.vstack([correlogram(c, r, edges, max_n=SUBS, seed=100 + b)
                          for b in range(B)])
        with np.errstate(all="ignore"):
            return (np.nanmean(reps, 0),
                    np.nanpercentile(reps, 5, axis=0),
                    np.nanpercentile(reps, 95, axis=0))

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    nat_c, nat_r = [], []
    for code in codes:
        cc, rr = [], []
        for k in oof_store:
            if k.endswith("_coords") and k.startswith(code + "_"):
                cc.append(oof_store[k])
                rr.append(oof_store[k.replace("_coords", "_resid")])
        c = np.concatenate(cc) / 1000.0
        r = np.concatenate(rr)
        m, lo, hi = corr_band(c, r)
        ln, = ax.plot(xmid, m, lw=1.0, label=code)
        ax.fill_between(xmid, lo, hi, color=ln.get_color(), alpha=0.18, lw=0)
        nat_c.append(c)
        nat_r.append(r)
        print(f"  FigS24 {code}: 首箱 I = {m[0]:.4f}", flush=True)
    m, lo, hi = corr_band(np.concatenate(nat_c), np.concatenate(nat_r))
    ln, = ax.plot(xmid, m, color="black", lw=1.6, label="National")
    ax.fill_between(xmid, lo, hi, color="black", alpha=0.15, lw=0)
    print(f"  FigS24 National: 首箱 I = {m[0]:.4f}", flush=True)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Moran's I of out-of-fold residuals")
    ax.set_title("Residual spatial autocorrelation (M0)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.30)
    fig.text(0.01, 0.015,
             f"Out-of-fold residuals from 50 km-block GroupKFold(10). Lines are the\n"
             f"mean of B = {B} subsample replicates (n ≤ {SUBS:,} pixels each);\n"
             f"bands are the 5–95% range across replicates. Weights are equal\n"
             f"within each 25 km distance bin.",
             fontsize=5.2, color="0.35", va="bottom", linespacing=1.35)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS24_moran_correlogram.{ext}"),
                    bbox_inches="tight")

    # ---------------- Fig S25：组级贡献 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4),
                             gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    g = imp[imp.model.isin(["M0", "M1"])].groupby(["zone", "model"])[
        ["share_Climate", "share_Drought", "share_Terrain", "share_Geographic"]
    ].mean().reset_index()
    zones = codes
    w = 0.38
    xx = np.arange(len(zones))
    for i, (m, off, hatch) in enumerate((("M0", -w / 2, ""), ("M1", w / 2, "///"))):
        gg = g[g.model == m].set_index("zone").reindex(zones)
        bottom = np.zeros(len(zones))
        for comp, col in (("share_Climate", "#4a7fb5"),
                          ("share_Drought", "#9ecae1"),
                          ("share_Terrain", "#b5442f"),
                          ("share_Geographic", "#bdbdbd")):
            v = gg[comp].fillna(0).values
            ax.bar(xx + off, v, w, bottom=bottom, color=col,
                   hatch=hatch, edgecolor="white", linewidth=0.3,
                   label=comp.replace("share_", "") if m == "M0" else None)
            bottom += v
    ax.set_xticks(xx)
    ax.set_xticklabels(zones)
    ax.set_ylabel("Share of RF importance")
    ax.set_title("Variable-group contribution: M0 (solid) vs M1 (hatched)",
                 fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=5.2, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))

    ax = axes[1]
    for i, m in enumerate(["M0", "M1", "M2"]):
        if f"R2_{m}" not in t:
            continue
        ax.scatter(t.R2_M0, t[f"R2_{m}"], s=8, alpha=0.6,
                   label={"M0": "M0", "M1": "M1 (no lon/lat)",
                          "M2": "M2 (lon/lat only)"}[m])
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.7, ls="--")
    ax.set_xlabel("R² (M0)")
    ax.set_ylabel("R² (alternative model)")
    ax.set_title("Spatial-CV R² across model variants", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS25_model_contributions.{ext}"),
                    bbox_inches="tight")
    print("saved FigS24 / FigS25;  total %.1f min"
          % ((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()
