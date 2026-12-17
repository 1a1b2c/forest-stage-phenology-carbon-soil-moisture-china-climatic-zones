# -*- coding: utf-8 -*-
"""S39 — R3-15 §3B / §3C：PZ 共同支撑域重跑 + 地形匹配（Fig. S28）。

R3-15 的四项检验里，§3D（海拔带，s17）与 §3A（范围描述，s15/s32）已完成，
§3F（origin 分层）因 PZ 幼龄端 origin 缺失 84 % 而不可执行（s16）。
本脚本补上剩下的两项：

**B 共同支撑域**
  取 PZ 五个 stage 各自 dem、slope 的 P5–P95，求交集作为共同支撑框；
  框内**逐 stage 重新拟合** RF（与 s03 同参：100 棵树、random_state 42），
  再用 s05 的方式（stratified 500、TreeExplainer tree_path_dependent）
  计算 mean|SHAP| 的组占比。判据：**地形组占比是否仍随 stage 增大**。
  为了能直接对照，**同一脚本里也把全样本的组占比重算一遍**，
  两者用同一套随机种子与超参，差异只来自样本框而不是代码。

**C 地形匹配**
  以 Overmature 为处理组、Young 为对照组（另附 Overmature–Mature 作次对比），
  在 dem、slope、aspect(sin,cos)、Tem_mean、pre_mean 上做 1:1 最近邻匹配
  （标准化欧氏距离、卡钳 0.2 SD、按距离升序贪心、不放回），
  报告匹配前后 SMD 与匹配后的物候/TC 配对差。

注意
----
* 匹配后对数受限于对照组规模（PZ Young 仅 404 像元），**必然 < 500 对**，
  按方案 §3C 的预设，这一项只能作为辅助证据，主证据是 s17 的海拔带分层。
* 这是**观察性**设计：共同支撑与匹配都只压缩分布差异，不构成因果识别，
  正文措辞不能用 "controlling for"。
* `ratio_*` 是 mean|SHAP| 的占比。SHAP 幅度随预测因子方差缩放，
  所以共同支撑压缩地形方差后，地形占比下降**不能**单独解释为生理敏感性下降。
  为此另报一列 `ratio_terrain_per_sd`（mean|SHAP|_terrain / SD_terrain），
  作为方案 §3E 的辅助指标。

输出
----
out/terrain/r315_commonsupport.csv      B 的逐格结果（full / common 两套）
out/terrain/r315_matching.csv           C 的平衡与配对结果
out/figures/FigS27_commonsupport_matching.{png,pdf}
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
TERR = os.path.join(REV_ROOT, "out", "terrain")
FIG = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(TERR, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

RULE = os.environ.get("S39_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
ZONE = os.environ.get("S39_ZONE", "PZ")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
# 2026-11-02：图面统一写 Half-mature / Near-mature；STAGE 仍是 CSV 的 stage 列值，不动。
SLAB = {k: v.replace("HalfMature", "Half-mature").replace("NearMature", "Near-mature")
        for k, v in STAGE.items()}
PRED = ['pre_mean', 'Tem_mean', 'CO2_mean', 'SSR', 'VPD', 'SC_PDSI', 'EDDI',
        'aspect', 'dem', 'slope', 'lon', 'lat']
TARGETS = ['growing', 'greenup', 'dormancy']
TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
GROUPS = {'pre_mean': 'climate', 'Tem_mean': 'climate', 'CO2_mean': 'climate',
          'SSR': 'climate', 'VPD': 'climate', 'SC_PDSI': 'drought',
          'EDDI': 'drought', 'lon': 'geographic', 'lat': 'geographic',
          'aspect': 'terrain', 'dem': 'terrain', 'slope': 'terrain'}
GROUP_ORDER = ["climate", "drought", "terrain", "geographic"]

BLOCK = 50000.0
N_EXPLAIN = 500
SEED = 20261020
MIN_N = 100          # 与 Fig. 5 家族一致的灰显阈值
CALIPER = 0.2        # 标准化距离卡钳（SD 单位）
MATCH_COV = ["dem", "slope", "aspect_sin", "aspect_cos", "Tem_mean", "pre_mean"]
CONTRAST_SHORT = {"Overmature–Young": "OM–Y", "Overmature–Mature": "OM–M"}
# 图里写可读名；Tem_mean 就是正文里的 LST（TRIMS 地表温度），别写成 "temperature"
COV_LABEL = {"dem": "Elevation", "slope": "Slope",
             "aspect_sin": "Aspect (sin)", "aspect_cos": "Aspect (cos)",
             "Tem_mean": "LST", "pre_mean": "Precipitation"}
B_PAIR = 1000

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})


def blocks_of(df):
    _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
    return (np.floor(x / BLOCK).astype(np.int64) * 100003
            + np.floor(y / BLOCK).astype(np.int64))


def stratified_sample(d, n, seed):
    """与 s05 完全相同的按 50 km 块分层抽样。"""
    d = d.assign(_blk=blocks_of(d))
    if len(d) <= n:
        return d
    rng = np.random.RandomState(seed)
    frac = n / len(d)
    picks = []
    for _, g in d.groupby("_blk"):
        m = max(1, int(round(len(g) * frac)))
        picks.append(rng.choice(g.index.values, min(m, len(g)), replace=False))
    idx = np.concatenate(picks)
    if len(idx) > n:
        idx = rng.choice(idx, n, replace=False)
    return d.loc[idx]


def fit_and_explain(sub, tgt, seed):
    """在 sub 上拟合 RF，在它的分层 500 子样本上算 mean|SHAP|。"""
    # shap 只在这里用到；延迟导入以便 base 环境在 S39_SKIP_B=1（复用 B 段 CSV、
    # 只重画图与重算 C 段）时不因缺包而失败。
    import shap
    X = sub[PRED].astype(np.float64).values
    yv = sub[tgt].astype(np.float64).values
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=4)
    rf.fit(X, yv)
    ex = stratified_sample(sub, N_EXPLAIN, seed)
    Xe = ex[PRED].astype(np.float64).values
    sv = np.asarray(shap.TreeExplainer(rf).shap_values(Xe), dtype=np.float64)
    mean_abs = np.abs(sv).mean(0)
    tot = float(mean_abs.sum())
    out = {"n_fit": len(sub), "n_explain": len(Xe), "sum_abs_shap": tot}
    for grp in GROUP_ORDER:
        cols = [j for j, p in enumerate(PRED) if GROUPS[p] == grp]
        out[f"ratio_{grp}"] = float(mean_abs[cols].sum() / tot) if tot > 0 else np.nan
    # 方案 §3E：按单位 SD 的地形贡献（对 SHAP 幅度的方差依赖做粗校正）
    tcols = [j for j, p in enumerate(PRED) if GROUPS[p] == "terrain"]
    sd_mean = np.mean([np.nanstd(Xe[:, j]) for j in tcols])
    out["ratio_terrain_per_sd"] = (float(mean_abs[tcols].sum()) / sd_mean
                                   if sd_mean > 0 else np.nan)
    out["top5"] = "|".join([PRED[j] for j in np.argsort(-mean_abs)[:5]])
    return out


def spatial_r2(sub, tgt):
    """50 km 块 GroupKFold(10) 的空间 R²（与 s03 同协议）。"""
    g = sub.dropna(subset=PRED + [tgt])
    X = g[PRED].astype(np.float64).values
    yv = g[tgt].astype(np.float64).values
    blk = blocks_of(g)
    gkf = GroupKFold(n_splits=min(10, len(np.unique(blk))))
    oof = np.full(len(g), np.nan)
    for tr, te in gkf.split(X, yv, groups=blk):
        m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=4)
        m.fit(X[tr], yv[tr])
        oof[te] = m.predict(X[te])
    ok = ~np.isnan(oof)
    return float(r2_score(yv[ok], oof[ok]))


def smd(a, b):
    sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    return float((np.mean(a) - np.mean(b)) / sd) if sd > 0 else np.nan


def match_1to1(Xt, Xc, caliper):
    """标准化空间里的 1:1 最近邻匹配：按距离升序贪心、不放回。"""
    d, j = cKDTree(Xc).query(Xt, k=1)
    used_c = np.zeros(len(Xc), dtype=bool)
    pairs = []
    for i in np.argsort(d):
        if d[i] > caliper:
            break
        if used_c[j[i]]:
            continue
        used_c[j[i]] = True
        pairs.append((int(i), int(j[i])))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def main():
    t_all = time.time()
    d = pd.read_pickle(os.path.join(PREP, f"{ZONE}.pkl"))
    d = d[d[KEEP]].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d["aspect_sin"] = np.sin(np.deg2rad(d["aspect"]))
    d["aspect_cos"] = np.cos(np.deg2rad(d["aspect"]))
    d = d.dropna(subset=PRED + TARGETS)
    print(f"{ZONE}: n={len(d)}  stage counts="
          f"{d.groupby('age_level').size().to_dict()}", flush=True)

    # ---------------- B：共同支撑框 ----------------
    # 框本身只算分位数，很便宜，始终算（图标题要用）；只有重拟合那部分可跳过。
    # B 段要重拟合 ~30 个 RF（每个还带 10 折空间 CV），单区就要一小时以上，
    # 该段已跑通并落盘，修 C 段时用 S39_SKIP_B=1 直接复用。
    lo_dem = max(d.groupby("age_level")["dem"].quantile(0.05))
    hi_dem = min(d.groupby("age_level")["dem"].quantile(0.95))
    lo_slope = max(d.groupby("age_level")["slope"].quantile(0.05))
    hi_slope = min(d.groupby("age_level")["slope"].quantile(0.95))
    if not (lo_dem < hi_dem and lo_slope < hi_slope):
        raise AssertionError("共同支撑框为空，方案 §3B 不可执行")
    print(f"common support: dem {lo_dem:.0f}–{hi_dem:.0f} m; "
          f"slope {lo_slope:.2f}–{hi_slope:.2f} deg", flush=True)
    in_box = ((d["dem"] >= lo_dem) & (d["dem"] <= hi_dem)
              & (d["slope"] >= lo_slope) & (d["slope"] <= hi_slope))

    b_csv = os.path.join(TERR, f"r315_commonsupport_{RULE}.csv")
    if os.environ.get("S39_SKIP_B") == "1" and os.path.exists(b_csv):
        b = pd.read_csv(b_csv)
        print(f"skip B：复用 {b_csv}（{len(b)} 行）", flush=True)
    else:
        rows = []
        for lvl in sorted(d.age_level.unique()):
            gf = d[d.age_level == lvl]
            gc = gf[in_box.loc[gf.index]]
            if len(gc) < MIN_N:
                print(f"  {STAGE[int(lvl)]}: common-support n={len(gc)} < {MIN_N}，"
                      f"跳过", flush=True)
                continue
            for tgt in TARGETS:
                for scope, sub in (("full", gf), ("common", gc)):
                    if len(sub) < MIN_N:
                        continue
                    r = fit_and_explain(sub, tgt, SEED)
                    r.update(zone=ZONE, age_level=int(lvl), stage=STAGE[int(lvl)],
                             target=tgt, metric=TAG[tgt], scope=scope,
                             n_full=len(gf), n_scope=len(sub),
                             R2_spatial=spatial_r2(sub, tgt),
                             dem_lo=lo_dem, dem_hi=hi_dem,
                             slope_lo=lo_slope, slope_hi=hi_slope)
                    rows.append(r)
                    print(f"  {STAGE[int(lvl)]:11s} {TAG[tgt]:4s} {scope:6s} "
                          f"n={len(sub):6d} terrain={r['ratio_terrain']:.3f} "
                          f"({time.time()-t_all:.0f}s)", flush=True)
        b = pd.DataFrame(rows)
        b.to_csv(b_csv, index=False)

    print("\n=== B：地形组占比（full → common）===")
    w = b.pivot_table(index=["stage", "metric"], columns="scope",
                      values="ratio_terrain")
    w["delta"] = w["common"] - w["full"]
    print(w.round(3).to_string())

    # ---------------- C：地形匹配 ----------------
    mrows, orows = [], []
    for tag, t_lvl, c_lvl in (("Overmature–Young", 5, 1),
                              ("Overmature–Mature", 5, 4)):
        t = d[d.age_level == t_lvl].dropna(subset=MATCH_COV)
        c = d[d.age_level == c_lvl].dropna(subset=MATCH_COV)
        if len(t) < 20 or len(c) < 20:
            print(f"  {tag}: n={len(t)}/{len(c)} 太少，跳过", flush=True)
            continue
        pool = pd.concat([t[MATCH_COV], c[MATCH_COV]])
        mu, sd = pool.mean(), pool.std(ddof=0).replace(0, np.nan)
        Zt_all = (t[MATCH_COV] - mu) / sd
        Zc_all = (c[MATCH_COV] - mu) / sd
        # 处理组与对照组行数本来就不同（如 Overmature 13 494 vs Young 404），
        # 两个有限性掩码不能直接 AND；各自过滤，并把 DataFrame 同步收窄，
        # 这样后面按 pairs 取 t[var] / c[var] 时行号仍然对得上
        ft = np.isfinite(Zt_all.values).all(1)
        fc = np.isfinite(Zc_all.values).all(1)
        t, c = t[ft], c[fc]
        Zt, Zc = Zt_all.values[ft], Zc_all.values[fc]
        pairs = match_1to1(Zt, Zc, CALIPER)
        print(f"  {tag}: 匹配 {len(pairs)} 对（处理 {len(Zt)} / 对照 {len(Zc)}）",
              flush=True)
        for k, cov in enumerate(MATCH_COV):
            mrows.append(dict(contrast=tag, covariate=cov,
                              smd_before=smd(Zt[:, k], Zc[:, k]),
                              smd_after=(smd(Zt[pairs[:, 0], k], Zc[pairs[:, 1], k])
                                         if len(pairs) else np.nan),
                              n_pairs=len(pairs)))
        if len(pairs) < 50:
            print(f"  {tag}: 对数 < 50，配对差不可靠，仍报告但不作图", flush=True)
        rng = np.random.RandomState(SEED)
        for var in ["growing", "greenup", "dormancy", "TC"]:
            vt = t[var].values[pairs[:, 0]]
            vc = c[var].values[pairs[:, 1]]
            diff = vt - vc
            diff = diff[np.isfinite(diff)]
            if len(diff) < 20:
                continue
            bs = np.median(diff[rng.randint(0, len(diff), (B_PAIR, len(diff)))],
                           axis=1)
            orows.append(dict(contrast=tag, var=var, n_pairs=len(diff),
                              median_diff=float(np.median(diff)),
                              ci_lo=float(np.percentile(bs, 2.5)),
                              ci_hi=float(np.percentile(bs, 97.5)),
                              treated_median=float(np.nanmedian(vt)),
                              control_median=float(np.nanmedian(vc))))
    m = pd.DataFrame(mrows)
    o = pd.DataFrame(orows)
    pd.concat([m.assign(kind="balance"), o.assign(kind="outcome")],
              ignore_index=True) \
        .to_csv(os.path.join(TERR, f"r315_matching_{RULE}.csv"), index=False)

    print("\n=== C：匹配平衡（|SMD| 应 < 0.1）===")
    print(m.pivot_table(index="covariate", columns="contrast",
                        values=["smd_before", "smd_after"])
          .round(3).to_string())
    print("\n=== C：匹配后的配对差（处理 − 对照）===")
    print(o[["contrast", "var", "n_pairs", "median_diff", "ci_lo", "ci_hi"]]
          .round(2).to_string(index=False))
    npairs_txt = ", ".join(
        f"{CONTRAST_SHORT.get(k, k)} n = {v}"
        for k, v in (m.groupby("contrast").n_pairs.first().items() if len(m) else []))

    # ---------------- Fig. S28 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.0),
                             gridspec_kw=dict(wspace=0.36, width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    lv = [1, 2, 3, 4, 5]
    for (metric, ls, mk) in (("GSL", "-", "o"), ("SOS", "--", "s"), ("EOS", ":", "^")):
        for scope, col in (("full", "#b5442f"), ("common", "#4a7fb5")):
            s = b[(b.metric == metric) & (b.scope == scope)].set_index("age_level")
            s = s.reindex(lv)
            ax.plot(lv, s["ratio_terrain"], ls=ls, marker=mk, ms=3.2,
                    lw=1.0, color=col,
                    label=f"{metric} · {scope}" if metric == "GSL" else None)
    ax.set_xticks(lv)
    ax.set_xticklabels([SLAB[i] for i in lv], rotation=30, ha="right")
    ax.set_ylabel("Terrain share of mean |SHAP|")
    ax.set_title("(a) Terrain contribution, full vs common support",
                 fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=5.2, frameon=False, ncol=1, loc="upper left")

    ax = axes[1]
    if len(m):
        # 只画对数够的对比：7 对的 |SMD| 必然接近 0，画出来会被误读成"配平了"
        npd = m.groupby("contrast").n_pairs.first().to_dict()
        shown = [tag for tag, v in npd.items() if v >= 50]
        for k, tag in enumerate(shown):
            gg = m[m.contrast == tag]
            off = -0.18 if k == 0 else 0.18
            y = np.arange(len(gg)) + off
            ax.scatter(gg.smd_before, y, s=14, facecolors="none",
                       edgecolors="0.45", label=f"{tag} (before)")
            ax.scatter(gg.smd_after, y, s=14, color="#b5442f",
                       label=f"{tag} (after)")
        drop = [f"{CONTRAST_SHORT.get(t, t)} (n = {v})"
                for t, v in npd.items() if v < 50]
        if drop:
            ax.text(0.03, 0.03, "not plotted: " + ", ".join(drop) + "; < 50 pairs",
                    transform=ax.transAxes, fontsize=4.8, color="0.45")
        ax.axvline(0, color="0.4", lw=0.6)
        for v in (-0.1, 0.1):
            ax.axvline(v, color="0.7", lw=0.6, ls="--")
        ax.set_yticks(range(len(MATCH_COV)))
        ax.set_yticklabels([COV_LABEL.get(c, c) for c in MATCH_COV], fontsize=5.5)
        ax.set_xlabel("Standardised mean difference")
        ax.legend(fontsize=4.8, frameon=False, loc="upper left")
    ax.set_title("(b) Covariate balance before / after matching", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    if len(o):
        keep = o[o["var"].isin(["growing", "greenup", "dormancy"])]
        lab = [f"{CONTRAST_SHORT[r.contrast]}\n{TAG[r.var]} n={r.n_pairs}"
               for r in keep.itertuples()]
        yy = np.arange(len(keep))
        ax.errorbar(keep.median_diff, yy,
                    xerr=[keep.median_diff - keep.ci_lo,
                          keep.ci_hi - keep.median_diff],
                    fmt="o", ms=3.5, lw=0.9, color="#08306b", capsize=1.5)
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_yticks(yy)
        ax.set_yticklabels(lab, fontsize=5.0)
        ax.set_xlabel("Matched difference (days)")
    ax.set_title("(c) Phenology after matching", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    # 2026-10-26（S96）：标题里的 "(R3-15)" 是审稿意见编号，不能出现在图面上
    fig.suptitle(f"{ZONE}: common topographic support and terrain matching",
                 fontsize=8.5, y=0.985)
    # 脚注必须折行：单行长文本会让 bbox_inches="tight" 把画布横向拉宽到三倍
    fig.text(0.01, 0.015,
             f"Common support = intersection of the per-stage P5–P95 ranges of elevation "
             f"({lo_dem:.0f}–{hi_dem:.0f} m) and slope ({lo_slope:.2f}–{hi_slope:.2f}°).\n"
             f"Matching: 1:1 nearest neighbour in standardised elevation, slope, aspect "
             f"(sin/cos), land surface temperature and precipitation;\n"
             f"caliper {CALIPER} SD, greedy without replacement. Dashed lines in (b) are "
             f"|SMD| = 0.1. Retained pairs: {npairs_txt or 'none'}.\n"
             f"Observational design; not a causal estimate.",
             fontsize=5.2, color="0.35", linespacing=1.45)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.30)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS27_commonsupport_matching.{ext}"),
                    bbox_inches="tight")
    print("\nsaved FigS27;  total %.1f min" % ((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()
