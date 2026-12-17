# -*- coding: utf-8 -*-
"""S46 — 重出正文 Fig. 5（6 区 × 5 面板的 TC–SSM 图）。

面板结构（与旧图一致，未改版式）
--------------------------------
    1  TC 与 SSM 随 stage 的变化（中位数）
    2  各 stage 的 TC–SSM 曲线（LOWESS，95 % 块 bootstrap 带）
    3  GSL 三类别（short / normal / long）的 TC–SSM 曲线
    4  SOS 三类别（early / normal / late）
    5  EOS 三类别（early / normal / late）

口径（与 s06 / s07 / s12 完全一致）
----------------------------------
* TC = `SOC_tC/ha + AGBC + BGBC`；样本 `keep_frac`；`TC` 有效且 `soil_humid > 0`。
* LOWESS `frac = 0.6`，statsmodels 默认 `it = 3`；每格按 50 km 块分层上限 5,000 点。
* 共同 SSM 范围 = 同一比较组内各曲线 [p2, p98] 的交集；面板 3–5 的三条曲线共用
  该范围，面板 2 的三组（五个 stage）共用该范围。
* 块 bootstrap B = 200（50 km 块内像元整体带入），带 = 2.5–97.5 百分位。
* n < 100 灰显、不解释（R2-13）。面板 3–5 只画「该区 H 最大且 n ≥ 500 的非灰 stage」，
  六区均为 Overmature（打印核对）。

数据来源
--------
* 面板 2 直接读 `out/fig5/fig5_curves_<zone>_primary.npz`（s06）。
* 面板 3–5 本脚本现拟合，存 `out/fig5/fig5_cat_curves_<zone>_primary.npz`。
* 面板 1 由 pkl 现算。

输出：out/figures/Fig5_tc_ssm.{png,pdf}
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
F5 = os.path.join(REV_ROOT, "out", "fig5")
FIG = os.path.join(REV_ROOT, "out", "figures")

CODES = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]
# 2026-11-02：5 档改名 Overmature（正文/SI 统一口径）。纯显示，不参与查表。
STAGE = {1: "Young", 2: "Half-mature", 3: "Near-mature", 4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CATLAB = {"growing": ("short", "normal", "long"),
          "greenup": ("early", "normal", "late"),
          "dormancy": ("early", "normal", "late")}
CS = {1: "#a6cee3", 2: "#1f78b4", 3: "#b2df8a", 4: "#e31a1c", 5: "#6a3d9a"}
CC = {1: "#d73027", 2: "#9e9e9e", 3: "#4575b4"}
FRAC, CAP, B, SEED, BLOCK, MIN_N, GRID = 0.6, 5000, 200, 20261020, 50000.0, 100, 200

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})


def assign_cat(v, k=1.0):
    m, s = v.mean(), v.std(ddof=1)
    return np.where(v < m - k * s, 1, np.where(v > m + k * s, 3, 2))


def fit_curve(x, y, grid):
    s = lowess(y, x, frac=FRAC, return_sorted=True)
    return np.interp(grid, s[:, 0], s[:, 1])


def hsp(grid, yc):
    return (float(np.trapz(yc, grid) / (grid[-1] - grid[0])),
            float(np.mean(np.gradient(yc, grid))),
            float(grid[int(np.argmax(yc))]))


def common_range(groups):
    lo, hi = -np.inf, np.inf
    for g in groups:
        if len(g) < 3:
            continue
        q = g["soil_humid"].quantile([0.02, 0.98]).values
        lo, hi = max(lo, q[0]), min(hi, q[1])
    return lo, hi


def cap_sample(g, rng):
    if len(g) <= CAP:
        return g
    frac = CAP / len(g)
    idx = []
    for _, gg in g.groupby("_blk"):
        m = max(1, int(round(len(gg) * frac)))
        idx.append(rng.choice(gg.index.values, min(m, len(gg)), replace=False))
    idx = np.concatenate(idx)
    if len(idx) > CAP:
        idx = rng.choice(idx, CAP, replace=False)
    return g.loc[idx]


def boot_band(g, grid, rng):
    """返回 (拟合曲线, bootstrap 曲线矩阵)。与 s07 的 analyse 同算法。"""
    s = cap_sample(g, rng)
    xv, yv = s["soil_humid"].values, s["TC"].values
    yc = fit_curve(xv, yv, grid)
    blk = s["_blk"].values
    ub = np.unique(blk)
    pos = {b: np.where(blk == b)[0] for b in ub}
    out = []
    for _ in range(B):
        pick = rng.choice(ub, len(ub), replace=True)
        ii = np.concatenate([pos[b] for b in pick])
        if len(ii) < 20:
            continue
        out.append(fit_curve(xv[ii], yv[ii], grid))
    return yc, (np.array(out) if out else None)


def load_zone(code):
    d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
    d = d.loc[d.keep_frac].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d = d[d["TC"].notna() & (d["soil_humid"] > 0) & (d["TC"] > 0)]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def pick_stage(code, hsp_tab):
    s = hsp_tab[(hsp_tab.zone == code) & (~hsp_tab.grey) & (hsp_tab.n >= 500)]
    return int(s.loc[s.H.idxmax(), "age_level"])


def cat_curves(code, d, lvl, hsp_tab):
    """面板 3–5 的曲线：返回 {tag: dict(grid, lo, hi, y{1,2,3}, boot{1,2,3}, n{1,2,3})}"""
    rng = np.random.RandomState(SEED)
    g0 = d[d.age_level == lvl]
    res = {}
    for tgt, tag in TARGETS:
        g = g0[np.isfinite(g0[tgt])].copy()
        g["cat"] = assign_cat(g[tgt].values)
        groups = [g[g.cat == c] for c in (1, 2, 3)]
        lo, hi = common_range(groups)
        grid = np.linspace(lo, hi, GRID)
        out = dict(grid=grid, lo=lo, hi=hi)
        for c, gc in zip((1, 2, 3), groups):
            out[f"n{c}"] = len(gc)
            if len(gc) < 10 or gc["soil_humid"].nunique() < 10:
                continue
            yc, bc = boot_band(gc, grid, rng)
            out[f"y{c}"] = yc
            out[f"boot{c}"] = bc
            h, s, p = hsp(grid, yc)
            out[f"hsp{c}"] = np.array([h, s, p])
        res[tag] = out
        np.savez(os.path.join(F5, f"fig5_cat_curves_{code}_primary.npz"),
                 **{f"{t}_{k}": v for t, dd in res.items() for k, v in dd.items()})
    return res


def draw_p1(ax, d, right_label=False):
    st = [l for l in sorted(d.age_level.unique()) if (d.age_level == l).sum() >= 5]
    med = [d.loc[d.age_level == l, "TC"].median() for l in st]
    ssm = [d.loc[d.age_level == l, "soil_humid"].median() for l in st]
    ns = [int((d.age_level == l).sum()) for l in st]
    xs = np.arange(len(st))
    for i, l in enumerate(st):
        grey = ns[i] < MIN_N
        ax.bar(xs[i], med[i], width=0.62,
               color="0.7" if grey else CS[l],
               edgecolor="0.45" if grey else "white", lw=0.5,
               hatch="///" if grey else None)
    ax.set_ylabel("TC (Mg C ha$^{-1}$)")
    ax.set_ylim(0, max(med) * 1.28)
    ax.set_xticks(xs)
    ax.set_xticklabels([STAGE[l] for l in st], rotation=30, ha="right", fontsize=6.5)
    ax2 = ax.twinx()
    ax2.plot(xs, ssm, "o-", color="#333333", ms=3, lw=0.9)
    if right_label:
        ax2.set_ylabel("SSM (m$^3$ m$^{-3}$)", fontsize=7, labelpad=1)
    lo, hi = min(ssm), max(ssm)
    pad = max(0.008, (hi - lo) * 0.35)
    ax2.set_ylim(lo - pad, hi + pad)
    ax2.tick_params(labelsize=6.5)
    ax.tick_params(labelsize=6.5)


def draw_curves(ax, grid, curves, colors, xlabel=True, ylabel=True, grey=None):
    for k, d in curves.items():
        y, b = d["y"], d.get("boot")
        g = grey is not None and grey.get(k, False)
        if b is not None and len(b):
            lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
            ax.fill_between(grid, lo, hi, color=colors[k], alpha=0.14, lw=0)
        ax.plot(grid, y, color="0.6" if g else colors[k],
                ls=":" if g else "-", lw=1.1)
    ax.set_xlabel("SSM (m$^3$ m$^{-3}$)" if xlabel else "", fontsize=7)
    ax.set_ylabel("TC (Mg C ha$^{-1}$)" if ylabel else "", fontsize=7)
    ax.tick_params(labelsize=6.5)


def draw_p2(ax, code, tab):
    """列 2：各 stage 的 TC–SSM 曲线（读 s06 的 npz）。"""
    z = np.load(os.path.join(F5, f"fig5_curves_{code}_primary.npz"))
    grid = z["grid"]
    cs, grey = {}, {}
    for l in sorted(tab.loc[tab.zone == code, "age_level"].astype(int)):
        if f"y_{l}" not in z.files:
            continue
        cs[l] = {"y": z[f"y_{l}"], "boot": z[f"boot_{l}"]}
        row = tab[(tab.zone == code) & (tab.age_level == l)].iloc[0]
        grey[l] = bool(row.grey)
    draw_curves(ax, grid, cs, CS, grey=grey)


def draw_cat(ax, o, j):
    """列 3–5：一个物候类别面板（o = cat_curves 的 [tag] 结果）。"""
    curves = {c: {"y": o[f"y{c}"], "boot": o.get(f"boot{c}")}
              for c in (1, 2, 3) if f"y{c}" in o}
    g = {c: o[f"n{c}"] < MIN_N for c in (1, 2, 3)}
    draw_curves(ax, o["grid"], curves, CC, xlabel=True,
                ylabel=(j == 0), grey=g)


def main():
    tab = pd.read_csv(os.path.join(F5, "fig5_hsp_primary.csv"))
    fig = plt.figure(figsize=(17.0, 17.6))
    gs = fig.add_gridspec(6, 5, hspace=0.30, wspace=0.46,
                          left=0.078, right=0.985, top=0.945, bottom=0.075)
    # 顶行列标题必须用显式列表：面板 1 的 twinx 会插进 fig.axes，按下标取会错位
    top_axes = []

    for r, code in enumerate(CODES):
        t0 = time.time()
        d = load_zone(code)
        lvl = pick_stage(code, tab)
        print(f"{code}: selected stage = {STAGE[lvl]}", flush=True)

        ax = fig.add_subplot(gs[r, 0]); draw_p1(ax, d, right_label=(r == 0))
        if r == 0:
            top_axes.append(ax)

        # 面板 2
        ax = fig.add_subplot(gs[r, 1])
        if r == 0:
            top_axes.append(ax)
        draw_p2(ax, code, tab)

        # 面板 3–5
        res = cat_curves(code, d, lvl, tab)
        for j, (tgt, tag) in enumerate(TARGETS):
            ax = fig.add_subplot(gs[r, 2 + j])
            if r == 0:
                top_axes.append(ax)
            draw_cat(ax, res[tag], j)

        bb = ax.get_position()
        # 行标 + 选中 stage
        fig.text(0.004, (bb.y0 + bb.y1) / 2,
                 f"{'abcdef'[r]}  {code}", ha="left", va="center",
                 fontsize=9, fontweight="bold")
        fig.text(0.004, (bb.y0 + bb.y1) / 2 - 0.018,
                 f"({STAGE[lvl]})", ha="left", va="center",
                 fontsize=6.8, color="0.35")
        print(f"  done in {time.time() - t0:.0f}s", flush=True)

    # 顶部列标题
    heads = ["1  TC and SSM by stage", "2  TC–SSM by stage",
             "3  GSL groups", "4  SOS groups", "5  EOS groups"]
    for j, h in enumerate(heads):
        bb = top_axes[j].get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.955, h, ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold")

    # 图例：stage
    hs = [Line2D([], [], color=CS[l], lw=1.4, label=STAGE[l]) for l in range(1, 6)]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.035, 0.005),
               ncol=5, frameon=False, fontsize=7.5, title="Forest stage",
               title_fontsize=7.5)
    # 图例：类别
    hc = [Line2D([], [], color=CC[c], lw=1.4, label=lab)
          for c, lab in zip((1, 2, 3), ("low / early", "normal", "high / late"))]
    hc.append(Line2D([], [], color="0.6", ls=":", lw=1.1, label="n < 100 (not interpreted)"))
    fig.legend(handles=hc, loc="lower right", bbox_to_anchor=(0.985, 0.005),
               ncol=4, frameon=False, fontsize=7.5,
               title="Phenological class (panels 3–5)", title_fontsize=7.5)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"Fig5_tc_ssm.{ext}"), dpi=300,
                    bbox_inches="tight")
    print("saved Fig5_tc_ssm.png/pdf")


if __name__ == "__main__":
    main()
