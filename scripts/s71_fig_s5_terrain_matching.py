# -*- coding: utf-8 -*-
"""S71 — 合并 Fig. S5：五面板单图（a 海拔 / b 坡度 / c 地形贡献 / d 匹配平衡 / e 匹配后物候）。

原 Fig. S5a（s32：两面板小提琴图）与 Fig. S5b（s39：三面板共同支撑 + 地形匹配）
合并为一张 Fig. S5，面板字母与 SI 题注（Fig. S5a–e）一一对应。

**只重画，不重算**，数据全部读自 s32 / s39 的落盘结果：
  out/prep/PZ.pkl                           小提琴图（QA 主口径 keep_frac，同 s32）
  out/terrain/r315_commonsupport_primary.csv c 面板（s39 §B 落盘）
  out/terrain/r315_matching_primary.csv      d、e 面板（s39 §C 落盘）

图面相对原两页只动版式，不动数值：
  * 去掉两个 "PLATEAU ZONE (PZ)" 面板标题与整页 suptitle，题注已交代 PZ；
  * 去掉整页脚注（共同支撑定义、匹配流程已逐字写进题注，图内不再重复）；
  * 面板字母统一为 a–e；c–e 保留原短标题，去掉其中的 "(a)(b)(c)" 前缀；
  * c 面板图例补全：原图只标了 GSL 的 full / common 两条，SOS 与 EOS 的线型
    在图上没有说明，而题注写的是 "line style encodes the metric"，故改为
    2 列 6 项（颜色 = 样本框，线型/标记 = 指标）。

输出
----
out/figures/FigS5_terrain_matching.{png,pdf}                   整图（600 dpi）
out/figures/panels_SI_S1-S5/FigS5/S5_{a..e}_*.{png,pdf}        子图（300 dpi / 矢量）
out/figures/panels_SI_S1-S5/FigS5/_composite_S5.png            整图副本（与整页同源）
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

PREP = os.path.join(REV_ROOT, "out", "prep")
TERR = os.path.join(REV_ROOT, "out", "terrain")
FIG = os.path.join(REV_ROOT, "out", "figures")
KIT = os.path.join(FIG, "panels_si_S1-S5", "FigS5")
os.makedirs(KIT, exist_ok=True)

STAGES = ["Young", "HalfMature", "NearMature", "Mature", "Overmature"]
SLAB = [s.replace("HalfMature", "Half-mature").replace("NearMature", "Near-mature")
        for s in STAGES]
COLORS = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08306b"]

SCOPE_COL = {"full": "#b5442f", "common": "#4a7fb5"}
METRIC_STYLE = {"GSL": ("-", "o"), "SOS": ("--", "s"), "EOS": (":", "^")}
TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
CONTRAST_SHORT = {"Overmature–Young": "OM–Y", "Overmature–Mature": "OM–M"}
MATCH_COV = ["dem", "slope", "aspect_sin", "aspect_cos", "Tem_mean", "pre_mean"]
COV_LABEL = {"dem": "Elevation", "slope": "Slope",
             "aspect_sin": "Aspect sin", "aspect_cos": "Aspect cos",
             "Tem_mean": "LST", "pre_mean": "Precip."}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})

LETTERS = dict(fontsize=11, fontweight="bold", va="bottom", ha="left")


def _no_top_right(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2)


def violins(ax, d, var, lab, unit):
    data, ns = [], []
    for lvl in sorted(d.age_level.unique()):
        s = d.loc[d.age_level == lvl, var].dropna()
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        data.append(s.clip(lo, hi).values)
        ns.append(len(s))
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for pc, c in zip(parts["bodies"], COLORS):
        pc.set_facecolor(c)
        pc.set_alpha(0.85)
        pc.set_edgecolor("0.3")
        pc.set_linewidth(0.5)
    for i, vals in enumerate(data, start=1):
        med = np.median(vals)
        ax.plot([i - 0.22, i + 0.22], [med, med], color="black", lw=1.4)
    ax.set_xticks(range(1, len(STAGES) + 1))
    ax.set_xticklabels([f"{s}\n(n={n:,})" for s, n in zip(SLAB, ns)],
                       fontsize=6.2, rotation=25, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel(f"{lab} ({unit})")
    _no_top_right(ax)


def main():
    # ---------------------------------------------------------------- 数据
    d = pd.read_pickle(os.path.join(PREP, "PZ.pkl"))
    d = d[d["keep_frac"]]
    b = pd.read_csv(os.path.join(TERR, "r315_commonsupport_primary.csv"))
    mt = pd.read_csv(os.path.join(TERR, "r315_matching_primary.csv"))
    m = mt[mt.kind == "balance"].copy()
    o = mt[mt.kind == "outcome"].copy()

    lo_dem, hi_dem = b.dem_lo.iloc[0], b.dem_hi.iloc[0]
    lo_slope, hi_slope = b.slope_lo.iloc[0], b.slope_hi.iloc[0]

    # ---------------------------------------------------------------- 版式
    fig = plt.figure(figsize=(10.2, 6.5))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.84], hspace=0.44,
                           left=0.075, right=0.985, top=0.965, bottom=0.085)
    # 下排三格各占上排两格宽度的 2/3：n 列等宽网格里，
    #   a_top = T / (2 + w_top)，a_bot = T / (3 + 2 w_bot)，
    # 要 a_bot / a_top = 2/3 即 3 + 2 w_bot = 1.5 (2 + w_top)，故 w_bot = 0.75 w_top。
    # 这样上下两排总宽相同，子图拼起来左边、右边和中缝都能对上。
    W_TOP, W_BOT = 0.30, 0.225
    top = gs0[0].subgridspec(1, 2, wspace=W_TOP)
    bot = gs0[1].subgridspec(1, 3, wspace=W_BOT)
    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(bot[0, 0])
    ax_d = fig.add_subplot(bot[0, 1])
    ax_e = fig.add_subplot(bot[0, 2])

    # ------------------------------------------------- a、b：地形分布小提琴
    violins(ax_a, d, "dem", "Elevation", "m")
    violins(ax_b, d, "slope", "Slope", "°")

    # ------------------------------------------------- c：地形组占比
    lv = [1, 2, 3, 4, 5]
    for metric in ("GSL", "SOS", "EOS"):
        ls, mk = METRIC_STYLE[metric]
        for scope in ("full", "common"):
            s = b[(b.metric == metric) & (b.scope == scope)].set_index("age_level")
            s = s.reindex(lv)
            ax_c.plot(lv, s["ratio_terrain"], ls=ls, marker=mk, ms=3.2,
                      lw=1.0, color=SCOPE_COL[scope])
    ax_c.set_xticks(lv)
    ax_c.set_xticklabels([SLAB[i - 1] for i in lv], rotation=0, ha="center", fontsize=6.0)
    ax_c.set_ylabel("Terrain share of mean |SHAP|")
    ax_c.set_title("Terrain contribution, full vs common support", fontsize=7.8)
    ax_c.set_ylim(0.125, 0.55)
    _no_top_right(ax_c)
    ax_c.legend(handles=[
        Line2D([], [], color=SCOPE_COL["full"], lw=1.0, label="Full sample"),
        Line2D([], [], color=SCOPE_COL["full"], lw=1.0, ls="--", marker="s", ms=3,
               label="SOS · full"),
        Line2D([], [], color=SCOPE_COL["full"], lw=1.0, ls=":", marker="^", ms=3,
               label="EOS · full"),
        Line2D([], [], color=SCOPE_COL["common"], lw=1.0, label="Common support"),
        Line2D([], [], color=SCOPE_COL["common"], lw=1.0, ls="--", marker="s", ms=3,
               label="SOS · common"),
        Line2D([], [], color=SCOPE_COL["common"], lw=1.0, ls=":", marker="^", ms=3,
               label="EOS · common"),
    ], fontsize=5.9, frameon=False, ncol=2, loc="upper left",
        handlelength=1.8, columnspacing=0.8, borderaxespad=0.15, labelspacing=0.35)

    # ------------------------------------------------- d：协变量平衡
    if len(m):
        npd = m.groupby("contrast").n_pairs.first().to_dict()
        shown = [tag for tag, v in npd.items() if v >= 50]
        for k, tag in enumerate(shown):
            gg = m[m.contrast == tag]
            off = -0.18 if k == 0 else 0.18
            y = np.arange(len(gg)) + off
            ax_d.scatter(gg.smd_before, y, s=14, facecolors="none",
                         edgecolors="0.45", label="Before matching")
            ax_d.scatter(gg.smd_after, y, s=14, color="#b5442f",
                         label="After matching")
        drop = [f"{CONTRAST_SHORT.get(t, t)} (n = {v})"
                for t, v in npd.items() if v < 50]
        if drop:
            ax_d.text(0.03, 0.03, "not shown: " + ", ".join(drop),
                      transform=ax_d.transAxes, fontsize=5.4, color="0.45")
        ax_d.axvline(0, color="0.4", lw=0.6)
        for v in (-0.1, 0.1):
            ax_d.axvline(v, color="0.7", lw=0.6, ls="--")
        ax_d.set_yticks(range(len(MATCH_COV)))
        ax_d.set_yticklabels([COV_LABEL.get(c, c) for c in MATCH_COV], fontsize=6.2)
        ax_d.set_xlabel("Standardised mean difference")
        ax_d.legend(fontsize=5.6, frameon=False, loc="upper left")
    ax_d.set_title("Covariate balance before / after matching", fontsize=7.8)
    _no_top_right(ax_d)

    # ------------------------------------------------- e：匹配后物候差
    if len(o):
        keep = o[o["var"].isin(["growing", "greenup", "dormancy"])]
        lab = [f"{CONTRAST_SHORT[r.contrast]}\n{TAG[r.var]} n={r.n_pairs}"
               for r in keep.itertuples()]
        yy = np.arange(len(keep))
        ax_e.errorbar(keep.median_diff, yy,
                      xerr=[keep.median_diff - keep.ci_lo,
                            keep.ci_hi - keep.median_diff],
                      fmt="o", ms=3.5, lw=0.9, color="#08306b", capsize=1.5)
        ax_e.axvline(0, color="0.4", lw=0.6)
        ax_e.set_yticks(yy)
        ax_e.set_yticklabels(lab, fontsize=5.9)
        ax_e.set_xlabel("Matched difference (days)")
    ax_e.set_title("Phenology after matching", fontsize=7.8)
    _no_top_right(ax_e)

    # ------------------------------------------------- 面板字母
    # a、b 没有面板标题，字母压在轴框左上；c–e 有标题，字母上移到标题之上，
    # 否则会和居中的标题撞在一起。
    for ax, letter, dy, dx in ((ax_a, "a", 1.035, -0.10), (ax_b, "b", 1.035, -0.10),
                               (ax_c, "c", 1.13, -0.17), (ax_d, "d", 1.13, -0.17),
                               (ax_e, "e", 1.13, -0.17)):
        ax.text(dx, dy, letter, transform=ax.transAxes, **LETTERS)

    # ------------------------------------------------- 版式自检
    wa, wc = ax_a.get_position().width, ax_c.get_position().width
    ga = fig.axes[0].get_position()
    print("panel width: a %.4f, c %.4f, c/a %.4f (target 0.6667)" % (wa, wc, wc / wa))
    print("row span: top %.4f, bottom %.4f"
          % (ax_b.get_position().x1 - ga.x0,
             ax_e.get_position().x1 - ax_c.get_position().x0))

    # ------------------------------------------------- 输出
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS5_terrain_matching.{ext}"),
                    bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(KIT, "_composite_S5.png"),
                bbox_inches="tight", pad_inches=0.02, dpi=600)

    ren = fig.canvas.get_renderer()
    panels = ((ax_a, "S5_a_elevation"), (ax_b, "S5_b_slope"),
              (ax_c, "S5_c_terrain-contribution"),
              (ax_d, "S5_d_covariate-balance"),
              (ax_e, "S5_e_phenology-after-matching"))
    # 子图裁切两点注意。
    #  1) bbox_inches 传 Bbox 对象时 savefig 不认 pad_inches，边距得自己加，
    #     否则 c 面板的 "Overmature" 正好压在裁切边上（看着像被切掉）；
    #  2) 矩形裁切会把邻格画进这一格的字一起带上——c 的右边界在 3.586 in
    #     （它自己 "Overmature" 的右沿），而 d 的 "Aspect sin/cos" 左沿在
    #     3.52/3.54 in，于是每张 c 图右侧都多出两个 "A"。裁切时先把其余
    #     面板藏掉，只留目标面板再裁。
    for ax, stem in panels:
        bb = (ax.get_tightbbox(ren).transformed(fig.dpi_scale_trans.inverted())
              .padded(0.12))
        others = [o for o in fig.axes if o is not ax]
        for o in others:
            o.set_visible(False)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(KIT, f"{stem}.{ext}"),
                        bbox_inches=bb, dpi=300)
        for o in others:
            o.set_visible(True)

    print("saved FigS5_terrain_matching.{png,pdf} + 5 panels")
    print(f"common support: dem {lo_dem:.0f}-{hi_dem:.0f} m; "
          f"slope {lo_slope:.2f}-{hi_slope:.2f} deg")
    print("stage n:", d.groupby("age_level").size().to_dict())


if __name__ == "__main__":
    main()
