# -*- coding: utf-8 -*-
"""S60 — 重出正文 Fig. 3a–i：版式照两张旧图，只换数据。

**版式来源（用户 2026-10-25 指定）**
    a–c  `出图/物候/悬浮柱状图2/悬浮柱状图横向（边框加宽）.png`
         源码 `中国气候区-林龄/林龄绘图/浮动柱状图（整体）.py`
         —— 3 个指标面板，x = 六个气候带；每带一根 mean ± 1 SD 浮动柱
         （区内配色、黑边、alpha 0.7），品红折线连均值。
    d–i  `出图/物候/悬浮柱状图1/total.png`
         源码 `中国气候区-林龄/林龄绘图/浮动柱状图.py`
         —— 2 行 × 3 列，每区一格；x = 五个林龄阶段，三指标各一根浮动柱
         （GSL 蓝 / SOS 绿 / EOS 黄，横向错开 0.22、宽 0.20），
         林龄背景色带、春分（80）与秋分（266）虚线、y = Day of Year。
    拼版几何（3 行 × 3 列，height_ratios 0.85/1/1）照
    `林龄绘图/Fig3_重绘.py`，即现行 `Fig3_revised.png` 的版式。

**唯一改动：数据来源**
    原代码读 `数据2.0/excel/ALL_正态拟合2 .csv`（质检链之前的拟合）。本脚本改读
    `out/prep/<zone>.pkl` 中 `keep_frac` 为真的像元（Σn = 376 104），
    与正文 §3.2 和 Table S1b 同源。

**口径**
    GSL      = dormancy − greenup + 186      （= EOS − SOS）
    SOS(DOY) = greenup + 80                  （相对春分的天数 + 春分 DOY）
    EOS(DOY) = dormancy + 266                （相对秋分的天数 + 秋分 DOY）
    a–c：区内全部 keep_frac 像元的 mean ± 1 SD（像素级，与正文 L221 的
         160.5 / 182.7 / 164.5 / 195.4 / 250.2 / 254.2 d 同一口径）
    d–i：每个 age_level 的像元 mean ± 1 SD
    误差条是像元间离散度，不是置信区间。

**与旧代码的两处有意偏离（均为数据所迫，见 LOG S85）**
    1. 纵轴 50–390（旧代码固定 50–350）：新样本 TZ near-mature 的 EOS
       mean + 1 SD = 383.9 d，350 会切掉误差棒；y 刻度仍标到 350。
    2. a–c 用像素级 mean/SD，不用旧代码的"5 个年龄组均值/标准差的等权平均"：
       旧 CSV 只有组级摘要，只能那样算；等权平均在 CTZ 给 157.4 d，而正文
       写的是 160.5 d。像素级才与正文一致。

**另注**：`total.png` 里 EOS ≈ dormancy + 219、秋分虚线也画在 219（早期偏移），
归档源码 `浮动柱状图.py` 已改为 +266。本脚本按 +266 出图。

输出：out/figures/Fig3_phenology.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out")
PREP = os.path.join(OUT, "prep")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# 区序与旧图一致：CTZ, PZ, MTZ, WTZ, STZ, TZ
ORDER = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]
AGE_LAB = {1: "Young", 2: "Half-mature", 3: "Near-mature",
           4: "Mature", 5: "Overmature"}
# 旧图配色（浮动柱状图（整体）.py）
BAR_COLORS = ["#287271", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"]
# 旧图配色（浮动柱状图.py）
AGE_BG = {1: "#d9f0c5", 2: "#aad089", 3: "#7dbd5f", 4: "#4c9c32", 5: "#2b6d16"}
STAGE_COLORS = {"growing": "#4893c6", "greenup": "#006400", "dormancy": "#d9b800"}
# 引出线颜色（浮动柱状图（整体）.py）
LINE_C = "#B31761"
# s56 单图导出沿用这些别名
C_GSL, C_SOS, C_EOS = (STAGE_COLORS["growing"], STAGE_COLORS["greenup"],
                       STAGE_COLORS["dormancy"])

V_EQUINOX = 80.0
A_EQUINOX = 266.0
Y_LO, Y_HI = 50.0, 390.0

# a–c 的纵轴名：与旧图逐字一致（无单位后缀）
ZOOM_YLAB = {"GSL": "GSL",
             "greenup": "SOS - Vernal Equinox",
             "dormancy": "EOS - Autumnal Equinox"}
STAGE_COL = {"GSL": "GSL", "greenup": "greenup", "dormancy": "dormancy"}


def load():
    """返回 {zone: DataFrame}，只含主分析样本 `keep_frac`。"""
    d = {}
    for z in ORDER:
        p = pd.read_pickle(os.path.join(PREP, "%s.pkl" % z))
        p = p.loc[p.keep_frac].copy()
        p["GSL"] = p.dormancy - p.greenup + 186.0
        p["SOS"] = p.greenup + 80.0
        p["EOS"] = p.dormancy + 266.0
        d[z] = p
    return d


def panel_zoom(ax, data, key):
    """a–c 之一：每区一根 mean ± 1 SD 浮动柱 + 折线连均值（旧图口径）。"""
    col = STAGE_COL[key]
    means = np.array([data[z][col].mean() for z in ORDER])
    sds = np.array([data[z][col].std(ddof=0) for z in ORDER])
    xs = np.arange(len(ORDER))

    ax.bar(xs, 2.0 * sds, bottom=means - sds, width=0.75,
           color=BAR_COLORS, edgecolor="black", linewidth=0.7,
           alpha=0.75, zorder=2)
    ax.plot(xs, means, color=LINE_C, marker="o", markersize=5.0,
            linestyle="-", linewidth=1.6, zorder=3)

    ax.set_xticks(xs)
    ax.set_xticklabels(ORDER)
    ax.set_ylabel(ZOOM_YLAB[key])
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    lo, hi = (means - sds).min(), (means + sds).max()
    pad = 0.10 * (hi - lo)                    # 旧代码：上下各留 10%
    ax.set_ylim(lo - pad, hi + pad)


def panel_stage(ax, df, zone, tag=""):
    """d–i 之一：区内五个林龄阶段的 GSL / SOS / EOS（±1 SD）。"""
    ages = sorted(df.age_level.unique())
    for a in ages:                            # 林龄背景色带（旧图 axvspan）
        ax.axvspan(a - 0.5, a + 0.5, color=AGE_BG[int(a)], alpha=0.16, zorder=0)

    # 旧图从左到右：SOS（绿）、GSL（蓝）、EOS（黄）
    for stage, off in (("greenup", -0.22), ("growing", 0.0), ("dormancy", 0.22)):
        m, s = [], []
        for lv in ages:
            v = df.loc[df.age_level == lv, stage].to_numpy(dtype=float)
            m.append(np.nanmean(v) if len(v) else np.nan)
            s.append(np.nanstd(v) if len(v) else np.nan)
        m, s = np.array(m), np.array(s)
        if stage == "greenup":
            m = m + V_EQUINOX
        elif stage == "dormancy":
            m = m + A_EQUINOX

        ax.bar(np.array(ages, dtype=float) + off, 2.0 * s, bottom=m - s,
               width=0.20, color=STAGE_COLORS[stage], alpha=0.75,
               edgecolor="none", zorder=2)
        ax.plot(np.array(ages, dtype=float) + off, m, marker="s",
                markersize=3.6, color=STAGE_COLORS[stage], linewidth=1.3,
                zorder=3)

    ax.axhline(V_EQUINOX, color=STAGE_COLORS["greenup"], linestyle="--",
               linewidth=1.0, alpha=0.8, zorder=1)
    ax.axhline(A_EQUINOX, color=STAGE_COLORS["dormancy"], linestyle="--",
               linewidth=1.0, alpha=0.8, zorder=1)

    ax.set_xlim(min(ages) - 0.5, max(ages) + 0.5)
    ax.set_xticks(ages)
    ax.set_xticklabels([AGE_LAB[int(a)] for a in ages], rotation=20)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_yticks([50, 100, 150, 200, 250, 300, 350])
    ax.set_ylabel("Day of Year")
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    if tag:
        ax.set_title("%s  %s" % (tag, zone), loc="left", fontweight="bold",
                     pad=6)


def main():
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.labelsize": 15,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.titlesize": 15,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    data = load()
    fig = plt.figure(figsize=(15.0, 14.0))
    # 上、下两块各用一个 GridSpec：a–c 的 x 刻度是横排短标签，d–i 的是 20° 斜排，
    # 两个行间距不能共用一个 hspace，否则上块下方会空出一大条。
    gs_top = fig.add_gridspec(1, 3, left=0.055, right=0.985,
                              top=0.965, bottom=0.745, wspace=0.34)
    gs_bot = fig.add_gridspec(2, 3, left=0.055, right=0.985,
                              top=0.655, bottom=0.105,
                              hspace=0.42, wspace=0.34)

    # ---- a–c：分区 mean ± 1 SD ----
    for i, key in enumerate(("GSL", "greenup", "dormancy")):
        ax = fig.add_subplot(gs_top[0, i])
        panel_zoom(ax, data, key)
        ax.text(-0.14, 1.05, "abc"[i], transform=ax.transAxes, fontsize=17,
                fontweight="bold", va="bottom", ha="left")

    # ---- d–i：区内五个林龄阶段 ----
    for i, z in enumerate(ORDER):
        ax = fig.add_subplot(gs_bot[i // 3, i % 3])
        panel_stage(ax, data[z], z, "defghi"[i])

    # ---- 图例 ----
    handles = [
        Patch(facecolor=STAGE_COLORS["growing"], alpha=0.85, label="GSL"),
        Patch(facecolor=STAGE_COLORS["greenup"], alpha=0.85, label="SOS"),
        Patch(facecolor=STAGE_COLORS["dormancy"], alpha=0.85, label="EOS"),
        Line2D([0], [0], color=STAGE_COLORS["greenup"], linestyle="--",
               linewidth=1.4, label="Vernal Equinox (DOY 80)"),
        Line2D([0], [0], color=STAGE_COLORS["dormancy"], linestyle="--",
               linewidth=1.4, label="Autumnal Equinox (DOY 266)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=13,
               frameon=False, bbox_to_anchor=(0.5, 0.012),
               handlelength=2.0, columnspacing=1.8)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, "Fig3_phenology.%s" % ext),
                    dpi=400, facecolor="white")
    plt.close(fig)
    print("saved Fig3_phenology.png/pdf")

    # ---- 打印图中每个数，便于与正文逐句核对 ----
    print("\n(a–c) zone mean ± 1 SD (pixel-level, ddof=0):")
    for key, col in (("GSL", "GSL"), ("SOS - Vernal Equinox", "greenup"),
                     ("EOS - Autumnal Equinox", "dormancy")):
        print("  %s" % key)
        for z in ORDER:
            v = data[z][col]
            print("    %-4s %8.2f ± %6.2f" % (z, v.mean(), v.std(ddof=0)))

    print("\n(d–i) stage means (d):")
    for z in ORDER:
        g = data[z].groupby("age_level")[["GSL", "SOS", "EOS"]].agg(["mean", "std"])
        print("  %s" % z)
        print(g.round(2).to_string())
        hi = (g[("EOS", "mean")] + g[("EOS", "std")]).max()
        print("    max EOS mean+1SD = %.1f d (ylim top %.0f)" % (hi, Y_HI))


if __name__ == "__main__":
    main()
