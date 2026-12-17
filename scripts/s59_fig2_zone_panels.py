# -*- coding: utf-8 -*-
"""S59 — Fig. 2b–g 单区分图：版式与原 B–G 图逐项对齐，只换数据。

**版式（照 `拟合分布/` 现存的六张旧 PNG，2026-10-24 用户确认）**
    - 每区一张，3 行 × 1 列，画布 2072 × 4380 px（10.36 × 21.9 in @ 200 dpi）
    - Arial；刻度标签 **52 pt**（旧图 40 pt，用户要求放大）；曲线 linewidth = 4
    - 颜色 `['#d9f0c5', '#aad089', '#7dbd5f', '#4c9c32', '#2b6d16']`（浅→深）
    - **不画**纵轴标题、横轴标题、区标题、图例、任何标注（旧图里都没有）
    - 面板位置：left 0.1880 / right 0.9433 / top 0.99304 / bottom 0.09031 /
      hspace 0.3937，与旧图的面板框位置逐像素一致
    - 横轴范围：该面板指标观测值的 **0.1–99.9 百分位**区间，五个年龄组共用这
      一条横轴，每条曲线都从头画到尾、两端自然收敛；matplotlib 默认 5% 边距
    - 轴框线宽 2.88 pt、刻度线 8 px 宽 17 px 长（旧图实测；默认 0.8/3.5 太细）
    - 纵轴范围：不设，走默认 autoscale

**唯一改动：数据来源**
    原代码读 `数据2.0/excel/<区>_正态拟合2.csv`——质检链之前的拟合，与全篇
    数据3.0（n = 376 104）不同源。本脚本改读 `out/prep/<zone>.pkl` 中
    `keep_frac` 为真的像元，调用 `s52_fig2_height_curves.fit_stage_curves` 现场拟合
    （K = 1–3 按 AIC，full 协方差，kmeans 初始化，random_state = 0）。

    颜色按 age_level 取（1 最浅 … 5 最深）。原代码按 groupby 序号取色，Young
    缺失时整条色阶会前移一格；这里固定按阶段取色。

输出（`out/figures/`）：
    Fig2_b_CTZ.{png,pdf}  Fig2_c_PZ  Fig2_d_MTZ
    Fig2_e_WTZ            Fig2_f_STZ  Fig2_g_TZ
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

import s52_fig2_height_curves as m52

OUT = os.path.join(REV_ROOT, "out")
PREP = os.path.join(OUT, "prep")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# ---- 与原 `拟合分布/代码.txt` 相同的全局设置 ----
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.labelsize"] = 40
plt.rcParams["legend.fontsize"] = 40
TICK_FS = 52                     # 刻度数字：旧图实测约 40 pt，用户要求 52 pt
plt.rcParams["xtick.labelsize"] = TICK_FS
plt.rcParams["ytick.labelsize"] = TICK_FS
# 旧图实测线宽（200 dpi 下量得）：轴脊 8 px = 2.88 pt，刻度线 8 px 宽 × 17 px 长
# （默认 0.8 pt / 3.5 pt 明显偏细，直接对比时框线粗细一眼可见）
plt.rcParams["axes.linewidth"] = 2.88
plt.rcParams["xtick.major.width"] = 2.88
plt.rcParams["ytick.major.width"] = 2.88
plt.rcParams["xtick.major.size"] = 6.1
plt.rcParams["ytick.major.size"] = 6.1

colors = ["#d9f0c5", "#aad089", "#7dbd5f", "#4c9c32", "#2b6d16"]

stages = ["growing", "greenup", "dormancy"]

# 旧图写轴名，现存六张 PNG 里没有；按用户要求保持不画。
x_labels = {
    "growing": "GSL",
    "greenup": "SOS-Vernal Equinox",
    "dormancy": "EOS-Autumnal Equinox",
}

FIG_W, FIG_H = 10.36, 21.9      # @200 dpi = 2072 × 4380 px，与旧图同像素
DPI = 200

ZONE_TITLE = {
    "CTZ": "Cold Temperate Zone",
    "PZ":  "Plateau Zone",
    "MTZ": "Mid-Temperate Zone",
    "WTZ": "Warm Temperate Zone",
    "STZ": "Subtropical Zone",
    "TZ":  "Tropical Zone",
}


def draw_zone(zone, letter):
    p = pd.read_pickle(os.path.join(PREP, "%s.pkl" % zone))
    p = p.loc[p.keep_frac]

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(FIG_W, FIG_H))
    # 六张旧图实测（取轴脊中心线）：左 389.5/2072、右 1954.5/2072，
    # 面板行中心 y=29.5 / 1073.5 / 1484.5 / 2528.5 / 2939.5 / 3983.5
    # → 面板高 1044 px、间隔 411 px（hspace = 411/1044）
    #
    fig.subplots_adjust(left=0.1880, right=0.9433, top=0.99304, bottom=0.09031,
                        hspace=0.3937)

    for i, stage in enumerate(stages):
        ax = axes[i]
        params, _ = m52.fit_stage_curves(p, stage)

        if not any(params.values()):
            ax.set_xticks([]); ax.set_yticks([])
            continue

        # 横轴 = 该指标观测值的 0.1–99.9 百分位区间（旧图口径；见文件头说明）。
        # 五个 stage 共用这一条横轴，每条曲线都从头画到尾，两端自然收敛、
        # 不出现逐条曲线的硬截断。
        vals = p[stage].dropna().to_numpy()
        x = np.linspace(np.percentile(vals, 0.1), np.percentile(vals, 99.9), 1000)

        for lvl in (1, 2, 3, 4, 5):
            comps = params[lvl]
            if comps is None:
                continue
            y_total = np.zeros_like(x)
            for m, s, w in comps:
                y_total += w * norm.pdf(x, loc=m, scale=s)
            ax.plot(x, y_total, linewidth=4, color=colors[lvl - 1],
                    label=m52.STAGE_LAB[lvl])

        # 旧图无轴名、无区标题、无图例；如需要可取消下面三行注释
        # ax.set_xlabel(x_labels[stage], fontsize=40)
        # ax.set_ylabel("Probability Density", fontsize=40)
        # ax.legend(loc='upper left', fontsize=25)

    # fig.suptitle("(%s) %s" % (letter, ZONE_TITLE[zone]), fontsize=40,
    #              ha="left", x=0.02, y=0.95)

    paths = []
    for ext in ("png", "pdf"):
        path = os.path.join(FIG, "Fig2_%s_%s.%s" % (letter, zone, ext))
        fig.savefig(path, facecolor="white", dpi=DPI)
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    for (zone, _), letter in zip(m52.ZONES, m52.LETTERS):
        for path in draw_zone(zone, letter):
            print("saved", path)


if __name__ == "__main__":
    main()
