# -*- coding: utf-8 -*-
"""S45 — 重出正文 Fig. 4（SHAP 气泡矩阵，6 区 × stage × 12 因子 × 3 指标）。

口径
----
* **全部 84 个已拟合模型都上色**（`out/shap/shap_table_primary.csv` 的 63 个
  ＋ `out/shap_failed/` 由 s55 补算的 21 个）。R²_spatial 只是**可靠性标注**，
  不当作入选阈值，因此不对图面做任何实心/空心之分。
  剩余 6 个组合（CTZ、TZ 的 young）样本不足未拟合，图中无对应行。
* **气泡大小** = `ratio_<var>`（该单元内 mean |SHAP| 的占比，12 因子和为 1）。
* **气泡颜色** = mean signed SHAP（天），需从 `shap_*.npz` 的 `shap` 矩阵
  `shap.mean(axis=0)` 现算；CSV 里的 `dshap_*` 是 Q90−Q10 的差，不是均值。
* 颜色固定在 −1…+1 d（与设计稿一致）；全 84 × 12 = 1008 个气泡值中有 38 个
  （3.8 %）超出该范围并被截断，图注须写明。

因子的显示顺序与列名映射见 DISPLAY / PICK；npz 列序是 s05 的 PRED 列表。

输出：out/figures/Fig4_shap_bubbles.{png,pdf}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out")
FIG = os.path.join(OUT, "figures")

ZONES = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]
# 2026-11-02：5 档改名 Overmature（正文/SI 统一口径）。只影响坐标轴与图例文字，
# 不参与任何查表或缓存键。定稿图 出图/fig4.jpg 已是 Overmature。
STAGE_LAB = {1: "Young", 2: "Half-mature", 3: "Near-mature",
             4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
# npz 的列序 = s05 的 PRED
PRED = ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD", "SC_PDSI", "EDDI",
        "aspect", "dem", "slope", "lon", "lat"]
# 图的列序与显示名（12 列）
PICK = ["Tem_mean", "pre_mean", "CO2_mean", "SSR", "VPD", "EDDI", "SC_PDSI",
        "lon", "lat", "dem", "slope", "aspect"]
DISPLAY = ["Temp", "Pre", "CO₂", "SSR", "VPD", "EDDI", "SC_PDSI",
           "Lon", "Lat", "Altitude", "Slope", "Aspect"]

CMAP = LinearSegmentedColormap.from_list(
    "shap_div", ["#8c0d2f", "#e8563f", "#f7b267", "#fee9a0",
                 "#f4f7c8", "#b8dda0", "#66c2a5", "#3a9ab0", "#2b6ca3"])
VMAX = 1.0
S_PER_UNIT = 2200.0      # 气泡面积（pt²） = ratio × S_PER_UNIT
GAP = 2.0                # 三个指标组之间的列间隔

plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6})


def collect():
    """返回 {(zone, stage, target): (ratios[12], signed[12], passed)}。

    63 个单元来自 out/shap/，21 个来自 out/shap_failed/（s55 补算）。
    两批都取 npz 里的 mean signed SHAP 上色——R² 只作可靠性标注，不参与取舍。
    """
    cells = {}
    for sub, table, passed in (("shap", "shap_table_primary.csv", True),
                               ("shap_failed", "shap_table_failed.csv", False)):
        tab = pd.read_csv(os.path.join(OUT, sub, table))
        for _, r in tab.iterrows():
            z, lv, tg = r["zone"], int(r["age_level"]), r["target"]
            ratios = np.array([r[f"ratio_{p}"] for p in PRED], float)
            with np.load(os.path.join(OUT, sub, f"shap_{z}_{lv}_{tg}.npz")) as nz:
                signed = nz["shap"].mean(axis=0)
            assert np.all(np.isfinite(signed)) and len(signed) == 12
            cells[(z, lv, tg)] = (ratios, signed, passed)
    return cells


def draw_zone(ax, z, cells, lvls):
    """在 ax 上画一个区（a–f 之一）的 SHAP 气泡矩阵行。

    内容与 2026-10-22 版逐字一致；只是从 `main()` 里取出，便于逐区单独出图。
    """
    nr = len(lvls)
    xmax = 3 * 12 + 2 * GAP
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, nr)
    ax.set_xticks([])
    ax.set_yticks([nr - i - 0.5 for i in range(nr)])
    ax.set_yticklabels([STAGE_LAB[v] for v in lvls], fontsize=7.5)
    ax.tick_params(axis="y", length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("0.62")
        s.set_linewidth(0.7)

    # 网格
    for g in range(3):
        for j in range(13):
            ax.axvline(g * (12 + GAP) + j, color="0.90", lw=0.5, zorder=0)
    for r in range(nr + 1):
        ax.axhline(r, color="0.90", lw=0.5, zorder=0)

    # 气泡
    for i, lv in enumerate(lvls):
        yc = nr - i - 0.5
        for gi, (tg, _) in enumerate(TARGETS):
            key = (z, lv, tg)
            if key not in cells:
                continue
            ratios, signed, _ = cells[key]
            for j, p in enumerate(PICK):
                k = PRED.index(p)
                x = gi * (12 + GAP) + j + 0.5
                # 2026-10-26（LOG S91）：R² 不再作阈值，84 个模型一律上色
                ax.scatter(x, yc, s=ratios[k] * S_PER_UNIT,
                           c=[np.clip(signed[k], -VMAX, VMAX)],
                           cmap=CMAP, vmin=-VMAX, vmax=VMAX,
                           edgecolors="0.45", linewidths=0.25, zorder=3)


def main():
    cells = collect()
    n_ok = sum(1 for v in cells.values() if v[2])
    n_bad = len(cells) - n_ok
    # 两批都要画：63（out/shap）+ 21（out/shap_failed），合计 84
    assert (n_ok, n_bad) == (63, 21), f"应为 63 + 21 共 84 个模型，实际 {n_ok}+{n_bad}"

    # 每个区保留哪些 stage（有至少一个单元）
    rows_of = {}
    for z in ZONES:
        lv = sorted({k[1] for k in cells if k[0] == z}, reverse=True)
        rows_of[z] = lv
    print("每个区保留的 stage：",
          {z: [STAGE_LAB[v] for v in rows_of[z]] for z in ZONES})

    heights = [len(rows_of[z]) for z in ZONES]
    fig = plt.figure(figsize=(13.6, 10.8))
    # 左侧留 0.13 专门给"a: CTZ" + stage 标签两列，否则两者会叠在一起
    gs = fig.add_gridspec(len(ZONES), 1, height_ratios=heights,
                          hspace=0.13, left=0.130, right=0.985,
                          top=0.945, bottom=0.175)

    xticks = []
    for g in range(3):
        for j in range(12):
            xticks.append(g * (12 + GAP) + j + 0.5)
    xmax = 3 * 12 + 2 * GAP

    top_ax = None
    last_ax = None
    for bi, z in enumerate(ZONES):
        ax = fig.add_subplot(gs[bi])
        draw_zone(ax, z, cells, rows_of[z])

        bb = ax.get_position()
        fig.text(0.013, (bb.y0 + bb.y1) / 2, f"{'abcdef'[bi]}: {z}",
                 ha="left", va="center", fontsize=9, fontweight="bold")
        if bi == 0:
            top_ax = ax
        if bi == len(ZONES) - 1:
            last_ax = ax

    # 顶部三个指标名
    for gi, (_, name) in enumerate(TARGETS):
        x = (gi * (12 + GAP) + 6) / xmax
        top_ax.text(x, 1.045, name, transform=top_ax.transAxes,
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    # 底部刻度与分组括号
    last_ax.set_xticks(xticks)
    last_ax.set_xticklabels(DISPLAY * 3, rotation=45, ha="right", fontsize=6.6)
    # 分组括号画在 figure 坐标里：若用 axes 坐标会压在 45° 刻度文字上
    bb = last_ax.get_position()
    y_br, y_tx = 0.112, 0.096
    # 三个因子组（与 ratio_climate / ratio_geographic / ratio_terrain 一致）。
    # 每个指标块内列序相同，故括号在三个块下各画一遍，文字只写在第一块下。
    GROUPS = [(0, 6, "Climate (7)"),
              (7, 8, "Geo-position (2)"),
              (9, 11, "Terrain (3)")]
    for j0, j1, lab in GROUPS:
        for g in range(len(TARGETS)):
            off = g * (12 + GAP)
            x0 = bb.x0 + (off + j0 + 0.25) / xmax * bb.width
            x1 = bb.x0 + (off + j1 + 0.75) / xmax * bb.width
            fig.add_artist(Line2D([x0, x1], [y_br, y_br],
                                  transform=fig.transFigure,
                                  color="0.35", lw=0.8))
        xm = bb.x0 + (j0 + j1 + 1) / 2 / xmax * bb.width
        fig.text(xm, y_tx, lab, ha="center", va="top",
                 fontsize=7, color="0.35")

    # 色标
    cax = fig.add_axes([0.30, 0.040, 0.40, 0.013])
    sm = plt.cm.ScalarMappable(cmap=CMAP,
                               norm=plt.Normalize(-VMAX, VMAX))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      format=matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.set_ticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.5)
    cax.set_xlabel("Mean signed SHAP (days)", fontsize=8, labelpad=3)

    # 尺寸图例
    lax = fig.add_axes([0.735, 0.020, 0.235, 0.055])
    lax.set_xlim(0, 1); lax.set_ylim(0, 1); lax.axis("off")
    lax.text(0.5, 0.95, "Mean |SHAP| (impact ratio)", ha="center",
             va="top", fontsize=8)
    for i, v in enumerate([0.05, 0.10, 0.20, 0.40]):
        xx = 0.12 + i * 0.25
        lax.scatter(xx, 0.38, s=v * S_PER_UNIT, c="0.75",
                    edgecolors="0.45", linewidths=0.25)
        lax.text(xx, 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    # 2026-10-26（LOG S91）：删掉 R² 实心/空心图例 —— 84 个模型全部上色后，
    # 图面不再编码 R²，逐模型 R² 只在 Fig. 6b 与图注中给出。

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"Fig4_shap_bubbles.{ext}"), dpi=300,
                    bbox_inches="tight")
    print("saved Fig4_shap_bubbles.png/pdf")

    # 打印每组占比，便于正文核对（84 口径，与图面一致）
    tab = pd.concat([pd.read_csv(os.path.join(OUT, "shap", "shap_table_primary.csv")),
                     pd.read_csv(os.path.join(OUT, "shap_failed", "shap_table_failed.csv"))],
                    ignore_index=True)
    print("\n各组占比（均值，84 模型）：")
    print(tab.groupby("zone")[["ratio_climate", "ratio_geographic",
                               "ratio_terrain"]].mean().round(3).to_string())
    print("\n首因子：")
    for z in ZONES:
        for tg, name in TARGETS:
            s = tab[(tab.zone == z) & (tab.target == tg)]
            if not len(s):
                print(f"  {z} {name}: 无单元"); continue
            tops = []
            for _, row in s.iterrows():
                p = PRED[int(np.argmax([row[f"ratio_{q}"] for q in PRED]))]
                tops.append(f"{row.stage}:{p}({row['ratio_'+p]*100:.0f}%)")
            print(f"  {z} {name}: " + " | ".join(tops))


if __name__ == "__main__":
    main()
