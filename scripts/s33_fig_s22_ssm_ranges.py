# -*- coding: utf-8 -*-
"""S33 — Fig. S22：共同 SSM 范围内的 stage 曲线叠加 + 峰值 CI 森林图（R2-8 §D）。

上两行：每区一个面板，把各 stage 的拟合曲线裁到**区内共同范围**
（`common_lo–common_hi`，五 stage 的 [p2,p98] 交集），阴影为 200 次块
bootstrap 的 2.5–97.5 % 带。共同范围外不画——那是外推。

下排：峰值位置 P 的森林图。横轴 P，点 = 点估计，横线 = bootstrap 95 % CI；
空心点表示 `edge_frac > 0.20`（峰值贴边，P 不该作实质解释，见 Methods）。
灰格（n < MIN_N）不画 P，只在标签行注明。

数据来源：out/fig5/fig5_curves_<zone>_<RULE>.npz（曲线与 bootstrap 重采样）
          out/fig5/fig5_support_<RULE>.csv（共同范围、n）
          out/fig5/fig5_hsp_<RULE>.csv（P、P_lo、P_hi、edge_frac、grey）
本脚本不重算任何曲线。

输出：out/figures/FigS22_common_range_curves_peakCI.{png,pdf}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

FIG5 = os.path.join(REV_ROOT, "out", "fig5")
OUT = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(OUT, exist_ok=True)

RULE = os.environ.get("S33_RULE", "primary")
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
# 2026-11-02：图面统一写 Half-mature / Near-mature（与正文、Fig. 2/3/4/5 一致）。
# STAGE 保留原写法不动——它是表与 npz 的内部键，不是显示文本。
SLAB = {k: v.replace("HalfMature", "Half-mature").replace("NearMature", "Near-mature")
        for k, v in STAGE.items()}
COLORS = {1: "#bdd7e7", 2: "#6baed6", 3: "#3182bd", 4: "#08519c", 5: "#08306b"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})


def main():
    sup = pd.read_csv(os.path.join(FIG5, f"fig5_support_{RULE}.csv"))
    hsp = pd.read_csv(os.path.join(FIG5, f"fig5_hsp_{RULE}.csv"))
    n_by = {(r.zone, r.age_level): r.n for r in sup.itertuples()}

    fig = plt.figure(figsize=(11.2, 10.2))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 1.15],
                  hspace=0.42, wspace=0.28)

    for k, code in enumerate(CODES):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        f = np.load(os.path.join(FIG5, f"fig5_curves_{code}_{RULE}.npz"))
        grid = f["grid"]
        h = hsp[hsp.zone == code]
        clo, chi = float(h.common_lo.iloc[0]), float(h.common_hi.iloc[0])
        m = (grid >= clo) & (grid <= chi)
        for lvl in (2, 3, 4, 5):
            key = f"y_{lvl}"
            if key not in f:
                continue
            y, boot = f[key], f[f"boot_{lvl}"]
            band = np.percentile(boot, [2.5, 97.5], axis=0)
            ax.fill_between(grid[m], band[0][m], band[1][m],
                            color=COLORS[lvl], alpha=0.18, lw=0)
            n = n_by.get((code, lvl), np.nan)
            ax.plot(grid[m], y[m], color=COLORS[lvl], lw=1.0,
                    label=f"{SLAB[lvl]} (n={int(n):,})" if np.isfinite(n)
                    else SLAB[lvl])
        ax.set_xlim(clo, chi)
        # TC = SOC + AGBC + BGBC，是生态系统总碳（土壤 + 生物量），不是 "tree carbon"
        ax.set_ylabel("Total carbon (Mg C ha$^{-1}$)")
        ax.set_title(f"{code}  (SSM common range {clo:.3f}–{chi:.3f})",
                     fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
        ax.legend(fontsize=4.8, frameon=False, loc="best", handlelength=1.2,
                  borderaxespad=0.2)
        if k // 3 == 1:
            ax.set_xlabel("SSM (m$^3$ m$^{-3}$)")

    # ---- 森林图：P 与它的 95 % CI ----
    ax = fig.add_subplot(gs[2, :])
    h = hsp.dropna(subset=["P"]).copy()
    h["lvl"] = h.age_level.astype(int)
    h = h.sort_values(["zone", "lvl"]).reset_index(drop=True)
    ylab, y = [], 0
    ticks, ticklab = [], []
    for code in CODES:
        g = h[h.zone == code]
        if not len(g):
            continue
        for _, r in g.iterrows():
            edge = (r.edge_frac > 0.20)
            ax.errorbar(r.P, y,
                        xerr=[[r.P - r.P_lo], [r.P_hi - r.P]],
                        fmt="o" if not edge else "o", ms=3.2,
                        mfc="white" if edge else COLORS[int(r.lvl)],
                        mec=COLORS[int(r.lvl)], mew=1.0,
                        ecolor=COLORS[int(r.lvl)], elinewidth=0.9, capsize=1.8)
            n = n_by.get((code, int(r.lvl)), np.nan)
            ticks.append(y)
            ticklab.append(f"{SLAB[int(r.lvl)]} (n={int(n):,})")
            y += 1
        ax.axhline(y - 0.5, color="0.6", lw=0.5)
        y += 0.8
    ax.set_yticks(ticks)
    ax.set_yticklabels(ticklab, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlabel("Peak position P (SSM, m$^3$ m$^{-3}$)")
    ax.set_title("Peak position with bootstrap 95 % CI "
                 "(open symbols: peak at the range boundary, edge fraction > 0.20)",
                 fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=2)
    ax.tick_params(axis="y", length=0)
    # 区间色块：每区一块
    y = 0
    for code in CODES:
        g = h[h.zone == code]
        if not len(g):
            continue
        ax.axhspan(y - 0.5, y + len(g) - 0.5, color="0.96", zorder=-1)
        ax.text(ax.get_xlim()[0], y - 0.35, code, fontsize=6, color="0.4",
                va="bottom")
        y += len(g) + 0.8

    fig.text(0.01, 0.005,
             "Curves are truncated to the within-zone common SSM range "
             "(intersection of the 2nd–98th percentile ranges across stages); "
             # 2026-10-26（S96）：删掉内部 QA 标记
             "shading = 95 % bootstrap band (B = 200 block resamples).",
             fontsize=5.8, color="0.35")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"FigS22_common_range_curves_peakCI.{ext}"),
                    bbox_inches="tight")
    print("saved FigS22; cells with P:", len(h),
          " edge_frac>0.2:", int((h.edge_frac > 0.20).sum()),
          " grey:", int(h.grey.sum()))


if __name__ == "__main__":
    main()
