# -*- coding: utf-8 -*-
"""S30 — Fig. S20：12 个预测因子的 Spearman 相关热图（R3-10 / R2-6 D）。

每个区在 QA 主口径（`keep_frac`）样本上算 12×12 Spearman 矩阵，六个区并排。
|r| > 0.7 的格加黑框并在右下角标数值——这些就是 Table S5b 里 VIF 偏高的来源
（两者出自同一批样本，`vif_primary.csv` 与 `spearman_pairs_primary.csv`）。

注意：VIF 是"与其他 11 个因子的线性组合"造成的，单看某个 R² 不能推出 VIF，
所以本图只用于展示配对结构，VIF 数值仍以 Table S5b 为准。

输出：out/figures/FigS20_correlation_heatmap.{png,pdf}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

PREP = os.path.join(REV_ROOT, "out", "prep")
OUT = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(OUT, exist_ok=True)

RULE = os.environ.get("S20_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]

# 分组顺序：气候 -> 干旱 -> 地形 -> 位置（与正文 Table S2 的顺序一致）
GROUP = [("Climate", ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD"]),
         ("Drought", ["SC_PDSI", "EDDI"]),
         ("Terrain", ["aspect", "dem", "slope"]),
         ("Location", ["lon", "lat"])]
ORDER = [v for _, g in GROUP for v in g]
LABEL = {"pre_mean": "PRE", "Tem_mean": "Tem", "CO2_mean": "CO$_2$",
         "SSR": "SSR", "VPD": "VPD", "SC_PDSI": "PDSI", "EDDI": "EDDI",
         "aspect": "Aspect", "dem": "DEM", "slope": "Slope",
         "lon": "Lon", "lat": "Lat"}
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
NAMES = {"CTZ": "CTZ", "MTZ": "MTZ", "WTZ": "WTZ", "STZ": "STZ",
         "TZ": "TZ", "PZ": "PZ"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "savefig.dpi": 600,
})


def main():
    mats, ns = {}, {}
    for code in CODES:
        d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        d = d[d[KEEP]][ORDER].dropna()
        mats[code] = d.corr(method="spearman").values
        ns[code] = len(d)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.6))
    im = None
    for ax, code in zip(axes.ravel(), CODES):
        m = mats[code]
        im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels([LABEL[v] for v in ORDER], rotation=90)
        ax.set_yticklabels([LABEL[v] for v in ORDER])
        ax.set_title(f"{NAMES[code]}  (n = {ns[code]:,})", fontsize=8, pad=4)
        # 分组分隔线
        b = np.cumsum([len(g) for _, g in GROUP])[:-1]
        for x in b:
            ax.axhline(x - 0.5, color="0.25", lw=0.5)
            ax.axvline(x - 0.5, color="0.25", lw=0.5)
        # |r|>0.7 标数值
        for i in range(12):
            for j in range(12):
                if i != j and abs(m[i, j]) > 0.7:
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                            fontsize=4.6, color="black")
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                               fill=False, ec="black", lw=0.8))
        ax.tick_params(length=2)

    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
    cb.set_label("Spearman rank correlation", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.text(0.01, 0.005,
             # 2026-10-26（S96）：删掉内部 QA 标记 "QA rule: ..."，不出现在成图上
             "Cells with |r| > 0.70 are boxed and labelled.",
             fontsize=6, color="0.35")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"FigS20_correlation_heatmap.{ext}"),
                    bbox_inches="tight")
    print("saved FigS20;", {k: v for k, v in ns.items()})

    print("\n|r|>0.7 配对（逐区）：")
    for code in CODES:
        m = mats[code]
        pairs = [(ORDER[i], ORDER[j], m[i, j])
                 for i in range(12) for j in range(i + 1, 12)
                 if abs(m[i, j]) > 0.7]
        print(f"  {code}: " + (", ".join(f"{a}-{b} {v:+.2f}" for a, b, v in pairs)
                               if pairs else "无"))


if __name__ == "__main__":
    main()
