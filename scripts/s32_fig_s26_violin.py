# -*- coding: utf-8 -*-
"""S32 — Fig. S27：PZ 各 stage 的海拔与坡度分布（R3-15）。

R3-15 的疑虑是"青藏高原区的 stage 差异可能是地形造成的"——PZ 的五个 stage
在海拔/坡度上是否本来就不重合，直接看分布即可。S17/S17b 已做海拔带内检验，
本图只做描述性展示：小提琴 + 中位线 + n。

只用 QA 主口径（`keep_frac`）。宽尾取 1–99 分位裁剪以免极端值压扁图形；
被裁掉的像元没有删除，只是不画，说明写在 Fig. S5a 题注里，图面不再加脚注。

输出：out/figures/FigS26_PZ_terrain_violin.{png,pdf}
      out/tables/TableS1f_PZ_terrain_by_stage.csv（本图的数据底稿）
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
TAB = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

STAGES = ["Young", "HalfMature", "NearMature", "Mature", "Overmature"]
# 2026-11-02：图面统一写 Half-mature / Near-mature；STAGES 仍是 TableS1f 的 stage 列值，不动。
SLAB = [s.replace("HalfMature", "Half-mature").replace("NearMature", "Near-mature")
        for s in STAGES]
COLORS = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08306b"]
RULE = os.environ.get("S32_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.linewidth": 0.8, "savefig.dpi": 600})


def main():
    d = pd.read_pickle(os.path.join(PREP, "PZ.pkl"))
    d = d[d[KEEP]]
    rows = []
    for lvl in sorted(d.age_level.unique()):
        g = d[d.age_level == lvl]
        for v in ("dem", "slope"):
            s = g[v].dropna()
            rows.append(dict(zone="PZ", stage=STAGES[int(lvl) - 1],
                             age_level=int(lvl), variable=v, n=len(s),
                             median=float(s.median()), mean=float(s.mean()),
                             p05=float(s.quantile(0.05)),
                             p95=float(s.quantile(0.95))))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "TableS1f_PZ_terrain_by_stage.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, v, lab, unit in ((axes[0], "dem", "Elevation", "m"),
                             (axes[1], "slope", "Slope", "°")):
        data, ns = [], []
        for lvl in sorted(d.age_level.unique()):
            s = d.loc[d.age_level == lvl, v].dropna()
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
        # 五个全名平排会互相压字（HalfMature/NearMature），改成 25° 斜排
        ax.set_xticklabels([f"{s}\n(n={n:,})" for s, n in zip(SLAB, ns)],
                           fontsize=5.8, rotation=25, ha="right",
                           rotation_mode="anchor")
        ax.set_ylabel(f"{lab} ({unit})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    axes[0].set_title("PLATEAU ZONE (PZ)", fontsize=8)
    axes[1].set_title("PLATEAU ZONE (PZ)", fontsize=8)
    # 2026-11-03：去掉图内 1–99 分位裁剪脚注；该说明已逐字写在 Fig. S5a 题注
    # （"Violins are trimmed at the 1st and 99th percentile for display only;
    # all pixels enter the statistics."），图面不再重复
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"FigS26_PZ_terrain_violin.{ext}"),
                    bbox_inches="tight")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
