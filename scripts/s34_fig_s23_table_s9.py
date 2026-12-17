# -*- coding: utf-8 -*-
"""S34 — Fig. S23 + Table S9：μ±σ 分类阈值的敏感性（R2-8 §F）。

S07 已把 k = 0.5/0.75/1.0/1.25/1.5 σ 以及三分位（33/67）下的三类别 H 全部
算完（`cat_k_sensitivity_<RULE>.csv`）。本脚本只做汇总与作图：

**Table S9**（zone × stage × metric 一行）
    top_k0.5 … top_tertile（最高类别身份）、rank_k1.0、与 k=1.0 的 Spearman
    秩相关（每个 k）、`top_stable`（六个规则下最高类别是否全同）、
    `rank_stable`（所有规则下排序是否全同）。

**Fig. S23** 三个面板（GSL / SOS / EOS），行 = zone × stage，列 = 六个规则；
    单元格颜色 = 最高类别（early / intermediate / late），格内写三类别排序
    的缩写（如 H>I>L）。

正文可直接引用的两个比例（脚本会打印，写进 Results / 回复信）：
    * 最高类别在六个规则下不变的 cell 比例；
    * Spearman 秩相关 ≥ 0.9 的 cell 比例。
方案 §F 的判据是：最高类别不变比例 < 80 % 时，正文只能说"类别排序对阈值敏感"。

输出：out/tables/TableS9_threshold_sensitivity.csv
      out/figures/FigS23_threshold_sensitivity.{png,pdf}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

FIG5 = os.path.join(REV_ROOT, "out", "fig5")
OUT = os.path.join(REV_ROOT, "out", "figures")
TAB = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

RULE = os.environ.get("S34_RULE", "primary")
RULES = ["k=0.5", "k=0.75", "k=1.0", "k=1.25", "k=1.5", "tertile"]
TAGS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CATS = ["low", "intermediate", "high"]
SHORT = {"low": "L", "intermediate": "I", "high": "H"}
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})


def main():
    d = pd.read_csv(os.path.join(FIG5, f"cat_k_sensitivity_{RULE}.csv"))
    # 统一类别简称的映射（CSV 里 top_category 与 rank_order 用的是 low/high 全名）
    rows = []
    for (z, lvl, tag), g in d.groupby(["zone", "age_level", "tag"]):
        g = g.set_index("rule")
        if "k=1.0" not in g.index:
            continue
        rec = dict(zone=z, stage=STAGE[int(lvl)], age_level=int(lvl), metric=tag)
        rank01 = None
        rhos = []
        for r in RULES:
            if r not in g.index:
                rec[f"top_{r}"] = np.nan
                rec[f"rho_{r}"] = np.nan
                rhos.append(np.nan)
                continue
            row = g.loc[r]
            rec[f"top_{r}"] = row.top_category
            h = np.array([row.H_low, row.H_int, row.H_high], dtype=float)
            rk = pd.Series(h).rank().values
            if r == "k=1.0":
                rank01 = rk
        for r in RULES:
            if r not in g.index:
                continue
            row = g.loc[r]
            h = np.array([row.H_low, row.H_int, row.H_high], dtype=float)
            rk = pd.Series(h).rank().values
            rec[f"rho_{r}"] = (1.0 if r == "k=1.0"
                               else float(spearmanr(rank01, rk).correlation))
        tops = [rec[f"top_{r}"] for r in RULES if isinstance(rec[f"top_{r}"], str)]
        rec["top_stable"] = bool(len(set(tops)) == 1)
        rh = [rec[f"rho_{r}"] for r in RULES
              if np.isfinite(rec.get(f"rho_{r}", np.nan))]
        rec["rho_min"] = float(np.min(rh)) if rh else np.nan
        rec["rank_stable"] = bool(np.allclose(rh, 1.0)) if rh else False
        rec["rank_ge_0p9"] = bool(np.min(rh) >= 0.9) if rh else False
        rows.append(rec)
    t = pd.DataFrame(rows).sort_values(["zone", "age_level", "metric"])
    t.to_csv(os.path.join(TAB, "TableS9_threshold_sensitivity.csv"), index=False)

    pd.set_option("display.width", 240)
    print("=== Table S9 摘要 ===")
    for tag in ("GSL", "SOS", "EOS"):
        s = t[t.metric == tag]
        print(f"{tag}: n={len(s)}  最高类别六规则全同 {int(s.top_stable.sum())}"
              f"/{len(s)} ({100*s.top_stable.mean():.1f}%)  "
              f"秩相关≥0.9 {int(s.rank_ge_0p9.sum())}/{len(s)} "
              f"({100*s.rank_ge_0p9.mean():.1f}%)")
    print(f"全部 metric: 最高类别不变 {int(t.top_stable.sum())}/{len(t)} "
          f"({100*t.top_stable.mean():.1f}%)；"
          f"秩相关≥0.9 {int(t.rank_ge_0p9.sum())}/{len(t)} "
          f"({100*t.rank_ge_0p9.mean():.1f}%)")
    print("\n按区：")
    print(t.groupby("zone")[["top_stable", "rank_ge_0p9"]].mean().round(3)
          .to_string())

    # ---------------- 图 ----------------
    cmap = ListedColormap(["#4a7fb5", "#d9d9d9", "#b5442f"])   # low / inter / high
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 7.6), sharey=True)
    order = t[["zone", "stage", "age_level"]].drop_duplicates() \
        .sort_values(["zone", "age_level"])
    yidx = {(r.zone, r.stage): i for i, r in enumerate(order.itertuples())}
    for ax, (tgt, tag) in zip(axes, TAGS):
        s = t[t.metric == tag]
        rec = {(r["zone"], r["age_level"]): r for r in s.to_dict("records")}
        raw = {(r["zone"], r["age_level"], r["rule"]): r["rank_order"]
               for r in d[d.tag == tag].to_dict("records")}
        M = np.full((len(order), len(RULES)), np.nan)
        txt = np.empty((len(order), len(RULES)), dtype=object)
        txt[:] = ""
        for (z, lvl), r in rec.items():
            i = yidx[(z, STAGE[int(lvl)])]
            for j, rule in enumerate(RULES):
                top = r[f"top_{rule}"]
                if not isinstance(top, str):
                    continue
                M[i, j] = CATS.index(top)
                ro = raw.get((z, lvl, rule))
                if isinstance(ro, str):
                    txt[i, j] = (ro.replace("intermediate", "I")
                                 .replace("low", "L").replace("high", "H"))
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-0.5, vmax=2.5,
                  aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if isinstance(txt[i, j], str):
                    ax.text(j, i, txt[i, j], ha="center", va="center",
                            fontsize=3.4, color="white" if M[i, j] != 1 else "black")
        ax.set_xticks(range(len(RULES)))
        ax.set_xticklabels(RULES, rotation=45, ha="right", fontsize=5.5)
        ax.set_title(tag, fontsize=8)
        ax.axvline(4.5, color="0.3", lw=0.6, ls="--")
        ax.tick_params(length=0)
    labs = [f"{r.zone}: {r.stage}" for r in order.itertuples()]
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labs, fontsize=4.6)
    # 区分区的横线
    zs = list(order.zone)
    for i in range(1, len(zs)):
        if zs[i] != zs[i - 1]:
            for ax in axes:
                ax.axhline(i - 0.5, color="0.3", lw=0.6)
    # 图例放在三列面板下方：原位置（右下角）压在 EOS 面板的格子上
    fig.legend(handles=[Patch(color=cmap(i), label=c) for i, c in enumerate(CATS)],
               title="Highest-H category", fontsize=5.5, title_fontsize=5.5,
               frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.036), handlelength=1.2,
               columnspacing=1.4)
    fig.suptitle("Sensitivity of within-group phenological categories to the "
                 "μ ± kσ threshold", fontsize=9, y=0.995)
    fig.text(0.01, 0.005,
             "Cell colour = category with the highest mean fitted TC; "
             "text = ranking of the three categories (H > I > L). "
             # 2026-10-26（S96）：删掉内部 QA 标记
             "Dashed line separates the σ-based rules from the tertile control.",
             fontsize=5.6, color="0.35")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"FigS23_threshold_sensitivity.{ext}"),
                    bbox_inches="tight")
    print("\nsaved FigS23")


if __name__ == "__main__":
    main()
