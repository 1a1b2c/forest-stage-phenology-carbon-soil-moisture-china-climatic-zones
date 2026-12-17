# -*- coding: utf-8 -*-
"""S41 — 重出 Supplementary Figs S8–S13（每个气候区一张 SHAP beeswarm）。

图的内容与旧版一致：行 = 该区可用的 forest stage，列 = GSL / SOS / EOS，
每个面板把 12 个预测因子按 mean |SHAP| 从大到小排列，点的颜色 = 该像元
预测因子的分位（蓝低红高），x = SHAP 值（天）。

**2026-10-26（LOG S96）：覆盖全部 84 个已拟合模型。**
原先只读 `out/shap/`（通过 R²_spatial ≥ 0.45 门控的 63 个），图上因此出现
"not modelled (grey / R² gate)" 空槽。R² 不再作阈值后（LOG S91），SHAP 对
另外 21 个模型也已算好、存在 `out/shap_failed/`，两者合并即 84 个已拟合单元；
6 个未拟合的组合（CTZ、TZ 的 Young）本就没有行，图上不会出现空槽。
不重新拟合、不重算 SHAP。面板上不写 ΔSHAP——那是依赖图的内容
（见 `s42_fig_s14_s19_shap_dependence.py`）。

输出
----
out/figures/FigS8_beeswarm_CTZ.png/.pdf
...
out/figures/FigS13_beeswarm_PZ.png/.pdf
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

SHAP = os.path.join(REV_ROOT, "out", "shap")
SHAP_FAILED = os.path.join(REV_ROOT, "out", "shap_failed")
FIG = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(FIG, exist_ok=True)

RULE = os.environ.get("S41_RULE", "primary")
ZONES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
ZONE_NAME = {"CTZ": "Cold-temperate", "MTZ": "Mid-temperate",
             "WTZ": "Warm-temperate", "STZ": "Subtropical",
             "TZ": "Tropical", "PZ": "Plateau"}
STAGE = {1: "Young", 2: "Half-mature", 3: "Near-mature",
         4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CMAP = plt.get_cmap("RdBu_r")
NBIN = 60


def beeswarm(ax, sv, xv, order, names, xmax=None):
    """手绘 beeswarm：按 SHAP 值分箱估计密度，把点摊成小提琴形。"""
    for row, j in enumerate(order):
        s = sv[:, j]
        v = xv[:, j]
        lo, hi = np.nanpercentile(s, [1, 99])
        span = hi - lo if hi > lo else 1.0
        bins = np.linspace(lo - 0.02 * span, hi + 0.02 * span, NBIN + 1)
        idx = np.clip(np.digitize(s, bins) - 1, 0, NBIN - 1)
        cnt = np.bincount(idx, minlength=NBIN).astype(float)
        # 箱计数做滑动平均当密度，点按密度随机摊开（最大 ±0.42）。
        # 不能"箱内按 SHAP 排序再摊开"——那会在每个预测因子上画出斜条纹。
        dens = np.convolve(cnt, np.ones(7) / 7.0, mode="same")
        dens[dens <= 0] = dens[dens > 0].min() if (dens > 0).any() else 1.0
        rng = np.random.RandomState(11 + row)
        # 再加一层与密度无关的小抖动，避免 RF 的阶跃型 SHAP 值被画成横条纹
        y = (row + 0.36 * rng.uniform(-1, 1, len(s)) * dens[idx] / dens.max()
             + 0.07 * rng.uniform(-1, 1, len(s)))
        c = np.clip((v - np.nanpercentile(v, 5))
                    / max(np.nanpercentile(v, 95) - np.nanpercentile(v, 5), 1e-12),
                    0, 1)
        ax.scatter(s, y, c=c, cmap=CMAP, vmin=0, vmax=1, s=1.6,
                   linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[j] for j in order], fontsize=6)
    ax.invert_yaxis()
    ax.axvline(0, color="0.7", lw=0.5, zorder=0)
    # 少数极端 SHAP 会把整个面板拉扁，按 0.5–99.5 分位裁掉长尾
    lo5, hi5 = np.nanpercentile(sv, [0.5, 99.5])
    if np.isfinite(lo5) and np.isfinite(hi5) and hi5 > lo5:
        pad = 0.04 * (hi5 - lo5)
        ax.set_xlim(lo5 - pad, hi5 + pad)
    ax.tick_params(axis="x", labelsize=5.5, length=2)
    ax.tick_params(axis="y", length=2)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    # 2026-10-26（S96）：84 个已拟合模型 = 门控内的 63 个 + 门控外的 21 个
    tab = pd.concat([pd.read_csv(os.path.join(SHAP, f"shap_table_{RULE}.csv")),
                     pd.read_csv(os.path.join(SHAP_FAILED, "shap_table_failed.csv"))],
                    ignore_index=True)
    assert len(tab) == 84, f"应为 84 个已拟合模型，实际 {len(tab)}"
    for k, zone in enumerate(ZONES):
        sub = tab[tab.zone == zone]
        levels = sorted(sub.age_level.unique())
        if not levels:
            continue
        # 三个指标列一律保留：84 个模型下每区三列都有内容
        active = [(tgt, lab) for tgt, lab in TARGETS
                  if not sub[sub.target == tgt].empty]
        fig, axes = plt.subplots(len(levels), len(active),
                                 figsize=(9.4, 2.0 * len(levels) + 0.9),
                                 squeeze=False)
        for r, lvl in enumerate(levels):
            for c, (tgt, lab) in enumerate(active):
                ax = axes[r][c]
                npz = os.path.join(SHAP, f"shap_{zone}_{lvl}_{tgt}.npz")
                if not os.path.exists(npz):
                    npz = os.path.join(
                        SHAP_FAILED, f"shap_{zone}_{lvl}_{tgt}.npz")
                row = sub[(sub.age_level == lvl) & (sub.target == tgt)]
                assert os.path.exists(npz) and not row.empty, \
                    f"缺 SHAP：{zone} {lvl} {tgt}"
                z = np.load(npz)
                sv, X = z["shap"], z["X"]
                names = [str(n) for n in row.iloc[0].filter(
                    like="abs_").index.str.replace("abs_", "", regex=False)]
                names = [n for n in names if f"abs_{n}" in row.columns]
                mean_abs = np.array([row.iloc[0][f"abs_{n}"] for n in names])
                cols = list(np.argsort(-mean_abs))       # PRED 的列序 -> 重要性序
                beeswarm(ax, sv[:, cols], X[:, cols],
                         np.arange(len(cols)), [names[j] for j in cols])
                if r == 0:
                    ax.set_title(lab, fontsize=9, pad=3)
                if c == 0:
                    ax.set_ylabel(STAGE.get(int(lvl), str(lvl)), fontsize=7)
                if r == len(levels) - 1:
                    ax.set_xlabel("SHAP value (d)", fontsize=6)
        # 顶部原来留了一大块白：subplot 的默认 top 太高，suptitle 又贴在 0.995
        fig.subplots_adjust(left=0.095, right=0.90, top=0.935, bottom=0.07,
                            hspace=0.45, wspace=0.38)
        sm = ScalarMappable(norm=Normalize(0, 1), cmap=CMAP)
        cb = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.01)
        cb.set_ticks([0, 1])
        cb.set_ticklabels(["Low", "High"])
        cb.set_label("Predictor value", fontsize=5.5)
        cb.ax.tick_params(labelsize=5)
        fig.suptitle(f"{ZONE_NAME[zone]} — contribution to the model prediction "
                     f"(mean |SHAP| ordering)", fontsize=8.5, y=0.985)
        fig.text(0.01, 0.006,
                 "Each point is one of the 500 explained pixels; colour is the "
                 "predictor's percentile. SHAP values are contributions to the "
                 "model prediction, not measured sensitivities.",
                 fontsize=5.2, color="0.35")
        num = {"CTZ": "S8", "MTZ": "S9", "WTZ": "S10",
               "STZ": "S11", "TZ": "S12", "PZ": "S13"}[zone]
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(FIG, f"Fig{num}_beeswarm_{zone}.{ext}"),
                        bbox_inches="tight", dpi=400)
        plt.close(fig)
        print(f"  {zone}: {len(levels)} stages -> Fig{num}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
