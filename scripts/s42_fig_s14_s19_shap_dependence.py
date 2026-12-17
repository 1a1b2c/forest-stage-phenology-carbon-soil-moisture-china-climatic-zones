# -*- coding: utf-8 -*-
"""S42 — R2-6：新增 Supplementary Figs S14–S19（SHAP dependence，每区一张）。

规则（方案 L1187）：每区取 **GSL** 里支持最好的 stage（R²_spatial 最高；
该区没有 GSL 模型时退回 SOS），画它 mean |SHAP| 最大的 **4 个预测因子**。

每个面板：
  * 点 = 500 个被解释像元（x = 预测因子值，y = SHAP，单位天）
  * 黑线 = 10 等频分箱的中位 SHAP（只看形态，不做外推）
  * 标注 `ΔSHAP(Q90−Q10) = x d [lo, hi]`、Spearman ρ、符号一致性
    —— ΔSHAP 与区间来自 `shap_dshap_ci_primary.csv`（50 km 块 bootstrap，B=200）

图内不写"驱动/控制/敏感"。SHAP 是模型预测的贡献，不是生理敏感性。

输出
----
out/figures/FigS14_dependence_CTZ.png/.pdf ... FigS19_dependence_PZ.png/.pdf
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

SHAP = os.path.join(REV_ROOT, "out", "shap")
FIG = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(FIG, exist_ok=True)

RULE = os.environ.get("S42_RULE", "primary")
ZONES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
ZONE_NAME = {"CTZ": "Cold-temperate", "MTZ": "Mid-temperate",
             "WTZ": "Warm-temperate", "STZ": "Subtropical",
             "TZ": "Tropical", "PZ": "Plateau"}
STAGE = {1: "Young", 2: "Half-mature", 3: "Near-mature",
         4: "Mature", 5: "Overmature"}
NUM = {"CTZ": "S14", "MTZ": "S15", "WTZ": "S16",
       "STZ": "S17", "TZ": "S18", "PZ": "S19"}
UNIT = {"pre_mean": "mm month$^{-1}$", "Tem_mean": "°C",
        "CO2_mean": "ppm", "SSR": "W m$^{-2}$", "VPD": "kPa",
        "SC_PDSI": "index", "EDDI": "index", "dem": "m",
        "slope": "°", "aspect": "rad", "lon": "°E",
        "lat": "°N"}
NB = 10


def binned_median(x, y, nb=NB):
    q = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    if len(q) < 3:
        return None, None
    idx = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
    xs, ys = [], []
    for b in range(len(q) - 1):
        m = idx == b
        if m.sum() >= 5:
            xs.append(np.median(x[m]))
            ys.append(np.median(y[m]))
    return np.array(xs), np.array(ys)


def main():
    tab = pd.read_csv(os.path.join(SHAP, f"shap_table_{RULE}.csv"))
    ci = pd.read_csv(os.path.join(SHAP, f"shap_dshap_ci_{RULE}.csv"))
    for zone in ZONES:
        sub = tab[tab.zone == zone]
        if sub.empty:
            print(f"  {zone}: 无可建模单元，跳过")
            continue
        for tgt in ("growing", "greenup", "dormancy"):
            cand = sub[sub.target == tgt]
            if not cand.empty:
                break
        best = cand.sort_values("R2_spatial", ascending=False).iloc[0]
        lvl = int(best.age_level)
        z = np.load(os.path.join(SHAP, f"shap_{zone}_{lvl}_{tgt}.npz"))
        sv, X = z["shap"], z["X"]

        names = [c.replace("abs_", "") for c in best.index
                 if c.startswith("abs_") and c != "abs_"]
        names = [n for n in names if f"abs_{n}" in best.index]
        mean_abs = np.array([best[f"abs_{n}"] for n in names])
        top = [names[j] for j in np.argsort(-mean_abs)[:4]]

        fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), squeeze=False)
        for ax, p in zip(axes.ravel(), top):
            j = names.index(p)
            x, y = X[:, j], sv[:, j]
            ax.scatter(x, y, s=2.2, c="#3b6ea5", alpha=0.35,
                       linewidths=0, rasterized=True)
            bx, by = binned_median(x, y)
            if bx is not None:
                ax.plot(bx, by, color="black", lw=1.1, marker="o", ms=2.0)
            ax.axhline(0, color="0.75", lw=0.6)
            row = ci[(ci.zone == zone) & (ci.age_level == lvl)
                     & (ci.target == tgt) & (ci.predictor == p)]
            d = best[f"dshap_{p}"]
            lab = (f"ΔSHAP = {d:.2f} d" if np.isfinite(d) else "ΔSHAP = n.a.")
            if not row.empty:
                lo, hi = float(row.iloc[0].dshap_lo), float(row.iloc[0].dshap_hi)
                lab += f"  [{lo:.2f}, {hi:.2f}]"
            rho = best[f"rho_{p}"]
            sign = best[f"sign_{p}"]
            ax.text(0.02, 0.97, lab, transform=ax.transAxes,
                    fontsize=5.7, va="top")
            ax.text(0.02, 0.88, f"ρ = {rho:+.2f};  sign consistency = {sign:.0%}"
                    if np.isfinite(rho) else "",
                    transform=ax.transAxes, fontsize=5.7, va="top",
                    color="0.3")
            ax.set_xlabel(f"{p} ({UNIT.get(p, '')})", fontsize=6.5)
            ax.set_ylabel("SHAP (d)", fontsize=6.5)
            ax.tick_params(labelsize=5.8, length=2)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            f"{ZONE_NAME[zone]} — SHAP dependence, "
            f"{'GSL' if tgt == 'growing' else 'SOS' if tgt == 'greenup' else 'EOS'}, "
            f"{STAGE[lvl]} (R²$_{{spatial}}$ = {best.R2_spatial:.2f})",
            fontsize=8)
        # 脚注必须换行：单行文字会让 bbox_inches="tight" 把画布横向拉宽，
        # 右侧出现一大片空白
        fig.text(0.01, 0.005,
                 "One point per explained pixel (n = 500); black line is the\n"
                 "median SHAP within 10 equal-frequency bins. ΔSHAP is the\n"
                 "predicted difference between the 90th and 10th percentile of\n"
                 "the predictor, with a 95% 50 km block-bootstrap interval.\n"
                 "These are contributions to the model prediction, not\n"
                 "measured sensitivities.", fontsize=5.0, color="0.35")
        fig.tight_layout(rect=(0, 0.10, 1, 0.96))
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(FIG, f"Fig{NUM[zone]}_dependence_{zone}.{ext}"),
                        bbox_inches="tight", dpi=400)
        plt.close(fig)
        print(f"  {zone}: {tgt} {STAGE[lvl]} top4={top} -> Fig{NUM[zone]}")
    print("done")


if __name__ == "__main__":
    main()
