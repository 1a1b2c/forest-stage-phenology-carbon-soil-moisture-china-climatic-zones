# -*- coding: utf-8 -*-
"""S52 — 按现行质检样本重拟合 Fig. 2b–g 的 GMM，并重绘 18 个子面板。

**为什么重做**：正文 Fig. 2b–g 的曲线来自 `正态拟合绘图_合并.py`，该脚本读的是
`数据2.0/excel/*_正态拟合2.csv`——即质检链之前的拟合。全篇其余结果都用 数据3.0
（n = 376 104）。两者加权均值的最大绝对差（逐区、跨三指标）为
CTZ ≤0.14 d、WTZ ≤1.27 d、MTZ ≤3.08 d、TZ ≤6.14 d、PZ ≤13.31 d、STZ ≤19.41 d，
即除 CTZ 外旧图均不可用；且旧图无法从归档包复现。

**本脚本口径**（与 `s07_fig5_tc_ssm_categories.py` 保持一致）：
    - 样本：`out/prep/<zone>.pkl` 中 `keep_frac` 为真的像元（Σn = 376 104）
    - 指标：`growing`（GSL）、`greenup`（SOS − 春分）、`dormancy`（EOS − 秋分）
    - 拟合：sklearn GaussianMixture，full 协方差，kmeans 初始化，max_iter=100，
      K = 1–3 按 AIC 选择（与 Text S1 一致），random_state=0
    - 最小样本：n < 30 不拟合、不画线，面板内标 "n<30"；30 ≤ n < 100 用灰色细线
      并同样标注（与 s07 的灰线规则同义）

输出：
    out/tables/fig2_gmm_params_primary.csv   新拟合参数（含 n、AIC/BIC、分量）
    out/figures/Fig2_panels_current.{png,pdf} 3 行（指标）× 6 列（区）的面板块
"""
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out")
PREP = os.path.join(OUT, "prep")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
os.makedirs(TAB, exist_ok=True)

# 列顺序沿用原图：CTZ, PZ, MTZ, WTZ, STZ, TZ；面板字母 b–g
ZONES = [("CTZ", "CTZ"), ("PZ", "PZ"), ("MTZ", "MTZ"),
         ("WTZ", "WTZ"), ("STZ", "STZ"), ("TZ", "TZ")]
LETTERS = ["b", "c", "d", "e", "f", "g"]
METRICS = [("growing", "GSL"),
           ("greenup", "SOS − Vernal Equinox"),
           ("dormancy", "EOS − Autumnal Equinox")]
STAGE_LAB = {1: "Young", 2: "Half-mature", 3: "Near-mature",
             4: "Mature", 5: "Overmature"}
# 浅→深，与原图一致
COLORS = ["#d9f0d3", "#a6dba0", "#5aae61", "#1b7837", "#00441b"]

# 与正文 L165 的组级门槛一致：< 30 不拟合；30–99 画灰线但不解释；≥ 100 才解释
# （实测最小可拟合组为 TZ Young n=30，故 20 与 30 两个门槛出图完全相同）
MIN_N = 30
MIN_N_INTERP = 100
SEED = 0

# 数据以整日为最小单位，宽度小于 1 d 的分量只能是数值假象（单个观测点被单独
# 拟合出来：2026-10-24 在 TZ Young × dormancy（n = 30）出现 σ = 0.001 d、
# 权重 1/30 的分量，曲线峰值冲到 0.8，把整幅面板压平）。这样的 k 不参与 AIC 竞争。
MIN_SD = 1.0

FIT_ROWS = []


def fit_group(v):
    """返回 (best_k, aic, bic, [(mean, sd, weight), ...] 按 weight 降序)。"""
    x = v.reshape(-1, 1)
    best = None
    fallback = None
    for k in (1, 2, 3):
        g = GaussianMixture(n_components=k, covariance_type="full",
                            init_params="kmeans", max_iter=100,
                            random_state=SEED)
        g.fit(x)
        aic, bic = g.aic(x), g.bic(x)
        sds = [float(np.sqrt(c[0, 0])) for c in g.covariances_]
        cand = {"k": k, "aic": aic, "bic": bic, "gmm": g}
        if fallback is None or aic < fallback["aic"]:
            fallback = cand
        if min(sds) < MIN_SD:
            continue                       # 退化分量，不作为候选
        if best is None or aic < best["aic"]:
            best = cand
    if best is None:                       # 兜底：全部退化时取 AIC 最优
        best = fallback
    comps = []
    for mean, covar, w in zip(best["gmm"].means_, best["gmm"].covariances_,
                              best["gmm"].weights_):
        comps.append((float(mean[0]), float(np.sqrt(covar[0, 0])), float(w)))
    comps.sort(key=lambda t: -t[2])
    return best["k"], best["aic"], best["bic"], comps


def weighted_moments(comps):
    """Eqs. (1)–(3)：GMM 加权均值 / 加权 SD。"""
    mu = sum(w * m for m, _, w in comps)
    var = sum(w * (s ** 2 + (m - mu) ** 2) for m, s, w in comps)
    return mu, np.sqrt(var)


def fit_stage_curves(p, col, zone=None, mlabel=None, rows_out=None):
    """对一个 zone × metric 的五个 stage 做 GMM 拟合，返回 (params, curves)。

    params[lvl] = [(mean, sd, weight), ...]（n < MIN_N 时为 None）
    curves[lvl] = (x, y, lo, hi)，lo/hi 为两端各裁 1% 面积的横轴端点

    曲线计算与 2026-10-22 版逐字相同；`draw_cell`（合一图的 b1–g3 子面板）与
    `s59_fig2_zone_panels.py`（单区分图）都调用本函数，保证两者同源同参数。
    `rows_out` 非 None 时追加五个 stage 的拟合参数行（供 CSV 使用）。
    """
    params = {}

    for lvl in (1, 2, 3, 4, 5):
        v = p.loc[p.age_level == lvl, col].dropna().to_numpy()
        n = len(v)
        if n < MIN_N:
            params[lvl] = None
            if rows_out is not None:
                rows_out.append({
                    "zone": zone, "age_level": lvl, "stage": STAGE_LAB[lvl],
                    "metric": mlabel, "n": n, "n_components": np.nan,
                    "aic": np.nan, "bic": np.nan,
                    "weighted_mean": np.nan, "weighted_sd": np.nan,
                    "note": f"not fitted (n<{MIN_N})"})
            continue

        k, aic, bic, comps = fit_group(v)
        params[lvl] = comps
        mu, sd = weighted_moments(comps)
        row = {"zone": zone, "age_level": lvl, "stage": STAGE_LAB[lvl],
               "metric": mlabel, "n": n, "n_components": k,
               "aic": aic, "bic": bic,
               "weighted_mean": mu, "weighted_sd": sd,
               "note": "" if n >= MIN_N_INTERP else f"n<{MIN_N_INTERP}, grey line"}
        for idx in range(3):
            if idx < len(comps):
                row[f"mean_{idx + 1}"] = comps[idx][0]
                row[f"std_{idx + 1}"] = comps[idx][1]
                row[f"weight_{idx + 1}"] = comps[idx][2]
            else:
                row[f"mean_{idx + 1}"] = np.nan
                row[f"std_{idx + 1}"] = np.nan
                row[f"weight_{idx + 1}"] = np.nan
        if rows_out is not None:
            rows_out.append(row)

    # ---- 先把所有曲线算出来，x 轴按裁剪后的实际范围定 ----
    curves = {}
    for lvl, comps in params.items():
        if comps is None:
            continue
        means = [m for m, _, _ in comps]
        sds = [s for _, s, _ in comps]
        x = np.linspace(min(means) - 4 * max(sds),
                        max(means) + 4 * max(sds), 800)
        y = np.zeros_like(x)
        for m, s, w in comps:
            y += (w * np.exp(-0.5 * ((x - m) / s) ** 2)
                  / (s * np.sqrt(2 * np.pi)))
        # 与原图一致：裁掉两端各 1% 面积
        cum = np.cumsum(y) * (x[1] - x[0])
        tot = cum[-1]
        lo = x[np.searchsorted(cum, 0.01 * tot)]
        hi = x[np.searchsorted(cum, 0.99 * tot)]
        curves[lvl] = (x, y, lo, hi)

    return params, curves


def draw_cell(ax, p, zone, i, letter, col, mlabel, rows_out=None):
    """在 ax 上画一个 zone × metric 子面板（b1–g3 之一）。

    `rows_out` 非 None 时把本面板五个 stage 的拟合参数追加进去（供 CSV 使用）；
    导出单张子图时传 None，避免重复写入 `FIT_ROWS`。
    绘图内容与 2026-10-22 版完全一致——只是把拟合与曲线计算移入
    `fit_stage_curves`，供单区分图复用。
    """
    params, curves = fit_stage_curves(p, col, zone, mlabel, rows_out)

    if not curves:
        ax.text(0.5, 0.5, f"n<{MIN_N} in all stages", transform=ax.transAxes,
                ha="center", va="center", fontsize=6, color="0.4")
        ax.set_xticks([]); ax.set_yticks([])
        return

    x_lo = min(v[2] for v in curves.values())
    x_hi = max(v[3] for v in curves.values())
    pad = 0.02 * (x_hi - x_lo)
    ax.set_xlim(x_lo - pad, x_hi + pad)

    for lvl, (x, y, lo, hi) in curves.items():
        n = int(p.loc[p.age_level == lvl, col].notna().sum())
        mask = (x >= lo) & (x <= hi)
        if n < MIN_N_INTERP:
            ax.plot(x[mask], y[mask], color="0.55", lw=0.7, zorder=2)
        else:
            ax.plot(x[mask], y[mask], color=COLORS[lvl - 1], lw=1.1, zorder=3)

    if any(v is None for v in params.values()):
        missing = [STAGE_LAB[l] for l, v in params.items() if v is None]
        ax.text(0.98, 0.96, f"n<{MIN_N}: " + ", ".join(missing),
                transform=ax.transAxes, va="top", ha="right",
                fontsize=4.4, color="0.35",
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=1.0, pad=0.8))

    grey = [f"{STAGE_LAB[l]} n={int(p.loc[p.age_level == l, col].notna().sum())}"
            for l, v in params.items()
            if v is not None
            and p.loc[p.age_level == l, col].notna().sum() < MIN_N_INTERP]
    if grey:
        ax.text(0.98, 0.04, "grey: " + ", ".join(grey),
                transform=ax.transAxes, va="bottom", ha="right",
                fontsize=4.2, color="0.35",
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=1.0, pad=0.8))

    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=4.6, length=2, width=0.5, pad=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.55)
    if i == 0:
        ax.set_title(zone, fontsize=7.2, pad=4)

    # 面板字母：b1..g3，放左上角外侧，避开 y 刻度
    ax.text(-0.24, 1.06, f"{letter}{i + 1}", transform=ax.transAxes,
            fontsize=7.0, va="bottom", ha="left")


def main():
    fig, axes = plt.subplots(
        3, 6, figsize=(13.2, 5.45),
        gridspec_kw={"left": 0.052, "right": 0.995,
                     "top": 0.945, "bottom": 0.135,
                     "wspace": 0.46, "hspace": 0.46})

    for j, ((zone, _), letter) in enumerate(zip(ZONES, LETTERS)):
        p = pd.read_pickle(os.path.join(PREP, f"{zone}.pkl"))
        p = p.loc[p.keep_frac]

        for i, (col, mlabel) in enumerate(METRICS):
            draw_cell(axes[i, j], p, zone, i, letter, col, mlabel,
                      rows_out=FIT_ROWS)

    # 行标签：整行居中写在面板下方（与原图一致）
    fig.canvas.draw()
    for i, (_, mlabel) in enumerate(METRICS):
        bb = axes[i, 3].get_position()
        fig.text(0.5, bb.y0 - 0.045, mlabel, ha="center", va="top",
                 fontsize=7.0)

    # 图例：Young → Overmature 色阶
    handles = [plt.Line2D([], [], color=COLORS[k - 1], lw=1.6,
                          label=STAGE_LAB[k]) for k in (1, 2, 3, 4, 5)]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               frameon=False, fontsize=7.0, handlelength=1.6,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.005))

    out_png = os.path.join(FIG, "Fig2_panels_current.png")
    out_pdf = os.path.join(FIG, "Fig2_panels_current.pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)

    # ---- 参数表 ----
    tab = pd.DataFrame(FIT_ROWS)
    cols = ["zone", "age_level", "stage", "metric", "n", "n_components",
            "aic", "bic",
            "mean_1", "std_1", "weight_1",
            "mean_2", "std_2", "weight_2",
            "mean_3", "std_3", "weight_3",
            "weighted_mean", "weighted_sd", "note"]
    tab = tab.reindex(columns=cols)
    tab_path = os.path.join(TAB, "fig2_gmm_params_primary.csv")
    tab.to_csv(tab_path, index=False, encoding="utf-8")

    # ---- 与旧拟合对比（可选；旧拟合 CSV 不在仓库内） ----
    old_csv = os.environ.get("FOREST_OLD_FIT_CSV")
    if old_csv and os.path.exists(old_csv):
        old = pd.read_csv(old_csv)
        old_metric = {"growing": "GSL", "greenup": "SOS − Vernal Equinox",
                      "dormancy": "EOS − Autumnal Equinox"}
        old["metric"] = old["stage"].map(old_metric)
        old["zone"] = old["area"].map({
            "Cold temperature zone": "CTZ", "Plateau climate zone": "PZ",
            "Mid-temperature zone": "MTZ", "Warm temperature zone": "WTZ",
            "Sub-tropical zone": "STZ", "Tropical zone": "TZ"})
        merged = tab.merge(old[["zone", "age_level", "metric", "mean_all"]],
                           on=["zone", "age_level", "metric"], how="left",
                           suffixes=("", "_old"))
        merged["diff"] = merged["weighted_mean"] - merged["mean_all"]
        print("旧拟合 vs 新拟合（加权均值，d）")
        print(merged.pivot_table(index="zone", columns="metric", values="diff",
                                 aggfunc=lambda s: np.nanmax(np.abs(s))).round(2).to_string())
        print(f"\nmax |diff| = {merged['diff'].abs().max():.2f} d")
    else:
        print("跳过旧拟合对比（设置 FOREST_OLD_FIT_CSV 可启用）")

    print("\nn_components by zone (mean over 5 stages × 3 metrics):")
    print(tab.groupby("zone")["n_components"].mean().round(2).to_string())
    print(f"\nn<{MIN_N} groups:", tab.loc[tab["n"].fillna(0) < MIN_N,
                                   ["zone", "stage", "metric", "n"]].to_dict("records"))
    print(f"\nwrote {tab_path}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
