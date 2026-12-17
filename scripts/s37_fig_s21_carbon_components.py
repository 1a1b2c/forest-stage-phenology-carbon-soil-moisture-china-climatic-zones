# -*- coding: utf-8 -*-
"""S37 — Fig. S21：SOC / AGBC / BGBC 与 SSM 的组分曲线（R2-7 §E）。

3 行（组分）× 6 列（区），每格 5 条 stage 曲线，**参数与 Fig. 5 完全一致**：
LOWESS frac = 0.6、三组每区共用同一共同 SSM 范围、50 km 块 bootstrap B = 200、
每格抽样上限 5000、n < 100 灰显。

实现上只和 s06 有两处不同：
1. 被拟合的 y 换成 `SOC_tC/ha`、`AGBC`、`BGBC`；
2. 三个组分**共用同一套 bootstrap 重采样索引**（像元相同、只是 y 不同），
   这样三条曲线的区间是同一批块带来的，可以直接比较"谁更陡/谁更平"，
   而不会把不同的抽样噪声误当成组分差异。

共同范围仍由 `TC` 有效且 `soil_humid > 0` 的像元定义（与 s06 一致），
不随组分变化——否则三个组分会在不同区间上比较。

输出：
  out/fig5/component_curves_<zone>_primary.npz   曲线与 bootstrap
  out/fig5/component_hsp_primary.csv              每格 n 与曲线高度 H（仅描述）
  out/figures/FigS21_component_curves.{png,pdf}
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
FIG5 = os.path.join(REV_ROOT, "out", "fig5")
OUT = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(OUT, exist_ok=True)

RULE = os.environ.get("S37_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
# 2026-11-02：图面统一写 Half-mature / Near-mature；STAGE 仍是 CSV 的 stage 列值，不动。
SLAB = {k: v.replace("HalfMature", "Half-mature").replace("NearMature", "Near-mature")
        for k, v in STAGE.items()}
COMP = [("SOC", "SOC_tC/ha", "Mg C ha$^{-1}$"),
        ("AGBC", "AGBC", "Mg C ha$^{-1}$"),
        ("BGBC", "BGBC", "Mg C ha$^{-1}$")]
FRAC = 0.6
CAP = 5000
B = 200
SEED = 20261020
BLOCK = 50000.0
MIN_N = 100
MIN_FIT = 30
GRID = 200
COLORS = {1: "#bdd7e7", 2: "#6baed6", 3: "#3182bd", 4: "#08519c", 5: "#08306b"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.6, "savefig.dpi": 600})


def fit_curve(x, y, grid):
    s = lowess(y, x, frac=FRAC, return_sorted=True)
    return np.interp(grid, s[:, 0], s[:, 1])


def main():
    rng = np.random.RandomState(SEED)
    curves_all, hsp = {}, []
    t_all = time.time()
    for code in CODES:
        d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        # 共同范围由 TC 与 SSM 共同有效的像元决定（与 s06 同一规则）
        d = d[d["TC"].notna() & (d["soil_humid"] > 0) & (d["TC"] > 0)]
        _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
        d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))
        lo, hi = -np.inf, np.inf
        for lvl, g in d.groupby("age_level"):
            q = g["soil_humid"].quantile([0.02, 0.98]).values
            lo, hi = max(lo, q[0]), min(hi, q[1])
        grid = np.linspace(lo, hi, GRID)
        print(f"{code}: common SSM {lo:.3f}–{hi:.3f} n={len(d)}", flush=True)

        blob = {"grid": grid, "common_lo": lo, "common_hi": hi}
        for lvl, g in d.groupby("age_level"):
            if len(g) < MIN_FIT:
                continue
            # ---- 与 s06 相同的按块分层抽样 ----
            if len(g) > CAP:
                frac = CAP / len(g)
                idx = []
                for b, gg in g.groupby("_blk"):
                    m = max(1, int(round(len(gg) * frac)))
                    idx.append(rng.choice(gg.index.values, min(m, len(gg)),
                                          replace=False))
                idx = np.concatenate(idx)
                if len(idx) > CAP:
                    idx = rng.choice(idx, CAP, replace=False)
                s = g.loc[idx]
            else:
                s = g
            xv = s["soil_humid"].values
            blk = s["_blk"].values
            ub = np.unique(blk)
            pos = {b: np.where(blk == b)[0] for b in ub}
            # 一次生成全部 bootstrap 索引，三个组分共用
            boot_idx = []
            for _ in range(B):
                pick = rng.choice(ub, len(ub), replace=True)
                ii = np.concatenate([pos[b] for b in pick])
                if len(ii) >= MIN_FIT:
                    boot_idx.append(ii)

            for name, col, unit in COMP:
                ok = s[col].notna().values
                yv = s[col].values
                yc = fit_curve(xv[ok], yv[ok], grid)
                boots = np.array([fit_curve(xv[ii[ok[ii]]], yv[ii[ok[ii]]], grid)
                                  for ii in boot_idx])
                H = float(np.trapz(yc, grid) / (grid[-1] - grid[0]))
                blob[f"y_{lvl}_{name}"] = yc
                blob[f"boot_{lvl}_{name}"] = boots
                hsp.append(dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                                component=name, n=len(g), n_fit=int(ok.sum()),
                                n_blocks=len(ub), common_lo=lo, common_hi=hi,
                                H=H, H_lo=float(np.percentile(
                                    [np.trapz(b, grid) / (grid[-1] - grid[0])
                                     for b in boots], 2.5)),
                                H_hi=float(np.percentile(
                                    [np.trapz(b, grid) / (grid[-1] - grid[0])
                                     for b in boots], 97.5)),
                                grey=len(g) < MIN_N))
                print(f"   {STAGE[int(lvl)]:11s} {name:4s} n={len(g):6d} "
                      f"H={H:7.2f}  ({time.time()-t_all:.0f}s)", flush=True)
            blob[f"grey_{lvl}"] = len(g) < MIN_N
            blob[f"n_{lvl}"] = len(g)
        np.savez_compressed(os.path.join(FIG5, f"component_curves_{code}_{RULE}.npz"),
                            **blob)
    h = pd.DataFrame(hsp)
    h.to_csv(os.path.join(FIG5, f"component_hsp_{RULE}.csv"), index=False)

    # ---------------- 图：3 行 × 6 列 ----------------
    fig, axes = plt.subplots(3, 6, figsize=(15.0, 7.4),
                             gridspec_kw=dict(hspace=0.32, wspace=0.30))
    for j, code in enumerate(CODES):
        z = np.load(os.path.join(FIG5, f"component_curves_{code}_{RULE}.npz"))
        grid = z["grid"]
        for i, (name, col, unit) in enumerate(COMP):
            ax = axes[i, j]
            for lvl in (1, 2, 3, 4, 5):
                k = f"y_{lvl}_{name}"
                if k not in z:
                    continue
                y = z[k]
                bt = z[f"boot_{lvl}_{name}"]
                band = np.percentile(bt, [2.5, 97.5], axis=0)
                ax.fill_between(grid, band[0], band[1], color=COLORS[lvl],
                                alpha=0.16, lw=0)
                ax.plot(grid, y, color=COLORS[lvl], lw=0.9,
                        label=f"{SLAB[lvl]} (n={int(z[f'n_{lvl}']):,})")
            ax.set_xlim(grid[0], grid[-1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2, labelsize=5.5)
            if j == 0:
                ax.set_ylabel(f"{name} ({unit})", fontsize=6.5)
            if i == 0:
                ax.set_title(code, fontsize=8)
            if i == 2:
                ax.set_xlabel("SSM (m$^3$ m$^{-3}$)", fontsize=6)
    axes[0, 0].legend(fontsize=4.2, frameon=False, loc="best",
                      handlelength=1.0, borderaxespad=0.1)
    fig.suptitle("Carbon components against surface soil moisture "
                 "(LOWESS span 0.6; 95 % block-bootstrap band, B = 200)",
                 fontsize=9, y=0.995)
    fig.text(0.01, 0.005,
             "Rows: SOC, AGBC and BGBC; columns: climatic zones. Curves are "
             "restricted to the within-zone common SSM range defined by the "
             "TC-valid pixels (identical to Fig. 5). The three components share "
             # 2026-10-26（S96）：删掉内部 QA 标记
             "the same bootstrap resamples within a stage.",
             fontsize=5.6, color="0.35")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"FigS21_component_curves.{ext}"),
                    bbox_inches="tight")
    print("saved FigS21; rows =", len(h),
          " total %.1f min" % ((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()
