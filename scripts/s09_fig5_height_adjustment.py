# -*- coding: utf-8 -*-
"""S09 — Fig. 5 的高度 H 在协变量调整前后是否改变（R2-8 §E）。

审稿人要求"adjust for climatic, edaphic and forest-type differences"。

本脚本能做的与不能做的
----------------------
* **气候**：已由 zone 分层控制（每个区单独拟合）。
* **地形**：dem / slope / aspect（自然三次样条）。
* **起源**：`frac_planted_native`（R2-2 从 1 km 2020 天然/人工图按 3×3 面积加权重算）。
* **林型**：MCD12Q1 2019 **不做**——东瓦片在 lat>52°N 全为 0，整体覆盖 9–38 %
  且随 stage 强烈差异（CTZ Young 0.0 % vs Overmature 71.5 %），放进模型只会把
  stage 差异和覆盖差异混在一起。这一点必须写进 Limitations。
* **土壤质地（edaphic）**：本数据没有 SoilGrids 黏粒含量，用 dem/slope 作代理，
  在 Limitations 明确说明（方案 §E 允许）。

做法
----
对每个 zone × stage **单独**拟合（不在 stage 之间合并，避免把 stage 信号
当协变量吸收掉）：
    M_raw: log(TC) ~ cr(ssm, 4)
    M_adj: log(TC) ~ cr(ssm, 4) + cr(dem, 4) + cr(slope, 4) + sin(asp) + cos(asp) + p_planted
两个模型用**同一批完整案例**（都要 p_planted），所以 H_adj − H_raw 是纯粹的
"调整效应"，不含样本选择效应。在共同水分网格上取预测值、exp 回原尺度后积分求 H。

判定（方案 §E）：调整前后 H 的排序若改变 → raw 与 adjusted 同时报，降低结论强度。

输出
----
out/fig5/H_adjust_<rule>.csv     每区的 H_raw / H_adj / ΔH / 排序变动
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = os.environ.get("S09_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "fig5")
os.makedirs(OUT, exist_ok=True)
TABLE = os.path.join(REV_ROOT, "..", "R2_2_分析", "out", f"r2_2_table_{RULE}.pkl")

CODES = os.environ.get("S09_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
BLOCK = 50000.0
B = 200
SEED = 20261020
GRID = 200
MIN_N = 100
CR = "cr({}, df=4, constraints='center')"
TERRAIN = f"{CR.format('dem')} + {CR.format('slope')} + np.sin(asp) + np.cos(asp)"


def load(code):
    d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
    d = d[d[KEEP]].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d = d[d["TC"].notna() & (d["TC"] > 0) & (d["soil_humid"] > 0)]
    d["ssm"] = d["soil_humid"].astype(float)
    d["asp"] = np.deg2rad(d["aspect"].astype(float))
    d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["asp"])]
    t = pd.read_pickle(TABLE)
    t = t[t.zone == code][["FID", "frac_planted_native"]]
    d = d.merge(t, on="FID", how="left")
    d["p_planted"] = d["frac_planted_native"]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def design(dsub, adjusted):
    """一次性建好设计矩阵与预测矩阵；bootstrap 只重解、不重建。

    patsy 的 dmatrices 在 30k 行上要几百毫秒，放进 200 次 bootstrap × 2 个模型
    就是几十分钟；而样条基在重抽样本下保持不变（结点由全样本定），所以完全
    可以只算一次。
    """
    dd = dsub.copy()
    dd["y"] = np.log(dd["TC"].values)
    f = "y ~ " + CR.format("ssm")
    if adjusted:
        f += f" + {TERRAIN} + p_planted"
    yv, X = patsy.dmatrices(f, dd, return_type="dataframe")
    return np.asarray(yv).ravel(), np.asarray(X), X.design_info


def predict_matrix(dinfo, grid, med, adjusted):
    prof = pd.DataFrame(dict(ssm=grid))
    if adjusted:
        prof["dem"] = med["dem"]
        prof["slope"] = med["slope"]
        prof["asp"] = med["asp"]
        prof["p_planted"] = med["p_planted"]
    return np.asarray(patsy.build_design_matrices([dinfo], prof)[0])


def H_from(Xp, grid, beta):
    yc = np.exp(Xp @ beta)
    return float(np.trapz(yc, grid) / (grid[-1] - grid[0]))


def main():
    rng = np.random.RandomState(SEED)
    rows = []
    for code in CODES:
        d = load(code)
        lo, hi = -np.inf, np.inf
        for lv, g in d.groupby("age_level"):
            q = g["ssm"].quantile([0.02, 0.98]).values
            lo, hi = max(lo, q[0]), min(hi, q[1])
        grid = np.linspace(lo, hi, GRID)
        print(f"\n{code}: n={len(d)} common ssm {lo:.3f}-{hi:.3f}", flush=True)

        for lv, g in d.groupby("age_level"):
            g = g[np.isfinite(g["p_planted"])]
            if len(g) < MIN_N:
                print(f"   {STAGE.get(int(lv), lv):11s} n_origin={len(g)} < {MIN_N}，跳过")
                continue
            med = g[["dem", "slope", "asp", "p_planted"]].median()
            y_raw, X_raw, info_raw = design(g, adjusted=False)
            y_adj, X_adj, info_adj = design(g, adjusted=True)
            Xp_raw = predict_matrix(info_raw, grid, med, False)
            Xp_adj = predict_matrix(info_adj, grid, med, True)
            b_raw = np.linalg.lstsq(X_raw, y_raw, rcond=None)[0]
            b_adj = np.linalg.lstsq(X_adj, y_adj, rcond=None)[0]
            h_raw = H_from(Xp_raw, grid, b_raw)
            h_adj = H_from(Xp_adj, grid, b_adj)

            # 块 bootstrap：给 ΔH 的 95 % 区间
            blk = g["_blk"].values
            ub = np.unique(blk)
            pos = {b: np.where(blk == b)[0] for b in ub}
            deltas = []
            for _ in range(B):
                pick = rng.choice(ub, len(ub), replace=True)
                ii = np.concatenate([pos[b] for b in pick])
                br = np.linalg.lstsq(X_raw[ii], y_raw[ii], rcond=None)[0]
                ba = np.linalg.lstsq(X_adj[ii], y_adj[ii], rcond=None)[0]
                deltas.append(H_from(Xp_adj, grid, ba) - H_from(Xp_raw, grid, br))
            a = np.array(deltas, float)
            rows.append(dict(zone=code, stage=STAGE.get(int(lv), lv), age_level=int(lv),
                             n_origin=len(g), H_raw=h_raw, H_adj=h_adj,
                             dH=h_adj - h_raw,
                             dH_lo=float(np.percentile(a, 2.5)) if len(a) else np.nan,
                             dH_hi=float(np.percentile(a, 97.5)) if len(a) else np.nan,
                             p_planted_med=float(med["p_planted"]),
                             sign_flip_ok=bool(np.sign(h_adj - h_raw) != 0)))
            print(f"   {STAGE.get(int(lv), lv):11s} n={len(g):6d} "
                  f"H_raw={h_raw:7.1f} H_adj={h_adj:7.1f} dH={h_adj-h_raw:+7.1f}", flush=True)

        sub = pd.DataFrame([r for r in rows if r["zone"] == code])
        if len(sub) >= 3:
            from scipy.stats import spearmanr
            rho = spearmanr(sub["H_raw"], sub["H_adj"]).correlation
            top_raw = sub.loc[sub["H_raw"].idxmax(), "stage"]
            top_adj = sub.loc[sub["H_adj"].idxmax(), "stage"]
            print(f"   -> 排序 Spearman ρ = {rho:.2f}；最高 H 的 stage："
                  f"{top_raw} -> {top_adj}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"H_adjust_{RULE}.csv"), index=False)
    print("\n== 每区排序一致性 ==")
    from scipy.stats import spearmanr
    for code, sub in out.groupby("zone"):
        rho = spearmanr(sub["H_raw"], sub["H_adj"]).correlation
        print(f"{code}: ρ={rho:+.2f}  top {sub.loc[sub['H_raw'].idxmax(),'stage']} -> "
              f"{sub.loc[sub['H_adj'].idxmax(),'stage']}")


if __name__ == "__main__":
    main()
