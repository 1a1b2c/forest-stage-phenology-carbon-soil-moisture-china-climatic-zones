# -*- coding: utf-8 -*-
"""R2-2 D4 —— D：林龄图不确定性（Gate 3：稳定性）。

方案 §5。两条独立的扰动路径：

1. **边界剔除**：剔除距任一 stage 阈值 ±10 年的像元，重拟合
   `y ~ 0 + C(age_level) + 地形`，看 stage 对比是否改变。
   这一条检验的是"阈值附近的分类错误最可能发生，去掉它们结论还在不在"。

2. **扰动重分**：`age* = age + N(0, σ_resid)`，按**原阈值**重分 stage，
   重复 100 次；每区固定抽 200k 像元控制耗时；记录 stage 对比的 5–95 % 区间。
   σ_resid = SD(age) × sqrt(1 − R²)，R² 取 0.51 与 0.63 两个边界（方案给定），
   因此每区有两个 σ，分别在各自小区间里跑。

阈值（方案 §0，已核：`np.digitize(age, TH)` 对六区 age_level 复现率 1.0000）：
    CTZ 26/51/81/121   MTZ 21/46/71/101   WTZ 16/36/56/86
    STZ 11/26/46/71    TZ 6/16/31/51      PZ 21/41/71/101

估计：stage 用**无截距哑变量**（5 个哑变量），系数即"协变量取中位数时的
stage 均值"，对比量 = β_k − β_mature，无需再做 profile 预测。

Gate 3：若 5–95 % 区间跨 0，或边界剔除后符号翻转 → 降为"方向性证据"。

输出
----
out/D_boundary_<rule>.csv     边界剔除前后的 stage 对比
out/D_perturb_<rule>.csv      扰动重分的 5–95 % 区间
out/D_gate3_<rule>.csv        每区 x target 的 Gate 3 判定
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV_ROOT, "out", "r2_2")

TH = {"CTZ": [26, 51, 81, 121], "MTZ": [21, 46, 71, 101], "WTZ": [16, 36, 56, 86],
      "STZ": [11, 26, 46, 71], "TZ": [6, 16, 31, 51], "PZ": [21, 41, 71, 101]}
TARGETS = ["growing", "greenup", "dormancy"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
REF = 4
BLOCK = 50000.0
BAND = 10.0            # ±10 年边界带（方案原定，绝对带宽）
# 绝对 ±10 年在阈值密集的区会吃掉大半样本（实测 WTZ 90.6 %、STZ 93.1 %），
# 此时"敏感性检验"实际上换了一个总体。因此并列跑一条按相邻阈值间距缩放的
# 带宽：band = 25 % × 该阈值两侧较小间距，上限仍是 10 年。
BAND_FRAC = 0.25
R2_LO, R2_HI = 0.51, 0.63
N_REP = 100
N_SAMPLE = 200_000
SEED = 20261020
TERRAIN = "bs(dem, df=5) + bs(slope, df=5) + np.sin(asp) + np.cos(asp)"


def prep(d):
    d = d[d[KEEP]].copy()
    d["asp"] = np.deg2rad(d["aspect"].astype(float))
    # patsy 的 bs() 用 np.percentile 定结点，一行 NaN 就让整个样条基失效
    d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["asp"])]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def contrasts(beta, levels, ref=REF):
    """无截距哑变量下，β_k − β_ref（β 按 levels 顺序排列）。"""
    pos = {lv: i for i, lv in enumerate(levels)}
    if ref not in pos:
        return {lv: np.nan for lv in levels}
    out = {}
    for lv in levels:
        out[lv] = np.nan if lv == ref else float(beta[pos[lv]] - beta[pos[ref]])
    return out


def fit_sm(d, y):
    """statsmodels 版：给边界剔除用，带 50 km 块 cluster-robust SE。"""
    f = f"{y} ~ 0 + C(age_level) + {TERRAIN}"
    yv, X = patsy.dmatrices(f, d, return_type="dataframe")
    m = sm.OLS(np.asarray(yv).ravel(), X).fit(
        cov_type="cluster", cov_kwds={"groups": d["_blk"].values}, use_t=True)
    names = list(X.columns)
    # `0 + C(...)` 下方差分析列名是 `C(age_level)[1]`，有截距时是 `[T.2]`；
    # 两种都要能认。
    levels = []
    for n in names:
        if n.startswith("C(age_level)["):
            levels.append(int(n.split("[")[1].rstrip("]").lstrip("T.")))
    beta = np.asarray(m.params)[:len(levels)]
    V = np.asarray(m.cov_params())[:len(levels), :len(levels)]
    if REF not in levels:
        # 剔除带太宽时参照组可能整段消失（TZ 的 abs±10 只剩 2.8 % 样本）
        return {lv: (np.nan, np.nan, np.nan) for lv in levels}
    out = {}
    for lv in levels:
        if lv == REF:
            out[lv] = (0.0, 0.0, 0.0)
            continue
        c = np.zeros(len(levels))
        c[levels.index(lv)] += 1
        c[levels.index(REF)] -= 1
        est = float(c @ beta)
        se = float(np.sqrt(max(c @ V @ c, 0.0)))
        out[lv] = (est, est - 1.96 * se, est + 1.96 * se)
    return out


def main():
    rng = np.random.RandomState(SEED)
    allz = pd.read_pickle(os.path.join(OUT, f"r2_2_table_{RULE}.pkl"))
    bnd_rows, pert_rows, gates = [], [], []

    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        d = prep(allz[allz.zone == code])
        th = TH[code]
        # ---- σ_resid：SD(age) × sqrt(1−R²) ----
        sd_age = float(d["age"].std(ddof=1))
        sig_lo = sd_age * np.sqrt(1 - R2_HI)      # 大 R² → 小 σ
        sig_hi = sd_age * np.sqrt(1 - R2_LO)
        # 两种边界带
        def band_mask(widths):
            m = np.zeros(len(d), bool)
            for t, w in zip(th, widths):
                m |= np.abs(d["age"].values - t) < w
            return m

        abs_w = [BAND] * len(th)
        prop_w = []
        for i, t in enumerate(th):
            gaps = []
            if i > 0:
                gaps.append(t - th[i - 1])
            if i < len(th) - 1:
                gaps.append(th[i + 1] - t)
            prop_w.append(float(min(BAND, BAND_FRAC * min(gaps))))
        near_abs = band_mask(abs_w)
        near_prop = band_mask(prop_w)
        d_far_abs = d[~near_abs]
        d_far_prop = d[~near_prop]
        print(f"\n{code}: n={len(d)} SD(age)={sd_age:.1f} sigma={sig_lo:.1f}-{sig_hi:.1f}"
              f"  abs±10 drops {100*near_abs.mean():.1f}%, "
              f"prop±{np.round(prop_w,1)} drops {100*near_prop.mean():.1f}%", flush=True)

        for y in TARGETS:
            full = d[np.isfinite(d[y])]
            cf = fit_sm(full, y)
            for rule, far_all, near, widths in (
                    ("abs10", d_far_abs, near_abs, abs_w),
                    ("prop", d_far_prop, near_prop, prop_w)):
                far = far_all[np.isfinite(far_all[y])]
                if len(far) < 200:
                    continue
                cfar = fit_sm(far, y)
                for lv in sorted(full["age_level"].unique()):
                    if lv == REF:
                        continue
                    lv = int(lv)
                    e0, l0, h0 = cf[lv]
                    if lv in cfar:          # 剔除后该 stage 可能整段消失
                        e1, l1, h1 = cfar[lv]
                    else:
                        e1 = l1 = h1 = np.nan
                    bnd_rows.append(dict(
                        zone=code, target=y, stage=STAGE.get(lv, lv), age_level=lv,
                        rule=rule, band=";".join(f"{w:.1f}" for w in widths),
                        n_full=len(full), n_boundary_excluded=len(far),
                        pct_dropped=100 * near.mean(),
                        diff_full=e0, lo_full=l0, hi_full=h0,
                        diff_excl=e1, lo_excl=l1, hi_excl=h1,
                        delta=e1 - e0,
                        sign_flip=bool(np.sign(e1) != np.sign(e0))
                        if np.isfinite(e1) and abs(e0) > 1e-9 else np.nan))

            # ---- 扰动重分：固定 200k 子样本，只换 stage 标签 ----
            if len(full) > N_SAMPLE:
                idx = rng.choice(full.index.values, N_SAMPLE, replace=False)
                s = full.loc[idx].copy()
            else:
                s = full.copy()
            # 地形设计矩阵在扰动中不变，算一次
            # 不加截距列：5 个 stage 哑变量之和恒为 1，已经张成常数项，
            # 再加截距会秩亏。
            T = patsy.dmatrix(TERRAIN, s, return_type="dataframe").values
            yv = s[y].values.astype(float)
            base_lvl = s["age_level"].values.astype(int)
            tiers = list(range(1, 6))
            for tag, sig in (("sigma_lo", sig_lo), ("sigma_hi", sig_hi)):
                acc = {lv: [] for lv in tiers if lv != REF}
                for _ in range(N_REP):
                    a = s["age"].values + rng.normal(0.0, sig, len(s))
                    # 夹到 1–5：扰动后越过最高阈值的老林仍是 Overmature，
                    # 不能落进不存在的第 6 类（CTZ 实测 age 最大 151 > 121）。
                    lvl = np.clip(np.digitize(a, th) + 1, 1, 5)
                    Dm = np.zeros((len(s), 5))
                    Dm[np.arange(len(s)), lvl - 1] = 1.0
                    X = np.column_stack([Dm, T])
                    beta = np.linalg.lstsq(X, yv, rcond=None)[0][:5]
                    for lv in acc:
                        acc[lv].append(beta[lv - 1] - beta[REF - 1])
                    if _ == 0:
                        churn = float((lvl != base_lvl).mean())
                for lv, v in acc.items():
                    a = np.array(v, float)
                    pert_rows.append(dict(
                        zone=code, target=y, stage=STAGE.get(lv, lv), age_level=lv,
                        sigma=tag, sigma_value=float(sig), n=len(s),
                        reclass_frac=churn,
                        diff_med=float(np.median(a)),
                        diff_p05=float(np.percentile(a, 5)),
                        diff_p95=float(np.percentile(a, 95)),
                        base=cf[lv][0]))

    b = pd.DataFrame(bnd_rows)
    p = pd.DataFrame(pert_rows)
    b.to_csv(os.path.join(OUT, f"D_boundary_{RULE}.csv"), index=False)
    p.to_csv(os.path.join(OUT, f"D_perturb_{RULE}.csv"), index=False)

    # ---- Gate 3 ----
    for (z, t, lv), g in p.groupby(["zone", "target", "age_level"]):
        bb = b[(b.zone == z) & (b.target == t) & (b.age_level == lv)]
        base = float(bb.diff_full.iloc[0]) if len(bb) else np.nan
        # 两条边界带规则都必须不翻转才算通过
        flips = bb.sign_flip.dropna()
        flip_any = bool(flips.any()) if len(flips) else np.nan
        crosses = bool(((g.diff_p05 <= 0) & (g.diff_p95 >= 0)).any())
        gates.append(dict(zone=z, target=t, stage=STAGE.get(int(lv), lv), age_level=int(lv),
                          base=base, sign_flip_boundary=flip_any,
                          n_rules_checked=int(len(flips)),
                          perturb_crosses_zero=crosses,
                          p05=float(g.diff_p05.min()), p95=float(g.diff_p95.max()),
                          stable=bool((not crosses) and (not flip_any))
                          if np.isfinite(base) and len(flips) else np.nan))
    g = pd.DataFrame(gates)
    g.to_csv(os.path.join(OUT, f"D_gate3_{RULE}.csv"), index=False)

    print("\n== Gate 3 ==")
    print(g.groupby(["zone", "target"])["stable"].agg(["sum", "count"]).to_string())
    print(f"\n全部稳定：{int(g.stable.sum())}/{len(g)}")


if __name__ == "__main__":
    main()
