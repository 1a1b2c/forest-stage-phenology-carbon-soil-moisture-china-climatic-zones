# -*- coding: utf-8 -*-
"""R2-2 D3 —— A：阶段 + 起源 + 地形的联合调整（Gate 2：衰减比）。

方案 §4。三个嵌套模型，同一区、同一因变量：
    M0  y ~ C(age_level)                                   未调整
    M1  y ~ C(age_level) + 地形样条                         仅地形
    M2  y ~ C(age_level) + p_planted + 地形样条             联合调整

估计：statsmodels OLS + patsy 样条；cluster-robust SE（50 km 块）。
对比量：协变量取中位数时的 stage 边际均值，相对 mature（level 4）的差。
衰减比 = (M2 差 − M0 差) / M0 差。

森林类型（MCD12Q1）**不进入模型**：东瓦片在 lat>52°N 全为 0（GEE 导出截断
在 51.998°N），整体覆盖率 9–38 % 且随 stage 强烈差异（见 LOG），放进去只会
把 stage 差异和覆盖差异混在一起。表里保留 `ft_cov` 供文字说明。

Gate 1：区内 Spearman ρ(age_level, p_planted)，|ρ| > 0.7 → 该区标
`composite_gradient`，M2 的 stage 系数不单独解释。

输出
----
out/A_joint_<rule>.csv          每区 x stage x target 的三种模型对比 + 衰减比
out/A_gate2_<rule>.csv          每区 x target 的 Gate 2 判定
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV_ROOT, "out", "r2_2")

TARGETS = ["growing", "greenup", "dormancy"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
REF = 4
BLOCK = 50000.0
# 方案原写 `bs(sin_aspect,4) + bs(cos_aspect,4)`。实测该组合在**六个区全部**
# 秩亏（8 列秩 7）：(sin, cos) 落在单位圆这条闭合一维曲线上，两组 B 样条基
# 之间存在精确线性相关。后果是 cluster-robust 协方差不再正定——STZ 的对比
# 标准误被放大到 ±10^6 量级。坡向在全数据上是标准谐波响应，改用
# sin/cos 各一个线性项（六区均满秩），并保留 fit() 里的秩断言。
TERRAIN = "bs(dem, df=5) + bs(slope, df=5) + np.sin(asp) + np.cos(asp)"


def prep(d):
    d = d[d[KEEP]].copy()
    d["p_planted"] = d["frac_planted_native"]
    # 这里**不**过滤 p_planted：全样本的未调整基准要保留 origin 缺测像元，
    # 否则 dfull == dy，"样本选择效应"与"调整效应"就分不开了。
    d["asp"] = np.deg2rad(d["aspect"].astype(float))
    # patsy 的 bs() 用 np.percentile 定结点：只要有一行 NaN，全部结点变 NaN、
    # 整个样条基对所有行都是 NaN，NAAction 就把整区丢光（STZ 1 个 dem 缺测即触发）。
    # 因此在进入 patsy 之前先做完整案例过滤。
    d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["asp"])]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def fit(formula, d, y):
    f = f"{y} ~ {formula}"
    yv, X = patsy.dmatrices(f, d, return_type="dataframe")
    r = np.linalg.matrix_rank(np.asarray(X))
    if r < X.shape[1]:
        raise ValueError(f"设计矩阵秩亏：{X.shape[1]} 列，秩 {r}（{f[:40]}）")
    m = sm.OLS(np.asarray(yv).ravel(), X).fit(
        cov_type="cluster", cov_kwds={"groups": d["_blk"].values}, use_t=True)
    return m, X


def stage_contrasts(m, X, med, levels):
    """协变量取中位数时，各 stage 相对 REF 的边际差与 95 % CI。"""
    rows = []
    for lv in levels:
        rows.append(dict(age_level=lv, dem=med["dem"], slope=med["slope"],
                         asp=med["asp"], p_planted=med["p_planted"]))
    prof = pd.DataFrame(rows)
    Xp = patsy.build_design_matrices([X.design_info], prof)[0]
    beta = np.asarray(m.params)
    V = np.asarray(m.cov_params())
    ref = levels.index(REF)
    out = {}
    for i, lv in enumerate(levels):
        if lv == REF:
            out[lv] = (0.0, 0.0, 0.0)
            continue
        c = np.zeros(Xp.shape[1])
        c += Xp[i]
        c -= Xp[ref]
        est = float(c @ beta)
        se = float(np.sqrt(c @ V @ c))
        out[lv] = (est, est - 1.96 * se, est + 1.96 * se)
    return out


def stage_partial_r2(m2, d, y):
    """M2 中 stage 的偏 R²：R²(M2) − R²(去掉 stage 的 M2)。"""
    f_full = f"{y} ~ C(age_level) + p_planted + {TERRAIN}"
    f_no = f"{y} ~ p_planted + {TERRAIN}"
    yv, Xf = patsy.dmatrices(f_full, d, return_type="dataframe")
    _, Xn = patsy.dmatrices(f_no, d, return_type="dataframe")
    mf = sm.OLS(np.asarray(yv).ravel(), Xf).fit()
    mn = sm.OLS(np.asarray(yv).ravel(), Xn).fit()
    return float(mf.rsquared - mn.rsquared)


def main():
    rows, gates = [], []
    allz = pd.read_pickle(os.path.join(OUT, f"r2_2_table_{RULE}.pkl"))
    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        d = prep(allz[allz.zone == code])
        lvls = sorted(d["age_level"].unique().tolist())
        if REF not in lvls or len(lvls) < 2:
            print(f"{code}: 有效 stage 不足 {lvls}")
            continue
        rho = spearmanr(d["age_level"], d["p_planted"], nan_policy="omit").correlation
        composite = abs(rho) > 0.7
        print(f"\n{code}: n={len(d)} stages={lvls} rho(stage,p_planted)={rho:+.3f}"
              f"{'  [composite_gradient]' if composite else ''}", flush=True)

        for y in TARGETS:
            # 三个模型必须用同一批像元，否则衰减比会把"换样本"算成"换模型"
            dy = d[np.isfinite(d[y]) & np.isfinite(d["p_planted"])].copy()
            if len(dy) < 200:
                continue
            med = dy[["dem", "slope", "p_planted", "asp"]].median()
            # 参照：全样本（不要求 origin 有效）的未调整差，用来区分
            # "调整的效果" 与 "样本从全样本缩到 origin 有效子样本的效果"
            dfull = d[np.isfinite(d[y])]
            m0f, X0f = fit("C(age_level)", dfull, y)
            c0f = stage_contrasts(m0f, X0f, med, lvls)

            m0, X0 = fit("C(age_level)", dy, y)
            m1, X1 = fit(f"C(age_level) + {TERRAIN}", dy, y)
            m2, X2 = fit(f"C(age_level) + p_planted + {TERRAIN}", dy, y)
            c0 = stage_contrasts(m0, X0, med, lvls)
            c1 = stage_contrasts(m1, X1, med, lvls)
            c2 = stage_contrasts(m2, X2, med, lvls)
            pr2 = stage_partial_r2(m2, dy, y)
            print(f"  {y:9s} n={len(dy):6d} R2 {m0.rsquared:.3f}/{m1.rsquared:.3f}/"
                  f"{m2.rsquared:.3f}  stage partial R2={pr2:.4f}  "
                  f"beta_planted={m2.params.get('p_planted', np.nan):+.3f}")
            for lv in lvls:
                if lv == REF:
                    continue
                e0, l0, h0 = c0[lv]
                e1, l1, h1 = c1[lv]
                e2, l2, h2 = c2[lv]
                ef, lf, hf = c0f[lv]
                # 衰减比只在"未调整效应本身站得住"时有意义：|e0| < 2 d 或
                # 未调整 CI 已跨 0 时，分母接近噪声，比值可以上千（实测 −1039），
                # 不能当作"调整放大了一千倍"来解读。
                att_valid = bool(abs(e0) >= 2.0 and not (l0 <= 0 <= h0))
                att = (e2 - e0) / e0 if att_valid else np.nan
                flip = bool(np.sign(e2) != np.sign(e0))
                stable = bool(att_valid and (not flip) and abs(att) <= 0.3
                              and not (l2 <= 0 <= h2))
                rows.append(dict(
                    zone=code, target=y, stage=STAGE.get(lv, lv), age_level=lv, n=len(dy),
                    n_full=len(dfull),
                    rho_stage_planted=rho, composite=composite,
                    diff_unadj_full=ef, lo_unadj_full=lf, hi_unadj_full=hf,
                    diff_unadj=e0, lo_unadj=l0, hi_unadj=h0,
                    diff_terrain=e1, lo_terrain=l1, hi_terrain=h1,
                    diff_adj=e2, lo_adj=l2, hi_adj=h2,
                    attenuation=att, att_valid=att_valid, stable=stable,
                    sign_flip=flip,
                    ci_crosses_zero=bool(l2 <= 0 <= h2),
                    stage_partial_R2=pr2,
                    beta_planted=float(m2.params.get("p_planted", np.nan)),
                    beta_planted_p=float(m2.pvalues.get("p_planted", np.nan)),
                    r2_unadj=m0.rsquared, r2_terrain=m1.rsquared, r2_adj=m2.rsquared,
                ))
            mine = [r for r in rows if r["zone"] == code and r["target"] == y]
            val = [r for r in mine if r["att_valid"]]
            atts = np.array([abs(r["attenuation"]) for r in val], float)
            gates.append(dict(
                zone=code, target=y, n=len(dy), rho_stage_planted=rho,
                composite=composite,
                n_contrasts=len(mine), n_att_valid=len(val),
                median_abs_attenuation=float(np.median(atts)) if len(atts) else np.nan,
                n_lt30=int((atts < 0.3).sum()),
                n_30_60=int(((atts >= 0.3) & (atts <= 0.6)).sum()),
                n_gt60=int((atts > 0.6).sum()),
                n_sign_flip=int(sum(bool(r["sign_flip"]) for r in val)),
                n_stable=int(sum(bool(r["stable"]) for r in mine)),
                stage_partial_R2=pr2))

    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(OUT, f"A_joint_{RULE}.csv"), index=False)
    g = pd.DataFrame(gates)
    g.to_csv(os.path.join(OUT, f"A_gate2_{RULE}.csv"), index=False)
    print("\n== Gate 2 ==")
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
