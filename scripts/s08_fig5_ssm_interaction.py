# -*- coding: utf-8 -*-
"""S08 — stage × SSM 交互检验（R2-8 §D）+ 组分重复（§G）。

审稿人原话："test stage-by-SSM interactions"。方案 §D 的模型：
    log(TC) ~ stage + s(SSM, by = stage) + s(dem) + s(slope) + s(aspect_sin, aspect_cos)

这里用 patsy 的自然三次样条（`cr`）实现同一个模型空间，走普通最小二乘：
    可加模型  A: log(TC) ~ C(stage) + cr(ssm, 4) + 地形
    交互模型  I: log(TC) ~ C(stage) + cr(ssm, 4) + cr(ssm, 4):C(stage) + 地形
嵌套 F 检验 + ΔAIC。**n > 10⁴ 时 p 值几乎必然显著**，所以主输出是效应量：
共同范围内 SSM 每增加 0.05 时，各 stage 拟合 TC 的变化（%），
配 50 km 块 bootstrap B=200 的 95 % 区间。效应量与 p 值一起报，回复信里写
"statistically detectable but ecologically small" 或反之，不能只报 p。

§G：同一套流程对 TC 与 AGBC+BGBC 各跑一遍。R2-7 已证明 TC 的 85–98 % 是 SOC；
若交互只在 TC 出现而不在植被碳出现，必须写明这是 SOC 主导的空间格局。

口径与 S06/S07 一致：TC = `SOC_tC/ha+AGBC+BGBC`、QA `keep_frac`、2–98 分位共同范围、
50 km 块。TC 与 AGBC+BGBC 用**同一批像元**（两者都要求有效）。

输出
----
out/fig5/interaction_<rule>.csv    每区 x 组分：F、p、ΔAIC、各 stage 效应量 + CI
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = os.environ.get("S08_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "fig5")
os.makedirs(OUT, exist_ok=True)

CODES = os.environ.get("S08_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
BLOCK = 50000.0
B = 200
SEED = 20261020
STEP = 0.05                 # 效应量的 SSM 步长（方案 §D）
# patsy 的 `cr()` 默认每个样条项**自带一个截距列**（df=4 返回 5 列）。模型里
# 用 `0 + C(age_level)` 时 5 个 stage 哑变量已经张成常数项，三个 cr() 项各自的
# 截距就都成了冗余列（实测 19 列秩 16）。必须加 `constraints='center'` 把常数
# 从基里去掉。
CR = "cr({}, df=4, constraints='center')"
TERRAIN = f"{CR.format('dem')} + {CR.format('slope')} + np.sin(asp) + np.cos(asp)"
# 交互模型**不能**同时放 `cr(ssm)` 主效应和 `cr(ssm):C(stage)`：后者在参照
# 水平上的那组列与主效应完全重复。标准写法是"每个 stage 一套自己的 SSM 样条"，
# 可加模型则是"所有 stage 共用一套"——两者仍然嵌套。
ADD = f"0 + C(age_level) + {CR.format('ssm')} + {TERRAIN}"
INT = f"0 + C(age_level) + {CR.format('ssm')}:C(age_level) + {TERRAIN}"


def prep(code):
    d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
    d = d[d[KEEP]].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d["BIO"] = d["AGBC"] + d["BGBC"]
    d = d[d["TC"].notna() & (d["TC"] > 0) & (d["soil_humid"] > 0) & (d["BIO"] >= 0)]
    d["ssm"] = d["soil_humid"].astype(float)
    d["asp"] = np.deg2rad(d["aspect"].astype(float))
    d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["asp"])]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def build(d, y):
    """返回 (y, Xadd, Xint, design_info_int)。"""
    ya, Xa = patsy.dmatrices(f"{y} ~ {ADD}", d, return_type="dataframe")
    yi, Xi = patsy.dmatrices(f"{y} ~ {INT}", d, return_type="dataframe")
    for nm, X in (("ADD", Xa), ("INT", Xi)):
        r = np.linalg.matrix_rank(np.asarray(X))
        if r < X.shape[1]:
            raise ValueError(f"{nm} 设计矩阵秩亏：{X.shape[1]} 列，秩 {r}")
    return np.asarray(ya).ravel(), Xa.values, Xi.values, Xi.design_info


def effect(Xi, beta, dinfo, base):
    """各 stage 在**自己的**中位水分处，SSM 每 +STEP 的拟合 TC 变化（%）。

    不能在区级共同范围的下界统一取值：某些 stage 在该处几乎没有支撑，
    三次样条会外推（实测 TZ 曾给出 +614 % 并 overflow）。锚在各 stage 的
    中位水分上，既落在支撑内，也保持"每 +0.05"这个统一步长。
    """
    out = {}
    for lv, x0 in base.items():
        prof = pd.DataFrame(dict(
            age_level=[lv, lv], ssm=[x0, x0 + STEP],
            dem=[float(_MED["dem"])] * 2,
            slope=[float(_MED["slope"])] * 2,
            asp=[float(_MED["asp"])] * 2))
        Xp = patsy.build_design_matrices([dinfo], prof)[0]
        diff = float((Xp[1] - Xp[0]) @ beta)
        out[lv] = 100.0 * np.expm1(diff)
    return out


_MED = None


def main():
    global _MED
    rng = np.random.RandomState(SEED)
    rows = []
    t_all = time.time()
    for code in CODES:
        d = prep(code)
        if len(d) < 500:
            print(f"{code}: n={len(d)} 太少，跳过")
            continue
        lo = float(d["ssm"].quantile(0.02))
        hi = float(d["ssm"].quantile(0.98))
        levels = sorted(d["age_level"].astype(int).unique().tolist())
        print(f"\n{code}: n={len(d)} ssm 2-98% = {lo:.3f}-{hi:.3f}", flush=True)

        for comp, col in (("TC", "TC"), ("BIO", "BIO")):
            dd = d[np.isfinite(d[col]) & (d[col] > 0)].copy()
            _MED = dd[["dem", "slope", "asp"]].median()
            dd["y"] = np.log(dd[col].values)
            try:
                yv, Xa, Xi, dinfo = build(dd, "y")
            except Exception as e:
                print(f"  {comp}: 设计矩阵失败 {e}")
                continue
            ma = sm.OLS(yv, Xa).fit()
            mi = sm.OLS(yv, Xi).fit()
            df1 = int(mi.df_model - ma.df_model)
            df2 = int(len(dd) - mi.df_model)
            F = ((ma.ssr - mi.ssr) / df1) / (mi.ssr / df2)
            from scipy.stats import f as fdist
            p = float(fdist.sf(F, df1, df2))
            daic = float(mi.aic - ma.aic)
            # 每个 stage 的锚点：自身中位 SSM，夹在共同范围内并留出一个步长
            base = {}
            for lv in levels:
                med = float(dd.loc[dd.age_level == lv, "ssm"].median())
                base[lv] = float(np.clip(med, lo, hi - STEP))
            eff = effect(Xi, np.asarray(mi.params), dinfo, base)

            # 块 bootstrap：固定设计矩阵，只重抽块
            blk = dd["_blk"].values
            ub = np.unique(blk)
            pos = {b: np.where(blk == b)[0] for b in ub}
            boot = {lv: [] for lv in levels}
            for _ in range(B):
                pick = rng.choice(ub, len(ub), replace=True)
                ii = np.concatenate([pos[b] for b in pick])
                bta = np.linalg.lstsq(Xi[ii], yv[ii], rcond=None)[0]
                e = effect(Xi, bta, dinfo, base)
                for lv in levels:
                    boot[lv].append(e[lv])
            print(f"  {comp:3s} n={len(dd)} F={F:.2f} p={p:.2e} dAIC={daic:+.0f} "
                  f"交互效应 {min(eff.values()):+.1f} … {max(eff.values()):+.1f} %", flush=True)
            for lv in levels:
                a = np.array(boot[lv], float)
                rows.append(dict(zone=code, component=comp, stage=STAGE.get(lv, lv),
                                 age_level=lv, n=len(dd), F=float(F), df1=df1, df2=df2,
                                 p=p, dAIC=daic, r2_add=float(ma.rsquared),
                                 r2_int=float(mi.rsquared),
                                 effect_pct_per_step=eff[lv],
                                 eff_lo=float(np.percentile(a, 2.5)),
                                 eff_hi=float(np.percentile(a, 97.5)),
                                 ssm_lo=lo, ssm_hi=hi, step=STEP))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"interaction_{RULE}.csv"), index=False)
    print(f"\ndone in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main()
