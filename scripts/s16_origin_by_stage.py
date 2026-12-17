# -*- coding: utf-8 -*-
"""S16 — R3-15 §3F：zone × stage 的 origin 构成与 stage–origin 共线诊断。

R3-15 把三种混淆叠在一起：C1 范围限制、C2 起源/树种、C3 样本量。
S15 已处理 C1。本脚本处理 C2，并把 S15 用的"天然 / 人工"劈分改成**方案规定的阈值**。

origin 定义（方案 §2 与 R2-2 共用，不得改）
-------------------------------------------
    N_P_CN  = Cheng et al. (2024a) 1 km 天然/人工图，2 = natural，33 = planted
    -9999   = 缺失 → NaN，**不是 0**
    p_planted = clip((N_P_CN − 2) / 31, 0, 1)
分类阈值（方案 §3F）：natural < 0.1；mixed 0.1–0.9；planted > 0.9。

要回答的三个问题
----------------
1. 每个 zone × stage 的 natural / mixed / planted 构成与缺失率；
   缺失是否**集中在某些 stage**（若是，结论有偏，必须写明）。
2. stage 与 p_planted 的相关：Spearman |ρ| > 0.7 视为强共线，
   则该区只能在 natural-only 子集内比较 stage。
3. natural-only 之后每格还剩多少样本（< 500 的格不能单独下结论）。

输出
----
out/origin/origin_by_stage_primary.csv
out/origin/origin_collinearity_primary.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S16_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "origin")
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S16_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
MISSING = -9999
MIN_N = 500


def main():
    rows, coll = [], []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        n_all = len(d)
        raw = d["N_P_CN"].astype(float).replace(MISSING, np.nan)
        d["p_planted"] = np.clip((raw - 2.0) / 31.0, 0.0, 1.0)
        d.loc[~np.isfinite(raw), "p_planted"] = np.nan
        miss = d["p_planted"].isna().mean()
        print(f"\n{code}: n={n_all}  origin 缺失 {miss*100:.1f}%", flush=True)

        # ---- 1. 构成 ----
        for lv, g in d.groupby("age_level"):
            p = g["p_planted"]
            nat = int((p < 0.1).sum())
            mix = int(((p >= 0.1) & (p <= 0.9)).sum())
            pla = int((p > 0.9).sum())
            nmiss = int(p.isna().sum())
            rows.append(dict(zone=code, stage=STAGE[int(lv)], age_level=int(lv),
                             n=len(g), n_missing=nmiss,
                             miss_share=nmiss / len(g),
                             n_natural=nat, n_mixed=mix, n_planted=pla,
                             p_planted_med=float(p.median()),
                             p_planted_iqr=float(p.quantile(.75) - p.quantile(.25)),
                             share_natural=nat / len(g), share_mixed=mix / len(g),
                             share_planted=pla / len(g),
                             natural_small=nat < MIN_N,
                             grey=len(g) < 100))
            print(f"   {STAGE[int(lv)]:11s} n={len(g):6d} miss={nmiss/len(g):5.1%} "
                  f"nat={nat:6d} mix={mix:6d} pla={pla:6d} "
                  f"p_med={p.median() if p.notna().any() else np.nan:.2f}", flush=True)

        # ---- 2. stage 与 origin 的共线 ----
        s = d.dropna(subset=["p_planted"])
        rho, pv = spearmanr(s.age_level, s.p_planted)
        # 缺失是否随 stage 变化
        # 不用 groupby.apply（pandas 版本对 include_groups 的处理不一），手算
        rawn = d["N_P_CN"].astype(float).replace(MISSING, np.nan)
        miss_by_stage = rawn.isna().groupby(d["age_level"]).mean()
        coll.append(dict(zone=code, n=n_all, miss_share=miss,
                         rho_stage_planted=rho, p= pv,
                         miss_min=float(miss_by_stage.min()),
                         miss_max=float(miss_by_stage.max()),
                         miss_spread=float(miss_by_stage.max() - miss_by_stage.min()),
                         collinear=bool(abs(rho) > 0.7)))
        print(f"   Spearman(stage, p_planted) = {rho:+.2f} (p={pv:.1e})  "
              f"缺失率跨 stage {miss_by_stage.min():.1%}–{miss_by_stage.max():.1%}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"origin_by_stage_{RULE}.csv"), index=False)
    c = pd.DataFrame(coll)
    c.to_csv(os.path.join(OUT, f"origin_collinearity_{RULE}.csv"), index=False)

    pd.set_option("display.width", 220)
    print("\n== PZ ==")
    print(out[out.zone == "PZ"][["stage", "n", "n_missing", "share_natural",
                                 "share_mixed", "share_planted", "n_natural",
                                 "p_planted_med"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n== 共线 ==")
    print(c.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


if __name__ == "__main__":
    main()
