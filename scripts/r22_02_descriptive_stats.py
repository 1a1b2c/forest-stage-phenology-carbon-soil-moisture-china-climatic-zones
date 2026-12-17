# -*- coding: utf-8 -*-
"""R2-2 D1 — 描述性统计与起源覆盖（在 QA 主口径样本上）。

用法: python 02_descriptive.py [primary|strict]
输出: out/Table_S1b.csv（zone x stage）, out/origin_coverage.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT as REV  # noqa: E402

OUT = os.path.join(REV, "out", "r2_2")
os.makedirs(OUT, exist_ok=True)

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]

rows = []
for code in CODES:
    d = pd.read_pickle(os.path.join(REV, "out", "prep", f"{code}.pkl"))
    n_all = len(d)
    d = d[d[KEEP]].copy()
    # N_P_CN: 2=natural 33=planted (1 km map bilinearly resampled to 3 km)
    d["p_planted"] = np.clip((d["N_P_CN"] - 2.0) / 31.0, 0, 1)
    for lvl, g in d.groupby("age_level"):
        p = g["p_planted"]
        rows.append(dict(
            zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
            n=len(g), n_before_qa=n_all,
            origin_valid=g["N_P_CN"].notna().sum(),
            origin_cov=float(g["N_P_CN"].notna().mean()),
            pct_natural=float((p < 0.1).mean() * 100),
            pct_mixed=float(((p >= 0.1) & (p <= 0.9)).mean() * 100),
            pct_planted=float((p > 0.9).mean() * 100),
            p_planted_med=float(p.median()),
            age_med=float(g["age"].median()), age_q25=float(g["age"].quantile(.25)),
            age_q75=float(g["age"].quantile(.75)),
            age_p10=float(g["age"].quantile(.10)), age_p90=float(g["age"].quantile(.90)),
            dem_med=float(g["dem"].median()), dem_iqr=float(g["dem"].quantile(.75) - g["dem"].quantile(.25)),
            slope_med=float(g["slope"].median()), slope_iqr=float(g["slope"].quantile(.75) - g["slope"].quantile(.25)),
        ))

t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, f"Table_S1b_{RULE}.csv"), index=False)

print(f"rule={RULE}  rows={len(t)}")
print("\n== 起源覆盖率 (N_P_CN 非缺失比例) ==")
cov = t.pivot_table(index="zone", columns="stage", values="origin_cov")
print((cov * 100).round(1).to_string())

print("\n== 各区 stage 与 p_planted 的 Spearman rho (共线诊断) ==")
for code in CODES:
    d = pd.read_pickle(os.path.join(REV, "out", "prep", f"{code}.pkl"))
    d = d[d[KEEP]]
    d = d[["age_level", "N_P_CN"]].dropna()
    rho = d["age_level"].corr(d["N_P_CN"], method="spearman")
    print(f"  {code}: rho={rho:+.3f}  n={len(d)}  {'<-- 强共线' if abs(rho) > 0.7 else ''}")

print("\n== 可分层单元格判定 (natural>=500 且 planted>=500) ==")
t["sep_ok"] = (t.n * t.pct_natural / 100 >= 500) & (t.n * t.pct_planted / 100 >= 500)
print(t.pivot_table(index="zone", columns="stage", values="sep_ok", aggfunc="first").to_string())
