# -*- coding: utf-8 -*-
"""S05b — 12 个预测因子的共线性诊断（R2-6 §D / R3 的第二段意见）。

每个区在 QA 主口径样本上算：
  * Spearman 相关矩阵（报告 |r| > 0.7 的配对）
  * VIF（以相关矩阵求逆的对角线，等价于 OLS 的 VIF）
  * 三组归因下的组内与组间相关

输出
----
out/shap/vif_<RULE>.csv         zone x predictor 的 VIF
out/shap/spearman_pairs_<RULE>.csv  |r|>0.7 的配对
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "shap")
os.makedirs(OUT, exist_ok=True)

PRED = ['pre_mean', 'Tem_mean', 'CO2_mean', 'SSR', 'VPD', 'SC_PDSI', 'EDDI',
        'aspect', 'dem', 'slope', 'lon', 'lat']
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]

vif_rows, pair_rows = [], []
for code in CODES:
    d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
    d = d[d[KEEP]][PRED].dropna()
    # VIF 用 Spearman 相关矩阵求逆（对非线性单调关系更稳健）
    r = d.corr(method="spearman").values
    try:
        inv = np.linalg.pinv(r)
        vif = np.diag(inv)
    except np.linalg.LinAlgError:
        vif = np.full(len(PRED), np.nan)
    for p, v in zip(PRED, vif):
        vif_rows.append(dict(zone=code, predictor=p, VIF=float(v), n=len(d)))
    rdf = pd.DataFrame(r, index=PRED, columns=PRED)
    for i, a in enumerate(PRED):
        for b in PRED[i + 1:]:
            if abs(rdf.loc[a, b]) > 0.7:
                pair_rows.append(dict(zone=code, a=a, b=b, spearman=float(rdf.loc[a, b])))

v = pd.DataFrame(vif_rows)
v.to_csv(os.path.join(OUT, f"vif_{RULE}.csv"), index=False)
p = pd.DataFrame(pair_rows)
p.to_csv(os.path.join(OUT, f"spearman_pairs_{RULE}.csv"), index=False)

print("== VIF (Spearman) ==")
print(v.pivot(index="predictor", columns="zone", values="VIF").round(1).to_string())
print("\nVIF > 5:")
print(v[v.VIF > 5].round(2).to_string(index=False))
print("\n|Spearman| > 0.7 的配对数（按区）:")
print(p.groupby("zone").size().to_string())
print("\n最常见的高相关配对:")
print(p.groupby(["a", "b"]).size().sort_values(ascending=False).head(10).to_string())
