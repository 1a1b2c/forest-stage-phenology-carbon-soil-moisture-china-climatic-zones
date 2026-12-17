# -*- coding: utf-8 -*-
"""S44 — 像元级 Kruskal–Wallis 描述性统计 + 效应量 ε²（Table S4 附带表）。

**这套结果只作描述，不作推断依据。** 像元之间存在空间自相关，n 在 10⁴–10⁵
量级时 KW 的 p 值会被严重夸大（R2-2 / R2-5）。因此本表用于回答
"stage 之间在区内有没有差异、差异的秩效应量有多大"，而所有**带不确定性的
对比**一律以 50 km 块水平估计为准（`primary_stage_contrasts.csv`，s04）。

ε² = (H − k + 1) / (n − k)，k = stage 组数。0 表示 stage 不解释任何秩变异。

样本：主分析样本 `keep_frac`（Σn = 376 104，与 Table S1b 同源）。

输出：out/contrasts/stage_kw_primary.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

PREP = os.path.join(REV_ROOT, "out", "prep")
OUT = os.path.join(REV_ROOT, "out", "contrasts")
ZONES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}


def main():
    recs = []
    for code in ZONES:
        df = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        df = df.loc[df.keep_frac].copy()
        df["GSL"] = df.dormancy - df.greenup + 186.0
        df["SOS"] = df.greenup + 80.0
        df["EOS"] = df.dormancy + 266.0
        for var in ["GSL", "SOS", "EOS"]:
            d = df[["age_level", var]].dropna()
            groups = [g[var].values for _, g in d.groupby("age_level")]
            k = len(groups)
            n = len(d)
            res = kruskal(*groups)
            h, p = res.statistic, res.pvalue
            eps2 = (h - k + 1) / (n - k)
            recs.append(dict(zone=code, var=var, n=n, k=k, n_stages=len(groups),
                             H=round(h, 1), p=p, epsilon2=round(eps2, 4),
                             stage_means="; ".join(
                                 f"{STAGE[int(lv)]}={g[var].mean():.2f}"
                                 for lv, g in d.groupby("age_level"))))
            print(f"{code} {var:4s} n={n:6d} H={h:9.1f} p={p:.2e} eps2={eps2:.4f}")

    out = pd.DataFrame(recs)
    out.to_csv(os.path.join(OUT, "stage_kw_primary.csv"), index=False)
    print(f"\nwrote {len(out)} rows -> out/contrasts/stage_kw_primary.csv")
    print("\nepsilon2 min/max: %.4f / %.4f"
          % (out.epsilon2.min(), out.epsilon2.max()))


if __name__ == "__main__":
    main()
