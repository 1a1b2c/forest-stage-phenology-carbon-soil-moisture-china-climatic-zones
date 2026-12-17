# -*- coding: utf-8 -*-
"""S22 — 合成 **Table S1b**：zone × stage 的 n、年龄分布、起源构成（R2-2 / R3-2）。

年龄分布从 `out/prep/<zone>.pkl` 的 `age` 列直接算；
起源构成**不重算**，直接取 `s16_origin_by_stage.py` 的 `out/origin/origin_by_stage_*.csv`，
保证与 R3-15 用的是同一套 `N_P_CN` 口径（natural<0.1 / mixed 0.1–0.9 / planted>0.9）。

**age_level 的分段阈值是分区的，不是全国统一的**（Table S1 列的就是六区各自阈值）。
证据：CTZ 的 Young 段 P95 = 24.9 年、Overmature 段 P95 = 142 年；PZ 的 Overmature
段 P95 = 187 年。因此本表只给每格**实测**的 mean/median/P5/P95/min/max，
不写"≤20 / 21–40 / …"这类全国统一阈值——那是错的。

输出
----
out/tables/TableS1b_stage_n_age_origin.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S21_RULE", "primary")
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S22_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]


def main():
    rows = []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]]
        for lv, g in d.groupby("age_level"):
            a = g["age"].astype(float)
            a = a[np.isfinite(a)]
            rows.append(dict(
                zone=code, stage=STAGE[int(lv)], age_level=int(lv), n=len(g),
                age_mean=a.mean(), age_sd=a.std(), age_med=a.median(),
                age_p5=np.percentile(a, 5), age_p95=np.percentile(a, 95),
                age_min=a.min(), age_max=a.max(),
                grey=len(g) < 100))
    t = pd.DataFrame(rows)

    o = pd.read_csv(os.path.join(REV_ROOT, "out", "origin",
                                 f"origin_by_stage_{RULE}.csv"))
    o = o[["zone", "age_level", "n_missing", "miss_share", "n_natural",
           "n_mixed", "n_planted", "share_natural", "share_mixed",
           "share_planted", "p_planted_med"]]
    t = t.merge(o, on=["zone", "age_level"], how="left")

    p = os.path.join(OUT, "TableS1b_stage_n_age_origin.csv")
    t.to_csv(p, index=False)
    pd.set_option("display.width", 240)
    print(t[["zone", "stage", "n", "age_med", "age_p5", "age_p95",
             "miss_share", "share_natural", "share_planted"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nsaved {p}")
    print(f"总 n = {int(t.n.sum())}；grey 格 = {int(t.grey.sum())}")


if __name__ == "__main__":
    main()
