# -*- coding: utf-8 -*-
"""S31 — Table S7：Fig. 5 曲线拟合的支撑与参数（R2-8 §A）。

R2-8 要求把"LOWESS 参数 / 每格样本量 / 共同 SSM 范围 / bin 支撑 / 类别单元 n"
写成一张可查的表。S06/S07 已经把数算出来，本脚本只做合并与标注，**不重算**。

两张子表
--------
**TableS7a_curve_support**（区 × stage，逐条 TC–SSM 曲线）
    zone, stage, n, n_fit, n_blocks, ssm_p2, ssm_p98, common_lo, common_hi,
    grey, edge_frac，以及四个常数列 span / robust_it / B / bin（写明参数，
    免得只在 Methods 里出现）。

**TableS7b_category_support**（区 × stage × 指标 × 类别）
    zone, stage, metric (GSL/SOS/EOS), category, n, ssm_p2, ssm_p98,
    common_lo, common_hi, bin_median, grey。
    `grey = True` 表示该类别单元 n < MIN_N(=100)，曲线不作解释（正文灰格规则）。

两处口径必须进表注：
1. `n` 是**该格的像元数**（QA 主口径 `keep_frac`），`n_fit` 是实际进入 LOWESS
   的像元数（SSM 与 TC 均有效）。两者不等时说明有缺测。
2. `common_lo/hi` 是**区内五个 stage 的 [p2, p98] 交集**，所以同一区的五行
   完全相同；stage 1 若 n < MIN_N 不参与拟合，其区间不进入交集（与 S06 一致）。

输出：out/tables/TableS7a_curve_support.csv
      out/tables/TableS7b_category_support.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

FIG5 = os.path.join(REV_ROOT, "out", "fig5")
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

RULE = os.environ.get("S31_RULE", "primary")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
# 与 s06_fig5_tc_ssm_core.py 的常量保持一致（span/it/B 只在表里注明，不参与计算）
SPAN, ROBUST_IT, B, NBIN = 0.6, 3, 200, 200


def main():
    sup = pd.read_csv(os.path.join(FIG5, f"fig5_support_{RULE}.csv"))
    hsp = pd.read_csv(os.path.join(FIG5, f"fig5_hsp_{RULE}.csv"))
    a = sup.merge(hsp[["zone", "stage", "n", "n_fit", "n_blocks", "common_lo",
                       "common_hi", "edge_frac", "grey"]],
                  on=["zone", "stage"], how="outer", suffixes=("_sup", "_hsp"))
    # n 在两张表里定义相同；在两边都存在的行上若不一致，说明口径漂移，必须报错。
    # 只在 support 里出现的行 = n < MIN_N 未进入拟合（本数据里是 CTZ/TZ 的 Young）。
    both = a["n_sup"].notna() & a["n_hsp"].notna()
    diff = int((a.loc[both, "n_sup"] != a.loc[both, "n_hsp"]).sum())
    if diff:
        raise AssertionError(f"support/hsp 的 n 有 {diff} 行不一致")
    a["n"] = a["n_sup"]
    a = a.drop(columns=["n_sup", "n_hsp"])
    a["fitted"] = a["n_fit"].notna()
    a.loc[~a["fitted"], "grey"] = True   # 未拟合的格一律按灰格处理
    a["span"] = SPAN
    a["robust_it"] = ROBUST_IT
    a["bootstrap_B"] = B
    a["ssm_bins"] = NBIN
    a = a.sort_values(["zone", "age_level"])
    cols = ["zone", "stage", "age_level", "n", "n_fit", "n_blocks", "fitted",
            "ssm_p2", "ssm_p98", "ssm_median", "common_lo", "common_hi",
            "grey", "edge_frac",
            "span", "robust_it", "bootstrap_B", "ssm_bins"]
    a = a[[c for c in cols if c in a.columns]]
    a.to_csv(os.path.join(OUT, "TableS7a_curve_support.csv"), index=False)

    cs = pd.read_csv(os.path.join(FIG5, f"cat_support_{RULE}.csv"))
    b = cs.rename(columns={"target": "target_var", "tag": "metric"})
    b["bin_median"] = b["bin_median"].round(1)
    b = b[["zone", "stage", "age_level", "metric", "category", "n",
           "ssm_p2", "ssm_p98", "common_lo", "common_hi", "bin_median",
           "grey"]].sort_values(["zone", "age_level", "metric", "category"])
    b.to_csv(os.path.join(OUT, "TableS7b_category_support.csv"), index=False)

    pd.set_option("display.width", 240)
    print("=== Table S7a ===")
    print(a.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Table S7b：类别单元 n 的最小值 ===")
    print(b.groupby(["zone", "metric"]).n.min().unstack().to_string())
    print("\ngrey 单元数 =", int(b.grey.sum()), "/", len(b))
    print("n<100 的单元数 =", int((b.n < 100).sum()))


if __name__ == "__main__":
    main()
