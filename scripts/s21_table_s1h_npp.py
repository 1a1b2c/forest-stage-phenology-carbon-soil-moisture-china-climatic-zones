# -*- coding: utf-8 -*-
"""S21 — 把 S14 的四个 CSV 合成 **Table S1h**（R3-12 / R3-14 的储量≠通量旁证）。

本脚本**不做任何新计算**，只重排 `s14_npp_crosscheck.py` 已产出的数值，
避免同一组数字出现两套。若 s14 换了口径，重跑 s14 再重跑本脚本即可。

表分两部分
----------
Part A：zone × stage 的 NPP 中位数（gC m⁻² yr⁻¹，50 km 块 bootstrap 95 % CI）
        与同格 TC 中位数（Mg C ha⁻¹）。用来展示"储量升、生产力降"的 PZ。
Part B：S12 选中 stage 上 high−low 类别的 ΔNPP 与 ΔH(TC) 并列，
        附 TC_sig / NPP_sig / same_dir。用来展示"类别排序不能翻译成生产力排序"。

**必须在表注写明**：这是 MOD17A3HGF 的 NPP，模型估算，不是通量塔观测；
也不是 GPP。单位由原文件的 10⁻⁴ kgC m⁻² yr⁻¹ 换算（÷10）而来。

输出
----
out/tables/TableS1h_partA_stage.csv
out/tables/TableS1h_partB_category.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S21_RULE", "primary")
NP = os.path.join(REV_ROOT, "out", "npp")
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)
ORDER = {s: i for i, s in enumerate(
    ["Young", "HalfMature", "NearMature", "Mature", "Overmature"])}


def main():
    a = pd.read_csv(os.path.join(NP, f"npp_by_stage_primary.csv"))
    a["stage_order"] = a.stage.map(ORDER)
    a = a.sort_values(["zone", "stage_order"]).drop(columns="stage_order")
    a = a.rename(columns={"npp_med": "NPP_median", "npp_lo": "NPP_ci_lo",
                          "npp_hi": "NPP_ci_hi", "tc_med": "TC_median"})
    a["part"] = "A_stage"

    b = pd.read_csv(os.path.join(NP, f"npp_vs_tc_category_{RULE}.csv"))
    b = b.rename(columns={"dNPP": "dNPP_high_minus_low",
                          "dH": "dTC_high_minus_low"})
    b["part"] = "B_category"

    a.to_csv(os.path.join(OUT, "TableS1h_partA_stage.csv"), index=False)
    b.to_csv(os.path.join(OUT, "TableS1h_partB_category.csv"), index=False)

    pd.set_option("display.width", 210)
    print("== Part A：zone × stage 的 NPP 与 TC 中位数 ==")
    print(a[["zone", "stage", "n", "NPP_median", "NPP_ci_lo", "NPP_ci_hi",
             "TC_median", "grey"]]
          .to_string(index=False, float_format=lambda x: f"{x:.0f}"))
    print("\n== Part B：ΔNPP 与 ΔTC 的方向 ==")
    print(b[["zone", "tag", "dTC_high_minus_low", "TC_sig",
             "dNPP_high_minus_low", "NPP_sig", "same_dir"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.1f}"))
    n = int(b.same_dir.sum())
    print(f"\n同向 {n}/{len(b)}；异向 {len(b)-n}/{len(b)}")
    print(f"\nPart A → {os.path.join(OUT, 'TableS1h_partA_stage.csv')}")
    print(f"Part B → {os.path.join(OUT, 'TableS1h_partB_category.csv')}")
    print("交付件为上面两张分表（Part A / Part B），不另出合并文件")


if __name__ == "__main__":
    main()
