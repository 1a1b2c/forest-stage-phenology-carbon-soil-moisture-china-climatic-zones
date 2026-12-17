# -*- coding: utf-8 -*-
"""S28 — Table S6 / S6b / S6c / S6d：碳组分拆分（R2-7 E，审稿人的核心意见）。

四张表
------
**Table S6**  zone × stage 的碳组分均值与占比
    SOC（`SOC_tC/ha`，绝不是 CSV 的 `SOC` 伪列）、AGBC、BGBC、TC = 三者之和，
    以及 SOC 占比、biomass（AGBC+BGBC）占比。
    同时给**像元 5–95 % 分位**——注意这是**空间分布范围**，不是 SoilGrids
    q0.05/q0.95 传播出来的不确定性区间。方案 §R2-7 D1 要求的区间需要重新读
    SoilGrids 的分位层，本脚本**不做**（见文末 TODO），表注必须写清楚。

**Table S6b**  方差分解：Var(TC) = Cov(TC,SOC) + Cov(TC,AGBC) + Cov(TC,BGBC)
    三项严格相加等于 Var(TC)，所以百分比和恒为 100 %（残差只是浮点误差）。

**Table S6c**  阶段差分解：ΔTC = ΔSOC + ΔAGBC + ΔBGBC
    两套对比（overmature−young、overmature−mature），逐区给绝对量与占 ΔTC 的
    百分比。ΔTC 接近 0 时百分比无意义，所以同时给 ΔTC 的绝对值并标 `pct_ok`。

**Table S6d**  R2-12 的六区 DOY 闭合表：SOS / EOS / GSL 是否自洽
    GSL 由 greenup/dormancy 两列重建（+186），必须与 CSV 的 `growing` 一致；
    逐区逐 stage 报 GSL_rebuilt 与 GSL_csv 的差，差值应为 0。

口径：`keep_frac`（主口径），TC 有效的像元才进表；每格报 n。
输出：out/tables/TableS6*.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

PREP = os.path.join(REV_ROOT, "out", "prep")
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
COMP = ["SOC", "AGBC", "BGBC"]


def load():
    frames = []
    for code in CODES:
        d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        d = d[d.keep_frac].copy()
        d["SOCc"] = d["SOC_tC/ha"]
        d["TC"] = d.SOCc + d.AGBC + d.BGBC
        # SOS/EOS 直接用产品常数重建，不读 CSV 的 SOS_level/EOS_level——
        # STZ 的 pkl 里那三列（含 GSL_level）根本不存在（原始 CSV 就没有）。
        d["SOS"] = d["greenup"] + 80
        d["EOS"] = d["dormancy"] + 266
        frames.append(d[["zone", "age_level", "SOCc", "AGBC", "BGBC", "TC",
                         "greenup", "dormancy", "growing", "SOS", "EOS"]])
    return pd.concat(frames, ignore_index=True).rename(columns={"SOCc": "SOC"})


def table_s6(d):
    rows = []
    for (z, lvl), g in d.dropna(subset=["TC"]).groupby(["zone", "age_level"]):
        r = dict(zone=z, stage=STAGE[int(lvl)], age_level=int(lvl), n=len(g))
        for c in COMP + ["TC"]:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_p5"] = float(g[c].quantile(0.05))
            r[f"{c}_p95"] = float(g[c].quantile(0.95))
        r["SOC_pct"] = 100 * r["SOC_mean"] / r["TC_mean"]
        r["AGBC_pct"] = 100 * r["AGBC_mean"] / r["TC_mean"]
        r["BGBC_pct"] = 100 * r["BGBC_mean"] / r["TC_mean"]
        r["biomass_pct"] = r["AGBC_pct"] + r["BGBC_pct"]
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["zone", "age_level"])
    t.to_csv(os.path.join(OUT, "TableS6_carbon_components.csv"), index=False)
    return t


def table_s6b(d):
    rows = []
    for z, g in d.dropna(subset=["TC"]).groupby("zone"):
        v = np.cov(np.vstack([g.TC, g.SOC, g.AGBC, g.BGBC]))
        var_tc = v[0, 0]
        row = dict(zone=z, n=len(g), var_TC=float(var_tc))
        tot = 0.0
        for i, c in enumerate(COMP, start=1):
            cov = v[0, i]
            row[f"cov_{c}"] = float(cov)
            row[f"cov_{c}_pct"] = float(100 * cov / var_tc)
            tot += 100 * cov / var_tc
        row["sum_pct"] = float(tot)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "TableS6b_variance_decomposition.csv"), index=False)
    return t


def table_s6c(d):
    m = (d.dropna(subset=["TC"]).groupby(["zone", "age_level"])[COMP + ["TC"]]
         .mean().reset_index())
    wide = m.pivot(index="zone", columns="age_level")
    rows = []
    for z in wide.index:
        for ref, lab in ((1, "Overmature-Young"), (4, "Overmature-Mature")):
            try:
                dtc = wide.loc[z, ("TC", 5)] - wide.loc[z, ("TC", ref)]
            except KeyError:
                continue
            r = dict(zone=z, contrast=lab, dTC=float(dtc))
            for c in COMP:
                dv = float(wide.loc[z, (c, 5)] - wide.loc[z, (c, ref)])
                r[f"d{c}"] = dv
                r[f"d{c}_pct"] = (float(100 * dv / dtc) if abs(dtc) > 1e-9
                                  else np.nan)
            r["pct_ok"] = bool(abs(dtc) >= 1.0)   # ΔTC < 1 Mg C/ha 时占比不可解释
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "TableS6c_stage_diff_decomposition.csv"), index=False)
    return t


def table_s6d(d):
    rows = []
    for (z, lvl), g in d.groupby(["zone", "age_level"]):
        g = g.dropna(subset=["greenup", "dormancy", "growing"])
        if not len(g):
            continue
        rebuilt = g.dormancy - g.greenup + 186
        rows.append(dict(zone=z, stage=STAGE[int(lvl)], age_level=int(lvl),
                         n=len(g),
                         SOS_mean=float(g.SOS.mean()),
                         EOS_mean=float(g.EOS.mean()),
                         GSL_csv_mean=float(g.growing.mean()),
                         GSL_rebuilt_mean=float(rebuilt.mean()),
                         max_abs_diff=float((rebuilt - g.growing).abs().max()),
                         EOS_minus_SOS=float((g.EOS - g.SOS).mean())))
    t = pd.DataFrame(rows).sort_values(["zone", "age_level"])
    t.to_csv(os.path.join(OUT, "TableS6d_doy_closure.csv"), index=False)
    return t


def main():
    d = load()
    pd.set_option("display.width", 240)
    t6 = table_s6(d)
    print("=== Table S6：SOC 占比 %.1f–%.1f %%，biomass %.1f–%.1f %%"
          % (t6.SOC_pct.min(), t6.SOC_pct.max(),
             t6.biomass_pct.min(), t6.biomass_pct.max()))
    print(t6[["zone", "stage", "n", "SOC_mean", "AGBC_mean", "BGBC_mean",
              "TC_mean", "SOC_pct", "biomass_pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    t6b = table_s6b(d)
    print("\n=== Table S6b：方差分解")
    print(t6b[["zone", "n", "cov_SOC_pct", "cov_AGBC_pct", "cov_BGBC_pct",
               "sum_pct"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    t6c = table_s6c(d)
    print("\n=== Table S6c：阶段差分解")
    print(t6c.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    t6d = table_s6d(d)
    print("\n=== Table S6d：DOY 闭合（max|GSL_rebuilt − GSL_csv| = %.3g）"
          % t6d.max_abs_diff.max())
    print(t6d[["zone", "stage", "n", "SOS_mean", "EOS_mean", "GSL_csv_mean",
               "max_abs_diff"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
