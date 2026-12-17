# -*- coding: utf-8 -*-
"""S25 — Table S1c：zone × stage 的覆盖率、QA 分布与 EVI2 振幅（R2-4 D2 / R1-1）。

计划出处：方案附录 F 的 Table S1c，列定义见 §R2-4 B：
    zone, stage, n_forest, n_valid, coverage_pct, n_fill, n_numcycles0,
    QA_greenup_0/1/2/3_pct, QA_dormancy_0/1/2/3_pct, median_amplitude,
    evergreen_pct

三处必须如实交代的口径
----------------------
1. **n_forest**：这里等于该 zone × stage 的**分析点数** `n_all`，不是独立的森林
   掩膜计数。分析点集本身已经过原始流程的森林覆盖筛选，"森林像元"的独立分母
   在本地无法重建（MCD12Q1 本地导出北界只到 52°N，见 LOG R2-2 段），
   所以表注必须写"denominator = analysis grid points"，不能写成 forest pixels。

2. **QA 百分比**的分母是该格**全部**分析点（含被门控剔除的），不是保留点；
   这样各列相加为 100 %，且能看出剔除掉的是哪一档。
   Greenup QA 取 `qa_g_raw` 的 0–1 位，Dormancy QA 取 12–13 位。

3. **evergreen_pct**：**留空（NaN）**。常绿林比例需要 MCD12Q1 的 EBF/ENF 主导
   像元，而本地 MCD12Q1 导出只覆盖 9–38 % 的分析点、且 52°N 以北缺失，
   任何"常绿比例"都会是导出范围的函数而不是森林的属性。
   按数据完整性要求，**不出这个数**，只在表注说明为什么缺失，
   并以 `median_amplitude` 作为可得的、与冠层季节振幅有关的替代量。
   （SIF/EVI 两条独立证据已经证实 STZ/TZ 是弱季节区，见 Table S1e/S1g。）

输出：revision/out/tables/TableS1c_coverage_qa.csv  +  .md（表注草稿）
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, ZONE_CODE

QA_DIR = os.path.join(REV_ROOT, "out", "qa")
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
D_SHIFT = 12


def qa_bits(raw):
    """QA_Detailed -> (greenup 0..3, dormancy 0..3)，缺失处 NaN。"""
    r = raw.astype("float64")
    ok = r.notna()
    ri = np.where(ok, r.fillna(0), 0).astype(np.int64)
    g = pd.Series(np.where(ok, ri & 3, np.nan), index=raw.index)
    d = pd.Series(np.where(ok, (ri >> D_SHIFT) & 3, np.nan), index=raw.index)
    return g, d


def main():
    rows = []
    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        d = pd.read_csv(os.path.join(QA_DIR, f"qa_{code}.csv"),
                        usecols=["FID", "age_level", "num_cycles", "cyc_used",
                                 "qa_g_pix", "qa_d_pix", "qa_g_raw",
                                 "amp_pix", "amp_mean5", "mode0_missing"])
        d["qg"], d["qd"] = qa_bits(d.qa_g_raw)
        # 与 s02 完全相同的两条规则
        d["keep_frac"] = (d.qa_g_pix <= 1) & (d.qa_d_pix <= 1)   # 单像元版，仅作对照
        for lvl, g in d.groupby("age_level"):
            n_all = len(g)
            rec = dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                       n_forest=n_all,
                       n_valid=int((g.mode0_missing == False).sum()),
                       n_fill=int(g.mode0_missing.sum()),
                       # 产品里"无 cycle"表现为 _FillValue 32767，而不是 0：
                       # 全部 434 745 个点中 num_cycles == 0 的一个都没有。
                       n_numcycles_fill=int((g.num_cycles == 32767).sum()),
                       n_numcycles0=int((g.num_cycles == 0).sum()),
                       n_cyc2=int((g.cyc_used == 2).sum()),
                       median_amplitude=float(g.amp_mean5.median()),
                       q10_amplitude=float(g.amp_mean5.quantile(0.10)),
                       q90_amplitude=float(g.amp_mean5.quantile(0.90)),
                       evergreen_pct=np.nan)
            for tag, col in (("greenup", "qg"), ("dormancy", "qd")):
                vc = g[col].value_counts(normalize=True).reindex([0, 1, 2, 3],
                                                                 fill_value=0.0)
                for k in range(4):
                    rec[f"QA_{tag}_{k}_pct"] = round(100 * float(vc.loc[k]), 1)
                rec[f"QA_{tag}_missing_pct"] = round(
                    100 * float(g[col].isna().mean()), 1)
            rows.append(rec)
    t = pd.DataFrame(rows)
    # 覆盖率在合并 qa_summary（那里用的是 pkl 里 s02 算的 keep_frac）后补，
    # 避免这里重复实现 5x5 规则造成口径漂移。
    s = pd.read_csv(os.path.join(QA_DIR, "qa_summary.csv"))
    s["zone"] = s.zone.map(ZONE_CODE)
    s["stage"] = s.age_level.map(STAGE)
    t = t.merge(s[["zone", "age_level", "n_all", "n_frac", "n_max5",
                   "n_frac_pct", "n_max5_pct"]],
                on=["zone", "age_level"], how="left", validate="one_to_one")
    assert (t.n_forest == t.n_all).all(), "分母与分析点数不一致"
    t["n_valid"] = t.n_frac
    t["coverage_pct"] = t.n_frac_pct
    t["n_strict"] = t.n_max5
    t["strict_pct"] = t.n_max5_pct
    t = t.drop(columns=["n_all", "n_frac", "n_max5", "n_frac_pct", "n_max5_pct"])
    cols = (["zone", "stage", "age_level", "n_forest", "n_valid", "coverage_pct",
             "n_strict", "strict_pct", "n_fill", "n_numcycles_fill",
             "n_numcycles0", "n_cyc2"]
            + [f"QA_{p}_{k}_pct" for p in ("greenup", "dormancy") for k in range(4)]
            + ["QA_greenup_missing_pct", "QA_dormancy_missing_pct",
               "median_amplitude", "q10_amplitude", "q90_amplitude",
               "evergreen_pct"])
    t = t[cols].sort_values(["zone", "age_level"])
    t.to_csv(os.path.join(OUT, "TableS1c_coverage_qa.csv"), index=False)

    pd.set_option("display.width", 260)
    print(t[["zone", "stage", "n_forest", "n_valid", "coverage_pct", "n_strict",
             "strict_pct", "n_fill", "n_numcycles0", "median_amplitude"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n总 n_forest =", int(t.n_forest.sum()),
          " 总 n_valid =", int(t.n_valid.sum()))
    for tag in ("greenup", "dormancy"):
        w = ((t[f"QA_{tag}_0_pct"] + t[f"QA_{tag}_1_pct"]).mul(t.n_forest).sum()
             / t.n_forest.sum())
        print(f"{tag} QA<=1 的加权占比：{w:.1f} %")
    print("evergreen_pct 全部留空（原因见脚本 docstring）")


if __name__ == "__main__":
    main()
