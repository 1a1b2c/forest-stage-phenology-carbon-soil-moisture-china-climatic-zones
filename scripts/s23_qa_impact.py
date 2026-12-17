# -*- coding: utf-8 -*-
"""S23 — 量化 QA 门控修正（LOG S23）对下游结果的影响：旧 prep vs 新 prep。

**不重算任何东西**：对比的两侧分别由
  old = `_trash_20261020_QA_dormancybug/prep_OLDrun/`（Greenup QA 用了两次）
  new = `out/prep/`（Greenup 与 Dormancy 分别取位 0-1 / 12-13）
经 `S04_PREP` / `S06_PREP` 跑 s04 与 s06（`S06_B=0`，只要点估计）得到。

判定口径
--------
* **符号稳定**：Δ 的符号在两侧一致。符号翻转 = 结论依赖错误的 QA 口径。
* **显著稳定**：95 % CI 是否跨越 0，两侧是否一致。
* **量级**：|Δnew − Δold| 相对旧值的百分比；超过 10 % 记为"实质变化"。
* H/S/P：H 用相对差，S 用相对差，P 用绝对差（SSM 单位）。

输出
----
out/qa_impact/compare_contrasts.csv
out/qa_impact/compare_hsp.csv
out/qa_impact/compare_support.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

IMP = os.path.join(REV_ROOT, "out", "qa_impact")
OLD_C = os.path.join(IMP, "contrasts_old", "primary_stage_contrasts.csv")
NEW_C = os.path.join(REV_ROOT, "out", "contrasts", "primary_stage_contrasts.csv")
OLD_H = os.path.join(IMP, "fig5_old", "fig5_hsp_primary.csv")
NEW_H = os.path.join(IMP, "fig5_new", "fig5_hsp_primary.csv")
OLD_S = os.path.join(IMP, "fig5_old", "fig5_support_primary.csv")
NEW_S = os.path.join(IMP, "fig5_new", "fig5_support_primary.csv")


def compare_contrasts():
    o = pd.read_csv(OLD_C).rename(columns={c: c + "_old" for c in
                                           ["diff_median", "ci_lo", "ci_hi",
                                            "hl_shift", "n_ref", "n_stage", "n_blocks"]})
    n = pd.read_csv(NEW_C).rename(columns={c: c + "_new" for c in
                                           ["diff_median", "ci_lo", "ci_hi",
                                            "hl_shift", "n_ref", "n_stage", "n_blocks"]})
    m = o.merge(n, on=["zone", "var", "reference", "stage"], how="outer")
    m["delta_of_delta"] = m.diff_median_new - m.diff_median_old
    m["rel_change_pct"] = 100 * m.delta_of_delta / m.diff_median_old.abs()
    m["sign_ok"] = np.sign(m.diff_median_new) == np.sign(m.diff_median_old)
    sig_o = (m.ci_lo_old > 0) | (m.ci_hi_old < 0)
    sig_n = (m.ci_lo_new > 0) | (m.ci_hi_new < 0)
    m["sig_old"], m["sig_new"] = sig_o, sig_n
    m["sig_ok"] = sig_o == sig_n
    m.to_csv(os.path.join(IMP, "compare_contrasts.csv"), index=False)

    pd.set_option("display.width", 220)
    print("=" * 78)
    print("A. stage 对比（50 km 块内中位数差）")
    print("=" * 78)
    print(f"格数 {len(m)}；符号一致 {int(m.sign_ok.sum())}/{len(m)}；"
          f"显著性一致 {int(m.sig_ok.sum())}/{len(m)}")
    bad = m[~m.sign_ok]
    if len(bad):
        print("\n**符号翻转**:")
        print(bad[["zone", "var", "reference", "stage", "diff_median_old",
                   "diff_median_new"]].to_string(index=False,
                                                 float_format=lambda x: f"{x:+.2f}"))
    big = m[m.rel_change_pct > 10].sort_values("rel_change_pct", ascending=False)
    print(f"\n量级变化 >10 % 的格：{len(big)}")
    if len(big):
        print(big[["zone", "var", "reference", "stage", "diff_median_old",
                   "diff_median_new", "rel_change_pct"]]
              .head(25).to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\n各区 overmature vs mature 的 GSL：")
    g = m[(m["var"] == "growing") & (m.reference == 4) & (m.stage == "Overmature")]
    print(g[["zone", "diff_median_old", "diff_median_new", "rel_change_pct",
             "ci_lo_new", "ci_hi_new"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    return m


def compare_hsp():
    o = pd.read_csv(OLD_H).rename(columns={c: c + "_old" for c in
                                           ["n", "n_fit", "common_lo", "common_hi",
                                            "H", "S", "P", "edge_frac"]})
    n = pd.read_csv(NEW_H).rename(columns={c: c + "_new" for c in
                                           ["n", "n_fit", "common_lo", "common_hi",
                                            "H", "S", "P", "edge_frac"]})
    m = o.merge(n, on=["zone", "stage", "age_level"], how="outer")
    m["dH_pct"] = 100 * (m.H_new - m.H_old) / m.H_old.abs()
    m["dS_pct"] = 100 * (m.S_new - m.S_old) / m.S_old.abs()
    m["dP"] = m.P_new - m.P_old
    m.to_csv(os.path.join(IMP, "compare_hsp.csv"), index=False)
    print("\n" + "=" * 78)
    print("B. TC–SSM 曲线三性质 H / S / P（点估计，无 bootstrap）")
    print("=" * 78)
    print(f"格数 {len(m)}（旧 {len(o)}、新 {len(n)}）；"
          f"|dH| 中位 {m.dH_pct.abs().median():.1f} %；"
          f"|dS| 中位 {m.dS_pct.abs().median():.1f} %；"
          f"|dP| 中位 {m.dP.abs().median():.3f}")
    print(f"|dH| > 5 % 的格：{int((m.dH_pct.abs() > 5).sum())}/{len(m)}")
    print(m[["zone", "stage", "n_old", "n_new", "H_old", "H_new", "dH_pct",
             "S_old", "S_new", "P_old", "P_new"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return m


def compare_support():
    o = pd.read_csv(OLD_S).rename(columns={"n": "n_old", "ssm_p2": "p2_old",
                                           "ssm_p98": "p98_old",
                                           "ssm_median": "med_old"})
    n = pd.read_csv(NEW_S).rename(columns={"n": "n_new", "ssm_p2": "p2_new",
                                           "ssm_p98": "p98_new",
                                           "ssm_median": "med_new"})
    m = o.merge(n, on=["zone", "stage", "age_level"], how="outer")
    m["n_pct"] = 100 * (m.n_new - m.n_old) / m.n_old
    m.to_csv(os.path.join(IMP, "compare_support.csv"), index=False)
    print("\n" + "=" * 78)
    print("C. 每格样本量与共同水分范围")
    print("=" * 78)
    print(m[["zone", "stage", "n_old", "n_new", "n_pct", "p2_old", "p2_new",
             "p98_old", "p98_new"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return m


if __name__ == "__main__":
    compare_contrasts()
    compare_hsp()
    compare_support()
