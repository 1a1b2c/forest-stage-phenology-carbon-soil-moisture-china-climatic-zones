# -*- coding: utf-8 -*-
"""S19 — QA 口径敏感性：primary(keep_frac) vs strict(keep_max5) 的结果对比（R2-4）。

B1 主口径在方案里已定为 keep_frac（≥50 % 的 5×5 支持 QA≤1），strict 是每像元都过关。
本脚本把两套结果并排，回答审稿人"结论是否依赖 QA 阈值"。

比较三块
--------
1. **S06 的 H/S/P**：每 zone × stage × 分量，两口径各取一份，看方向与量级。
2. **S12 的 winner**：18 组（zone × target，TC/BIO），看判定是否翻转。
3. **每格的样本损失**：strict / primary 的 n 之比。

判定规则（事先定）
------------------
- winner 在两口径下**相同** → 稳健。
- winner 从"A_higher"变成"indistinguishable" → 显著性依赖 QA（样本量下降所致），
  正文只能写"在严格 QA 下不再可分辨"。
- winner 从"A_higher"变成"B_higher" → **实质翻转**，该句必须撤。

输出
----
out/qa_compare/qa_s06_compare.csv
out/qa_compare/qa_s12_compare.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

FIG5 = os.path.join(REV_ROOT, "out", "fig5")
OUT = os.path.join(REV_ROOT, "out", "qa_compare")
os.makedirs(OUT, exist_ok=True)


def main():
    # ---------- 1. S06 ----------
    a = pd.read_csv(os.path.join(FIG5, "fig5_hsp_primary.csv"))
    b = pd.read_csv(os.path.join(FIG5, "fig5_hsp_strict.csv"))
    k = ["zone", "stage", "age_level"]        # fig5_hsp 只有 TC，没有 component 列
    m = a.merge(b, on=k, suffixes=("_pri", "_str"))
    m["n_ratio"] = m.n_str / m.n_pri
    for c in ["H", "S", "P"]:
        m[f"d_{c}"] = m[f"{c}_str"] - m[f"{c}_pri"]
    m["H_sign_same"] = np.sign(m.H_pri) == np.sign(m.H_str)
    m.to_csv(os.path.join(OUT, "qa_s06_compare.csv"), index=False)

    pd.set_option("display.width", 200)
    print("== S06：样本损失 ==")
    print(f"  n_ratio 中位 {m.n_ratio.median():.3f}，最小 {m.n_ratio.min():.3f}，"
          f"<0.5 的格 {int((m.n_ratio < 0.5).sum())}/{len(m)}")
    print("\n== S06：H 的符号（primary vs strict）==")
    print(f"  H 符号一致 {int(m.H_sign_same.sum())}/{len(m)}")
    print("\n== S06：H 的相对差 |ΔH|/|H_pri| 中位 ==")
    rel = (m.d_H.abs() / m.H_pri.abs()).replace([np.inf, -np.inf], np.nan)
    m["rel_dH"] = rel
    print(f"  rel_dH 中位 {m.rel_dH.median():.3f}")

    # ---------- 2. S12 ----------
    s = pd.read_csv(os.path.join(FIG5, "r2_7_summary_primary.csv"))
    t = pd.read_csv(os.path.join(FIG5, "r2_7_summary_strict.csv"))
    k2 = ["zone", "component", "target", "tag", "stage", "age_level"]
    j = s.merge(t, on=k2, suffixes=("_pri", "_str"))
    j["same"] = j.winner_pri == j.winner_str
    j["kind"] = np.select(
        [j.same,
         (j.winner_str == "indistinguishable"),
         (j.winner_pri == "indistinguishable"),
         (j.winner_pri.str.replace("_higher", "") == j.winner_str.str.replace("_higher", ""))],
        ["same", "lost_significance", "gained_significance", "category_changed"],
        default="REVERSED")
    j.to_csv(os.path.join(OUT, "qa_s12_compare.csv"), index=False)
    print("\n== S12：winner 两口径对比 ==")
    print(j.groupby("kind").size().to_string())
    print("\n翻转的组：")
    rev = j[j.kind.isin(["REVERSED", "category_changed"])]
    if len(rev):
        print(rev[["zone", "component", "tag", "winner_pri", "winner_str"]]
              .to_string(index=False))
    print("\n== 按区的稳健比例（winner 相同）==")
    print(j.groupby("zone").same.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
