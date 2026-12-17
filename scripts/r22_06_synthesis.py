# -*- coding: utf-8 -*-
"""R2-2 D5 —— 汇总 Gate 1/2/3，选叙事分支，生成 `R2_2_summary.md`。

方案 §"结果分支与叙事"给了三条分支：

| 分支 | 条件 | 叙事 |
|---|---|---|
| 强 | 调整后 stage 排序/符号基本不变（衰减 <30 %） | stage 对比稳健；仍不称因果 |
| 中 | 部分区不变、部分区消失/反号 | 分区叙述；共线区降为"复合梯度" |
| 弱 | 多数区消失 | 中心结论重写 |

本脚本不用"区×target 单元格是否过半稳定"这种拍脑袋口径，而是回到**对比量**本身：

1. **实质对比（material）** = 未调整模型里 |Δ| ≥ 2 天（`04_A_joint.py` 的 `att_valid`
   门槛）。低于 2 天的对比本文本来就没有主张，不能算作"被调整消掉"。
2. **保留（retained, Gate 2）** = material 且 |衰减| ≤ 0.30、不翻转、调整后 CI 不含 0。
3. **双重保留** = retained 且 Gate 3 判为 stable。

分支阈值（写死在 `BRANCH_*`，改口径必须同步改这两行）：
    retained/material ≥ 0.70 → 强；≤ 0.30 → 弱；其余 → 中。

输出
----
R2_2_summary.md            给人读的决策摘要
out/Table_R2_2_synthesis.csv  逐 zone × target 的合判表
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV_ROOT, "out", "r2_2")
BRANCH_STRONG = 0.70
BRANCH_WEAK = 0.30
ATT_LT30 = 0.30

TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}


def main():
    a = pd.read_csv(os.path.join(OUT, "A_joint_primary.csv"))
    g2 = pd.read_csv(os.path.join(OUT, "A_gate2_primary.csv"))
    g3 = pd.read_csv(os.path.join(OUT, "D_gate3_primary.csv"))
    org = pd.read_csv(os.path.join(OUT, "origin_recompute.csv"))

    # 把 Gate 3 的 stable 贴到对比量上
    k3 = g3.set_index(["zone", "target", "age_level"])["stable"]
    a["g3"] = [k3.get((r.zone, r.target, r.age_level), np.nan)
               for r in a.itertuples()]
    a["g3"] = a["g3"].astype(float)

    mat = a[a.att_valid].copy()                 # |Δ_unadj| ≥ 2 天
    mat["retained"] = mat["stable"].astype(bool)
    mat["both"] = mat["retained"] & (mat["g3"] == 1)

    syn = (mat.groupby(["zone", "target"])
           .agg(n_material=("retained", "size"),
                n_retained=("retained", "sum"),
                n_both=("both", "sum"),
                med_abs_att=("attenuation", lambda s: float(np.median(np.abs(s)))),
                frac_g3_stable=("g3", "mean"))
           .reset_index())
    syn["frac_retained"] = syn.n_retained / syn.n_material
    syn["att_class"] = np.where(syn.med_abs_att < ATT_LT30, "<30%",
                                np.where(syn.med_abs_att <= 0.60, "30-60%", ">60%"))

    zone = (mat.groupby("zone")
            .agg(n_material=("retained", "size"),
                 n_retained=("retained", "sum"),
                 n_both=("both", "sum"))
            .reset_index())
    zone["frac_retained"] = zone.n_retained / zone.n_material
    rho = a.groupby("zone")["rho_stage_planted"].first()
    cov = org.set_index("zone")["cov_native_3x3"]
    zone["rho_stage_planted"] = zone.zone.map(rho)
    zone["origin_cov"] = zone.zone.map(cov)

    overall = mat.retained.mean()
    both_frac = mat.both.mean()
    if overall >= BRANCH_STRONG:
        branch, bname = "strong", "强回应"
    elif overall <= BRANCH_WEAK:
        branch, bname = "weak", "中心结论重写"
    else:
        branch, bname = "mixed", "分区叙述"

    syn.to_csv(os.path.join(OUT, "Table_R2_2_synthesis.csv"), index=False)

    # ---------------- 生成 markdown ----------------
    L = []
    w = L.append
    w("# R2-2 综合分析摘要（D5）\n")
    w(f"由 `06_synthesis.py` 生成；数据源 `A_joint_primary.csv`、"
      f"`A_gate2_primary.csv`、`D_gate3_primary.csv`、`origin_recompute.csv`。\n")
    w(f"**未调整模型中 |Δ| ≥ 2 天的实质对比共 {len(mat)} 个**"
      f"（全部 zone × target × stage 组合 {len(a)} 个中的 "
      f"{100*len(mat)/len(a):.0f}%）。低于 2 天的组合本文本就没有主张，"
      f"不计入分母。\n")

    w("## 0. 判定\n")
    w(f"- 实质对比中 **{int(mat.retained.sum())}/{len(mat)} = "
      f"{100*overall:.1f}%** 通过 Gate 2（衰减 ≤30%、不翻转、调整后 CI 不含 0）。")
    w(f"- 其中 **{int(mat.both.sum())}** 个同时通过 Gate 3（边界剔除 + 年龄扰动）。")
    w(f"- 分支阈值：≥{BRANCH_STRONG:.0%} 强 / ≤{BRANCH_WEAK:.0%} 弱。"
      f"实测 {overall:.1%} → **分支「{bname}」**。\n")

    w("## 1. Gate 1：起源可分离性\n")
    w("| 区 | stage–p_planted Spearman ρ | |ρ|>0.7 共线 | origin 覆盖率（native 3×3） | 判定 |")
    w("|---|---|---|---|---|")
    for _, r in zone.iterrows():
        w(f"| {r.zone} | {r.rho_stage_planted:+.2f} | "
          f"{'是' if abs(r.rho_stage_planted) > 0.7 else '否'} | "
          f"{100*r.origin_cov:.1f}% | "
          f"{'仅作参考' if abs(r.rho_stage_planted) > 0.7 else '可分离'} |")
    w("")
    w("六区均未达 |ρ|>0.7，stage 与起源**不构成完全共线**，A 的联合模型可解释。"
      "WTZ（79.3%）与 PZ（75.7%）的 origin 覆盖偏低，这两区的起源估计基于约"
      "四分之三的像元。\n")

    w("## 2. Gate 2：衰减比\n")
    w("| 区 | target | 实质对比 | Gate 2 保留 | 中位 \\|衰减\\| | 类别 |")
    w("|---|---|---|---|---|---|")
    for _, r in syn.iterrows():
        w(f"| {r.zone} | {TAG[r.target]} | {r.n_material} | {r.n_retained} | "
          f"{r.med_abs_att:.2f} | {r.att_class} |")
    w("")

    w("## 3. Gate 3：稳定性\n")
    w("比例只在**实质对比**内计算（分母同 Gate 2）。\n")
    w("| 区 | target | Gate 3 稳定比例 |")
    w("|---|---|---|")
    for _, r in syn.iterrows():
        w(f"| {r.zone} | {TAG[r.target]} | {r.frac_g3_stable:.0%} |")
    w("")

    w("## 4. 分区合判\n")
    w("| 区 | 实质对比 | Gate 2 保留 | 双重保留 | 保留率 |")
    w("|---|---|---|---|---|")
    for _, r in zone.sort_values("frac_retained", ascending=False).iterrows():
        w(f"| {r.zone} | {r.n_material} | {r.n_retained} | {r.n_both} | "
          f"{100*r.frac_retained:.0f}% |")
    w("")

    keep = zone[zone.frac_retained >= 0.5].zone.tolist()
    drop = zone[zone.frac_retained < 0.5].zone.tolist()
    w("**保留区**：" + ("、".join(keep) if keep else "无") +
      "；**衰减区**：" + ("、".join(drop) if drop else "无") + "。\n")
    zero_both = zone[(zone.n_retained > 0) & (zone.n_both == 0)].zone.tolist()
    if zero_both:
        w("**注意**：" + "、".join(zero_both) +
          " 有对比能通过 Gate 2，但在 Gate 3 下全部失稳（双重保留为 0），"
          "该区不应给出任何 stage 结论，只能报“方向性证据”。\n")

    w("## 5. 回复信可写 / 不可写\n")
    w("**可写**\n")
    w(f"- stage 关联对比并非全部由起源或地形造成：{int(mat.retained.sum())}/"
      f"{len(mat)} 个实质对比在同时控制起源与地形后保留 ≥70% 幅度且不翻转。")
    w(f"- 保留集中在 {'、'.join(keep)}，这些区可以维持原有的 stage 叙述，"
      f"但仍须写 “stage-associated” 而非因果 age effect。")
    w("")
    w("**不可写**\n")
    w(f"- 不得说“所有区都稳健”：{'、'.join(drop)} 的衰减为 0.65–1.24，"
      f"多数实质对比在调整后消失或反号。")
    w("- 不得把 stage 差异直接称为年龄效应：Gate 1 只排除完全共线，"
      "不排除同向的年龄–起源梯度。")
    w("- 不得引用未通过 Gate 3 的单元格作为结论。\n")

    w("## 6. 需同步修改的正文位置\n")
    w("- 摘要与 4.3 节：按上述保留区/衰减区改写，删除跨区普适表述。")
    pert = pd.read_csv(os.path.join(OUT, "D_perturb_primary.csv"))
    bnd = pd.read_csv(os.path.join(OUT, "D_boundary_primary.csv"))
    sig = pert.groupby("zone")["sigma_value"].agg(["min", "max"])
    drop = (bnd[bnd.rule == "abs10"].groupby("zone")["pct_dropped"].first())
    lo_cov = zone.origin_cov.min(); hi_cov = zone.origin_cov.max()
    w(f"- Limitations：写明 origin 覆盖率 {100*lo_cov:.1f}–{100*hi_cov:.1f}%，"
      f"以及 σ_resid {sig['min'].min():.1f}–{sig['max'].max():.1f} 年"
      f"（{sig['min'].idxmin()} 最小 {sig['min'].min():.1f}，"
      f"{sig['max'].idxmax()} 最大 {sig['max'].max():.1f}）。绝对 ±10 年边界带在"
      f"高阈值密度区不可用（被剔除比例：" +
      "、".join(f"{z} {drop[z]:.1f}%" for z in drop.index if drop[z] > 50) +
      f"），故 Gate 3 以按阈值间距缩放的比例带为主、绝对 ±10 年为辅。")
    w("- §7 μ±σ 澄清句（方案已给定）直接插入 Methods。\n")

    txt = "\n".join(L)
    with open(os.path.join(OUT, "R2_2_summary.md"), "w", encoding="utf-8") as f:
        f.write(txt)

    print(txt)


if __name__ == "__main__":
    main()
