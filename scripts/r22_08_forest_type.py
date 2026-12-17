# -*- coding: utf-8 -*-
"""R2-2 D7 —— F：森林类型子集检验（回应"account for forest type"）。

设计
----
森林类型（MCD12Q1）只在部分像元上有标签，因此不能像起源那样进全样本模型。
本脚本把"能否用林型控制"拆成两个可分开的量：

    F0  y ~ C(age_level)                              全样本未调整（正文口径）
    S0  y ~ C(age_level)                              有标签子集未调整
    S1  y ~ C(age_level) + 地形样条                    子集 + 地形
    S2  y ~ C(age_level) + 地形样条 + C(forest_type)   子集 + 地形 + 林型

对比量均为"该 stage 相对 mature 的边际差"（协变量取子集中位数）。

分解（都以 F0 为起点，均在同一条对比上）：

    att_selection = (S0 - F0)/F0     子集本身带来的偏移（选择效应）
    att_terrain   = (S1 - S0)/S0     地形再调整
    att_ft        = (S2 - S1)/S1     林型再调整 ← 审稿人要的那个数
    att_total     = (S2 - F0)/F0     合计

判读
----
- **material**：全样本未调整 |F0| ≥ 2 d 且 95% CI 不含 0（与 Gate 2 同门槛）。
- 林型"吸收掉"对比 = att_ft > 0.30 或符号翻转。
- 若 selection 已经很大，说明子集本身不可比，任何子集内的结论都只能当敏感性检验。

林型水平：区内计数 < 100 的类型剔除（否则矩阵秩亏；STZ 的 DNF 只出现在 stage 3，
PZ 的 DNF 只出现 1 个像元）。剔除清单写入输出表 `forest_types_dropped`。

输出
----
out/F_forest_type_primary.csv
R2_2_forest_type_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV_ROOT, "out", "r2_2")

TARGETS = ["growing", "greenup", "dormancy"]
TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
REF = 4
BLOCK = 50000.0
TERRAIN = "bs(dem, df=5) + bs(slope, df=5) + np.sin(asp) + np.cos(asp)"
MIN_TYPE_N = 100


def prep(d):
    d = d[d[KEEP]].copy()
    d["asp"] = np.deg2rad(d["aspect"].astype(float))
    d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["asp"])]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


def fit(formula, d, y):
    yv, X = patsy.dmatrices(f"{y} ~ {formula}", d, return_type="dataframe")
    r = np.linalg.matrix_rank(np.asarray(X))
    if r < X.shape[1]:
        raise ValueError(f"设计矩阵秩亏：{X.shape[1]} 列，秩 {r}（{formula[:50]}）")
    m = sm.OLS(np.asarray(yv).ravel(), X).fit(
        cov_type="cluster", cov_kwds={"groups": d["_blk"].values}, use_t=True)
    return m, X


def contrasts(m, X, med, levels, extra=None):
    """各 stage 相对 REF 的边际差与 95% CI；extra 为其它协变量的中位值。"""
    rows = []
    for lv in levels:
        r = dict(age_level=lv, dem=med["dem"], slope=med["slope"], asp=med["asp"])
        if extra:
            r.update(extra)
        rows.append(r)
    Xp = patsy.build_design_matrices([X.design_info], pd.DataFrame(rows))[0]
    beta, V = np.asarray(m.params), np.asarray(m.cov_params())
    ref = levels.index(REF)
    out = {}
    for i, lv in enumerate(levels):
        if lv == REF:
            out[lv] = (0.0, 0.0, 0.0)
            continue
        c = Xp[i] - Xp[ref]
        est = float(c @ beta)
        se = float(np.sqrt(max(c @ V @ c, 0.0)))
        out[lv] = (est, est - 1.96 * se, est + 1.96 * se)
    return out


def ratio(a, b):
    return np.nan if b == 0 else (a - b) / b


def main():
    allz = pd.read_pickle(os.path.join(OUT, f"r2_2_table_{RULE}.pkl"))
    rows, drops_log = [], []

    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        d = prep(allz[allz.zone == code])
        if REF not in d["age_level"].unique():
            print(f"{code}: 无 mature 参照，跳过")
            continue
        sub = d[d["ft_cov"] > 0].copy()
        # 类型水平：少于 MIN_TYPE_N 的剔除（避免秩亏与小格不稳）
        cnt = sub["forest_type_dom"].value_counts()
        keep_types = [t for t in cnt.index if t != "" and cnt[t] >= MIN_TYPE_N]
        dropped = [f"{t}({int(cnt[t])})" for t in cnt.index
                   if t != "" and cnt[t] < MIN_TYPE_N]
        sub = sub[sub["forest_type_dom"].isin(keep_types)].copy()
        sub["ftype"] = sub["forest_type_dom"].astype(str)
        if len(keep_types) < 2:
            print(f"{code}: 可用林型 <2（{keep_types}），跳过林型调整")
        lvls = sorted(sub["age_level"].unique().tolist())
        print(f"\n{code}: n_full={len(d)} n_sub={len(sub)} stages={lvls} "
              f"types={keep_types} dropped={dropped}", flush=True)
        drops_log.append(dict(zone=code, types_used=";".join(keep_types),
                              types_dropped=";".join(dropped)))

        for y in TARGETS:
            dfull = d[np.isfinite(d[y])]
            dsub = sub[np.isfinite(sub[y])]
            if len(dsub) < 200:
                continue
            med = dsub[["dem", "slope", "asp"]].median()
            cnt_lv = dsub["age_level"].value_counts().to_dict()
            m0f, X0f = fit("C(age_level)", dfull, y)
            cF = contrasts(m0f, X0f, med, lvls)
            m0, X0 = fit("C(age_level)", dsub, y)
            cS0 = contrasts(m0, X0, med, lvls)
            m1, X1 = fit(f"C(age_level) + {TERRAIN}", dsub, y)
            cS1 = contrasts(m1, X1, med, lvls)
            if len(keep_types) >= 2:
                m2, X2 = fit(f"C(age_level) + {TERRAIN} + C(ftype)", dsub, y)
                medt = {"ftype": sub["ftype"].mode().iloc[0]}
                cS2 = contrasts(m2, X2, med, lvls, extra=medt)
            else:
                cS2 = {lv: (np.nan, np.nan, np.nan) for lv in lvls}

            for lv in lvls:
                if lv == REF:
                    continue
                ef, lf, hf = cF[lv]
                e0, l0, h0 = cS0[lv]
                e1, l1, h1 = cS1[lv]
                e2, l2, h2 = cS2[lv]
                # 子集内该 stage 与参照组都至少 100 个像元，否则比值不稳定
                n_lv = int(cnt_lv.get(lv, 0))
                n_rf = int(cnt_lv.get(REF, 0))
                if n_lv < 100 or n_rf < 100:
                    e2 = l2 = h2 = np.nan
                material = bool(abs(ef) >= 2.0 and not (lf <= 0 <= hf))
                rows.append(dict(
                    zone=code, target=y, stage=STAGE.get(lv, lv), age_level=lv,
                    n_full=len(dfull), n_sub=len(dsub),
                    n_stage_sub=n_lv, n_ref_sub=n_rf,
                    types_used=";".join(keep_types),
                    diff_full=ef, lo_full=lf, hi_full=hf,
                    diff_sub=e0, lo_sub=l0, hi_sub=h0,
                    diff_sub_terrain=e1, lo_terrain=l1, hi_terrain=h1,
                    diff_sub_ft=e2, lo_ft=l2, hi_ft=h2,
                    att_selection=ratio(e0, ef),
                    att_terrain=ratio(e1, e0),
                    att_ft=ratio(e2, e1),
                    att_total=ratio(e2, ef),
                    material=material,
                    sign_flip_ft=bool(np.sign(e2) != np.sign(ef)) if np.isfinite(e2) else np.nan,
                    ci_crosses_ft=bool(l2 <= 0 <= h2) if np.isfinite(l2) else np.nan,
                ))
            print(f"  {y:9s} n_sub={len(dsub):6d} levels={lvls}", flush=True)

    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(OUT, f"F_forest_type_{RULE}.csv"), index=False)
    pd.DataFrame(drops_log).to_csv(
        os.path.join(OUT, f"F_forest_type_types_{RULE}.csv"), index=False)

    # ---------- 摘要 ----------
    mat = a[a.material].copy()
    L = ["# R2-2 森林类型子集检验（D7）\n",
         "由 `08_F_forest_type.py` 生成。设计见脚本头部。\n",
         f"- 全样本实质对比（|F0| ≥ 2 d 且 CI 不含 0）：**{len(mat)}** 个",
         f"- 其中子集内两侧均 ≥100 像元、林型调整可估：**{int(mat.att_ft.notna().sum())}** 个",
         f"- 可估的对比中，|att_ft| ≤ 0.30、不翻转且调整后 CI 不含 0："
         f"**{int(((mat.att_ft.abs() <= 0.30) & (~mat.sign_flip_ft.astype(bool)) & (~mat.ci_crosses_ft.astype(bool))).sum())}** 个\n",
         "## 分项中位衰减（仅实质对比）\n",
         "| 区 | 实质对比 | 选择效应 | 地形 | 林型 | 合计 |", "|---|---|---|---|---|---|"]
    for z in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        s = mat[mat.zone == z]
        if not len(s):
            continue
        L.append(f"| {z} | {len(s)} | {s.att_selection.median():+.2f} | "
                 f"{s.att_terrain.median():+.2f} | {s.att_ft.median():+.2f} | "
                 f"{s.att_total.median():+.2f} |")
    L.append("")
    L.append("## 逐对比明细（Overmature − Mature）\n")
    L.append("| 区 | 指标 | 全样本 Δ | 子集 Δ | +地形 | +林型 | att_ft | 符号翻转 |")
    L.append("|---|---|---|---|---|---|---|---|")
    om = mat[mat.age_level == 5]
    for _, r in om.iterrows():
        L.append(f"| {r.zone} | {TAG[r.target]} | {r.diff_full:+.1f} | {r.diff_sub:+.1f} | "
                 f"{r.diff_sub_terrain:+.1f} | {r.diff_sub_ft:+.1f} | "
                 f"{r.att_ft:+.2f} | {'是' if r.sign_flip_ft else '否'} |")
    L.append("")
    L.append("## 使用的林型水平\n")
    L.append("| 区 | 纳入 | 剔除（计数 <100） |")
    L.append("|---|---|---|")
    for r in drops_log:
        L.append(f"| {r['zone']} | {r['types_used']} | {r['types_dropped'] or '—'} |")
    open(os.path.join(HERE, "R2_2_forest_type_summary.md"), "w",
         encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
