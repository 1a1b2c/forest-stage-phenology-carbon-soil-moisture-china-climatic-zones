# -*- coding: utf-8 -*-
"""S13 — μ±σ 的 **zone 级绝对阈值**敏感性（R2-8 §7 可选加固 / W3）。

审稿人的原话是 "these categories describe spatial contrasts, rather than
temporal advancement or delay"。原本的类别是 **zone × stage 组内**的 μ±σ，
所以同一条"long-GSL"曲线在不同 stage 之间并不可比。本脚本把阈值改成
**整个 zone 共用一套 μ±σ**（跨 stage 的绝对阈值），再重算同一批曲线：

* 若 top 类别、H 排序、峰值位置基本不变 → 组内阈值的选择不影响结论；
* 若变化很大 → 必须承认类别定义本身驱动了部分结果。

只算点估计（不做 bootstrap）——这一项比的是"换个阈值定义，结论变不变"，
不是给新的 CI。CI 仍以 S07 的 stage 级阈值结果为准。

口径其余部分与 S07 完全一致：TC = SOC_tC/ha+AGBC+BGBC、QA keep_frac、
LOWESS frac=0.6、共同范围 = 三类别 SSM[p2,p98] 交集、每格上限 5000 点、
n<100 灰显。

用法
----
    python s13_zone_abs_threshold.py

输出
----
out/fig5/zone_abs_hsp_primary.csv   每 zone×target×stage×category 的 H/S/P
out/fig5/zone_abs_compare_primary.csv  与 S07（stage 级阈值）的逐组对比
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index
from s07_fig5_tc_ssm_categories import (assign_cat, cap_sample, common_range,
                                 fit_curve, metrics, CAT, TARGETS, STAGE)

RULE = os.environ.get("S13_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "fig5")
CODES = os.environ.get("S13_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
FRAC = 0.6
CAP = 5000
BLOCK = 50000.0
MIN_N = 100
GRID = 200
SEED = 20261022


def main():
    rng = np.random.RandomState(SEED)
    rows = []
    t0 = time.time()
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        d = d[d["TC"].notna() & (d["TC"] > 0) & (d["soil_humid"] > 0)]
        _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
        d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))
        print(f"\n{code}: n={len(d)}", flush=True)
        for tgt, tag in TARGETS:
            v = d[tgt].values.astype(float)
            ok = np.isfinite(v)
            # ---- 关键改动：阈值来自整个 zone，而不是 zone × stage ----
            cat_zone = np.full(len(d), np.nan)
            cat_zone[ok] = assign_cat(v[ok], 1.0, "sigma")
            d["cat_z"] = cat_zone
            for lvl, g in d.groupby("age_level"):
                g = g[np.isfinite(g["cat_z"])].copy()
                if len(g) < 20:
                    continue
                g["cat"] = g["cat_z"].astype(int)
                groups = {c: g[g.cat == c] for c in (1, 2, 3)}
                if any(len(groups[c]) == 0 for c in (1, 2, 3)):
                    print(f"   {STAGE[int(lvl)]:11s} {tag}: 绝对阈值下有类别为空，跳过")
                    continue
                lo, hi = common_range([groups[c] for c in (1, 2, 3)])
                if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    continue
                grid = np.linspace(lo, hi, GRID)
                for c in (1, 2, 3):
                    gc = groups[c]
                    if len(gc) < 10 or gc["soil_humid"].nunique() < 10:
                        continue
                    s = cap_sample(gc, rng)
                    yc = fit_curve(s.soil_humid.values, s.TC.values, grid)
                    H, S, P = metrics(grid, yc)
                    rows.append(dict(zone=code, target=tgt, tag=tag,
                                     stage=STAGE[int(lvl)], age_level=int(lvl),
                                     category=CAT[c], n=len(gc),
                                     common_lo=lo, common_hi=hi,
                                     H=H, S=S, P=P,
                                     grey=len(gc) < MIN_N))
                print(f"   {STAGE[int(lvl)]:11s} {tag}: "
                      f"n={[len(groups[c]) for c in (1,2,3)]}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"zone_abs_hsp_{RULE}.csv"), index=False)

    # ------------- 与 S07 逐组对比 -------------
    base = pd.read_csv(os.path.join(OUT, f"cat_hsp_{RULE}.csv"))
    key = ["zone", "target", "stage", "category"]
    m = base.merge(out, on=key, suffixes=("_stage", "_zone"), how="inner")
    m = m[(~m.grey_stage) & (~m.grey_zone)]
    rows2 = []
    for (z, t, s), g in m.groupby(["zone", "target", "stage"]):
        if len(g) < 3:
            continue
        from scipy.stats import spearmanr
        rho = spearmanr(g.H_stage, g.H_zone).correlation
        top_s = g.loc[g.H_stage.idxmax(), "category"]
        top_z = g.loc[g.H_zone.idxmax(), "category"]
        rows2.append(dict(zone=z, target=t, stage=s, n_cat=len(g),
                          rho_H=rho, top_stage=top_s, top_zone=top_z,
                          same_top=top_s == top_z,
                          dP_high=(g.set_index("category").P_zone.get("high", np.nan)
                                   - g.set_index("category").P_stage.get("high", np.nan)),
                          common_lo_diff=(g.common_lo_zone.iloc[0]
                                          - g.common_lo_stage.iloc[0]),
                          common_hi_diff=(g.common_hi_zone.iloc[0]
                                          - g.common_hi_stage.iloc[0])))
    cmp = pd.DataFrame(rows2)
    cmp.to_csv(os.path.join(OUT, f"zone_abs_compare_{RULE}.csv"), index=False)
    print(f"\n可比组 {len(cmp)}；top 类别相同 {cmp.same_top.mean():.0%}；"
          f"ρ(H) 中位 {cmp.rho_H.median():.2f}")
    print(cmp.groupby("zone").agg(n=("same_top", "size"),
                                  same=("same_top", "mean"),
                                  rho=("rho_H", "median")).round(2).to_string())
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
