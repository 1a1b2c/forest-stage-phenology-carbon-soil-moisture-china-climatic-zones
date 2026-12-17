# -*- coding: utf-8 -*-
"""R2-2 D2 — 阶段内的天然林 vs 人工林对比（Gate 1 之后的可行设计）。

原方案的 "natural-only / planted-only 各自的阶段曲线" 不可行：人工林几乎只出现在
Young/HalfMature（人工林本身年轻），跨阶段比 origin 与 stage 完全混淆。
改为**同一阶段内**比较 natural 与 planted，起源效应不再与阶段效应混淆。

口径
----
* natural : frac_planted_native < 0.1
* planted : frac_planted_native > 0.9
* 每组每格 n >= 500 才做（Gate 1）
* 50 km 分块配对：块内两组各 >= 5 点，取块内中位数差，报块间中位数 + bootstrap 95 %
* 同时报两组的地形中位数，用于判断"可比性"

输出 out/B_within_stage.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT as REV, tile_index  # noqa: E402

OUT = os.path.join(REV, "out", "r2_2")
os.makedirs(OUT, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
VARS = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
BLOCK = 50000.0
MIN_N_GROUP = 500
MIN_N_BLOCK = 5
B = 1000
SEED = 20261020


def boot_ci(vals, rng, B=B):
    idx = rng.randint(0, len(vals), size=(B, len(vals)))
    med = np.median(vals[idx], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def main():
    rule = sys.argv[1] if len(sys.argv) > 1 else "primary"
    d = pd.read_pickle(os.path.join(OUT, f"r2_2_table_{rule}.pkl"))
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))

    rng = np.random.RandomState(SEED)
    recs = []
    for (zone, lvl), g in d.groupby(["zone", "age_level"]):
        nat = g[g.frac_planted_native < 0.1]
        pla = g[g.frac_planted_native > 0.9]
        if len(nat) < MIN_N_GROUP or len(pla) < MIN_N_GROUP:
            recs.append(dict(zone=zone, stage=STAGE[int(lvl)], var="",
                             n_natural=len(nat), n_planted=len(pla),
                             gate="insufficient", n_blocks=0,
                             diff_median=np.nan, ci_lo=np.nan, ci_hi=np.nan))
            continue
        for var, name in VARS.items():
            a = nat[["_blk", var]].dropna()
            b = pla[["_blk", var]].dropna()
            a = a.rename(columns={var: "y"}).assign(grp=0)
            b = b.rename(columns={var: "y"}).assign(grp=1)
            m = pd.concat([a, b])
            cnt = m.groupby(["_blk", "grp"]).size().unstack(fill_value=0)
            if 0 not in cnt or 1 not in cnt:
                continue
            ok = cnt.index[(cnt[0] >= MIN_N_BLOCK) & (cnt[1] >= MIN_N_BLOCK)]
            if len(ok) < 3:
                continue
            med = (m[m._blk.isin(ok)].groupby(["_blk", "grp"])["y"]
                   .median().unstack())
            vals = (med[1] - med[0]).dropna().values.astype(float)
            if len(vals) < 3:
                continue
            lo, hi = boot_ci(vals, rng)
            recs.append(dict(
                zone=zone, stage=STAGE[int(lvl)], var=name,
                n_natural=len(a), n_planted=len(b), gate="ok", n_blocks=len(vals),
                diff_median=float(np.median(vals)), ci_lo=lo, ci_hi=hi,
                nat_gsl=float(a.y.median()) if name == "GSL" else np.nan,
                pla_gsl=float(b.y.median()) if name == "GSL" else np.nan,
                nat_dem=float(nat["dem"].median()), pla_dem=float(pla["dem"].median()),
                nat_slope=float(nat["slope"].median()), pla_slope=float(pla["slope"].median()),
                nat_lat=float(nat["lat"].median()), pla_lat=float(pla["lat"].median())))
            print(f"{zone} {STAGE[int(lvl)]:11s} {name:4s} n={len(a)}/{len(b)} "
                  f"blocks={len(vals):3d} Δ={np.median(vals):+6.2f} [{lo:+.2f},{hi:+.2f}]")

    t = pd.DataFrame(recs)
    t.to_csv(os.path.join(OUT, f"B_within_stage_{rule}.csv"), index=False)
    print(f"\nwrote {len(t)} rows")

    # ---------------- 地形/位置调整后的对比 ----------------
    # 天然与人工在 dem/lat 上差得很远（PZ Mature: 3926 vs 3331 m; lat 30.1 vs 33.7），
    # 50 km 分块配对并不能消掉这种"分区占位"差异。这里用样条把 dem/slope/lon/lat
    # 都吸收掉，再看 origin 系数还剩多少；簇稳健 SE 按 50 km 块。
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    print("\n== 地形/位置调整后的 planted 系数（对照未调整的中位数差）==")
    adj = []
    for (zone, lvl), g in d.groupby(["zone", "age_level"]):
        g = g[g.frac_planted_native.notna()].copy()
        g["origin"] = np.where(g.frac_planted_native < 0.1, "nat",
                               np.where(g.frac_planted_native > 0.9, "pla", "mix"))
        g = g[g.origin != "mix"].copy()
        if len(g[g.origin == "nat"]) < MIN_N_GROUP or len(g[g.origin == "pla"]) < MIN_N_GROUP:
            continue
        for var, name in VARS.items():
            s = g.dropna(subset=[var, "dem", "slope", "lon", "lat"]).copy()
            if s.origin.nunique() < 2 or len(s) < 2 * MIN_N_GROUP:
                continue
            try:
                m = smf.ols(f"{var} ~ C(origin) + bs(dem,5) + bs(slope,5) + "
                            f"bs(lon,5) + bs(lat,5)", data=s).fit(
                    cov_type="cluster", cov_kwds={"groups": s["_blk"]})
            except Exception as e:      # 空分箱等
                print(f"  skip {zone} {STAGE[int(lvl)]} {name}: {e}")
                continue
            raw = t[(t.zone == zone) & (t.stage == STAGE[int(lvl)]) & (t["var"] == name)]
            adj.append(dict(zone=zone, stage=STAGE[int(lvl)], var=name,
                            n=len(s), b_adj=float(m.params.get("C(origin)[T.pla]", np.nan)),
                            se=float(m.bse.get("C(origin)[T.pla]", np.nan)),
                            lo=float(m.conf_int().loc["C(origin)[T.pla]", 0]),
                            hi=float(m.conf_int().loc["C(origin)[T.pla]", 1]),
                            b_raw=float(raw["diff_median"].iloc[0]) if len(raw) else np.nan))
            print(f"  {zone} {STAGE[int(lvl)]:11s} {name:4s} raw={adj[-1]['b_raw']:+6.2f} "
                  f"adj={adj[-1]['b_adj']:+6.2f} [{adj[-1]['lo']:+.2f},{adj[-1]['hi']:+.2f}]")
    pd.DataFrame(adj).to_csv(os.path.join(OUT, f"B_within_stage_adj_{rule}.csv"), index=False)
    print(f"\nwrote {len(adj)} adjusted rows")


if __name__ == "__main__":
    main()
