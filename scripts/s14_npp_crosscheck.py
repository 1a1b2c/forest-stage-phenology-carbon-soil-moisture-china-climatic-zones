# -*- coding: utf-8 -*-
"""S14 — MOD17A3HGF NPP 作为生产力代理（R3-12 / R3-14，方案 G.4 的 W1）。

审稿人（R3-12/R3-14）的核心指控：本文只有碳**储量**，没有碳**通量**，
却讨论了光合优化、呼吸节省等机制。方案给了两条路：
A 是删掉机制推测，B 是补一个 2020 年的生产力代理。本脚本做 B。

**为什么用 NPP 而不是 GPP**
`数据/MOD17A3HGF_061-20241105_085417/` 顶层的 19 个 `.hdf` 是 HDF4，
本机 GDAL 3.8.4 未编入 HDF4 驱动、pyhdf 未安装，**GPP 波段取不出来**。
但同目录 `NPP/` 下已有前人转好的 `NPP.tif`（正弦投影 500 m），
且 `out/prep/*.pkl` 里已经带 `NPP` 列（零 NaN）。NPP 对"碳累积"这个命题
其实比 GPP 更贴切（GPP 减去自养呼吸之后才是净增量）。回复信必须写明
这一条是 **MOD17A3HGF 的 NPP，模型估算，不是通量塔观测**。

单位：MOD17A3HGF 的 NPP 以 10⁻⁴ kgC m⁻² yr⁻¹ 存整数，
即 `gC m⁻² yr⁻¹ = NPP / 10`。本脚本输出一律用 gC m⁻² yr⁻¹。

做什么
------
1. 每 zone × stage 的 NPP 中位数（50 km 块 bootstrap 95 % CI）——
   回答"幼龄高 GSL 是否伴随高生产力"。
2. 在 S12 选中的 stage 上，按 zone × target × 类别比 NPP，
   给出 ΔNPP（high−low）与 CI，并与 S12 的 ΔH(TC) 并排放。
3. 每区 Spearman(NPP, TC)：若两者在像元层面只是弱相关，
   就说明"TC 的类别差异"与"生产力"不是同一个信号。

输出
----
out/npp/npp_by_stage_primary.csv
out/npp/npp_by_category_primary.csv
out/npp/npp_vs_tc_primary.csv   与 S12 并排的方向对比
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index
from s07_fig5_tc_ssm_categories import assign_cat

RULE = os.environ.get("S14_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "npp")
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S14_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CAP = 5000
B = 200
SEED = 20261023
BLOCK = 50000.0
SELECTED_STAGE = 5          # S12 六区全部选中 Overmature


def boot_median(v, blk, rng, b=B):
    ub = np.unique(blk)
    pos = {u: np.where(blk == u)[0] for u in ub}
    out = []
    for _ in range(b):
        pick = rng.choice(ub, len(ub), replace=True)
        ii = np.concatenate([pos[u] for u in pick])
        out.append(np.median(v[ii]))
    return np.percentile(out, [2.5, 97.5])


def main():
    rng = np.random.RandomState(SEED)
    rows, cath, vs = [], [], []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        d = d[d["NPP"].notna() & (d["NPP"] > 0) & (d["TC"] > 0)
              & (d["soil_humid"] > 0)].copy()
        d["npp_g"] = d["NPP"] / 10.0            # → gC m⁻² yr⁻¹
        _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
        d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))
        print(f"\n{code}: n={len(d)}", flush=True)

        # ---- 1. stage ----
        for lv, g in d.groupby("age_level"):
            s = g.sample(min(CAP, len(g)), random_state=SEED) if len(g) > CAP else g
            lo, hi = boot_median(s.npp_g.values, s._blk.values, rng)
            rows.append(dict(zone=code, stage=STAGE[int(lv)], age_level=int(lv),
                             n=len(g), npp_med=float(g.npp_g.median()),
                             npp_lo=lo, npp_hi=hi,
                             tc_med=float(g.TC.median()),
                             grey=len(g) < 100))
            print(f"   {STAGE[int(lv)]:11s} n={len(g):6d} "
                  f"NPP={g.npp_g.median():6.1f} [{lo:.1f},{hi:.1f}]", flush=True)

        # ---- 2. category on the S12-selected stage ----
        g0 = d[d.age_level == SELECTED_STAGE]
        for tgt, tag in TARGETS:
            gg = g0[np.isfinite(g0[tgt])].copy()
            if len(gg) < 200:
                continue
            gg["cat"] = assign_cat(gg[tgt].values, 1.0, "sigma")
            v, c = gg.npp_g.values, gg["cat"].values
            rec = dict(zone=code, target=tgt, tag=tag,
                       stage=STAGE[SELECTED_STAGE])
            for k, name in ((1, "low"), (2, "intermediate"), (3, "high")):
                m = c == k
                rec[f"n_{name}"] = int(m.sum())
                rec[f"npp_{name}"] = float(np.median(v[m])) if m.sum() else np.nan
            # ΔNPP(high-low) 的块 bootstrap
            s = gg.sample(min(CAP, len(gg)), random_state=SEED) if len(gg) > CAP else gg
            sv, sc, sb = s.npp_g.values, s["cat"].values, s._blk.values
            ub = np.unique(sb)
            pos = {u: np.where(sb == u)[0] for u in ub}
            ds = []
            for _ in range(B):
                pick = rng.choice(ub, len(ub), replace=True)
                ii = np.concatenate([pos[u] for u in pick])
                a = sv[ii][sc[ii] == 3]
                b = sv[ii][sc[ii] == 1]
                if len(a) > 20 and len(b) > 20:
                    ds.append(np.median(a) - np.median(b))
            rec["dNPP"] = rec["npp_high"] - rec["npp_low"]
            rec["dNPP_lo"], rec["dNPP_hi"] = (np.percentile(ds, [2.5, 97.5])
                                              if ds else (np.nan, np.nan))
            cath.append(rec)

        # ---- 3. NPP vs TC ----
        from scipy.stats import spearmanr
        sub = d.sample(min(20000, len(d)), random_state=SEED)
        r = spearmanr(sub.npp_g, sub.TC).correlation
        vs.append(dict(zone=code, n=len(d), rho_NPP_TC=r,
                       npp_med=float(d.npp_g.median()),
                       tc_med=float(d.TC.median())))
        print(f"   Spearman(NPP, TC) = {r:+.2f}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"npp_by_stage_{RULE}.csv"), index=False)
    pd.DataFrame(cath).to_csv(os.path.join(OUT, f"npp_by_category_{RULE}.csv"), index=False)
    pd.DataFrame(vs).to_csv(os.path.join(OUT, f"npp_vs_tc_{RULE}.csv"), index=False)

    # ---- 4. 与 S12 的 TC 方向并排 ----
    c12 = pd.read_csv(os.path.join(REV_ROOT, "out", "fig5",
                                   f"r2_7_crossing_{RULE}.csv"))
    c12 = c12[(c12.component == "TC") & (c12.cat_a == "high") & (c12.cat_b == "low")]
    j = pd.DataFrame(cath).merge(c12[["zone", "tag", "dH", "dH_lo", "dH_hi"]],
                                 on=["zone", "tag"], how="left")
    j["TC_sig"] = ~((j.dH_lo <= 0) & (j.dH_hi >= 0))
    j["NPP_sig"] = ~((j.dNPP_lo <= 0) & (j.dNPP_hi >= 0))
    j["same_dir"] = np.sign(j.dH) == np.sign(j.dNPP)
    j.to_csv(os.path.join(OUT, f"npp_vs_tc_category_{RULE}.csv"), index=False)
    print("\n== TC(ΔH) 与 NPP(ΔNPP) 方向对比 ==")
    print(j[["zone", "tag", "dH", "TC_sig", "dNPP", "NPP_sig", "same_dir"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.1f}"))
    print(f"\n同向 {int(j.same_dir.sum())}/{len(j)}")


if __name__ == "__main__":
    main()
