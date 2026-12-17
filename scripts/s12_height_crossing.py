# -*- coding: utf-8 -*-
"""S12 — R2-7 §4：18 组类别曲线的 ΔH / 交叉点 / winner 重算表。

为什么单独一个脚本
------------------
R2-7 的方案要求（§3–§4）与 R2-8 的 S07 有三点不同：

1. **只在"该区拟合 TC 最高的那个 stage"上比**（旧 Fig. 5 panel 3–5 的定义），
   不是 S07 的全 stage 扫描；
2. 要 **交叉点 + CI**——正文原句（CTZ/PZ/TZ 三处写反）都是"某条线更高"，
   而曲线会交叉，必须给出交叉 SSM 才能改成分区间表述；
3. 要 **winner**：H 最高且 CI 不重叠才算"更高"，否则写 "indistinguishable"；
4. 要 **TC 与 BIO（AGBC+BGBC）各跑一遍**——R2-7 已证明 TC 的 85–98 % 是 SOC，
   若类别差异只出现在 TC 而不出现在 BIO，正文必须写明是 SOC 主导。

stage 的选法：用 S06 的 `fig5_hsp_primary.csv` 里**共同范围上的 H**最大者
（不是原始 TC 均值），并排除 grey 行。CTZ 会选到 HalfMature（n=125），
这一点在输出里用 `n_stage` 与 `warn_small_stage` 标出，正文引用时须注明。

口径与 S07 完全一致（LOWESS frac=0.6、50 km 块 bootstrap B=200、共同范围取
三类别 SSM 的 [p2,p98] 交集、每格拟合上限 5000 点），但 rng 独立播种，
所以 H 与 S07 不必逐位相同；输出里附 `H_vs_S07` 作一致性核对。

用法
----
    python s12_height_crossing.py            # 两个组分都跑
    S12_COMPONENTS=TC python s12_height_crossing.py

输出
----
out/fig5/r2_7_crossing_<comp>.csv    18 组 × 3 对的对比表
out/fig5/r2_7_crossing_summary.csv   18 组的 winner 汇总（供正文改句）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index
from s07_fig5_tc_ssm_categories import (assign_cat, cap_sample, common_range,
                                 fit_curve, metrics)

RULE = os.environ.get("S12_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "fig5")
CODES = os.environ.get("S12_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
COMPS = os.environ.get("S12_COMPONENTS", "TC,BIO").split(",")

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CAT = {1: "low", 2: "intermediate", 3: "high"}
PAIRS = [(3, 1), (3, 2), (2, 1)]          # high-low, high-int, int-low
FRAC = 0.6
CAP = 5000
B = int(os.environ.get("S12_B", "200"))
SEED = 20261021
BLOCK = 50000.0
MIN_N = 100
GRID = 200
CROSS_TOL = 1e-9


def load(code):
    d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
    d = d[d[KEEP]].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d["BIO"] = d["AGBC"] + d["BGBC"]
    d = d[d["soil_humid"] > 0]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                 + np.floor(y / BLOCK).astype(np.int64))
    return d


MIN_STAGE_N = 500


def pick_stage(code):
    """选"该区拟合 TC 最高的 stage"，但要求 stage 本身有足够样本。

    旧 Fig. 5 的选法不可考；直接取 S06 的 H 最大者会在 CTZ 选到
    HalfMature（n=125），其三个类别只有 17/89/19 像元，根本无法比较。
    因此规则明确为：**n ≥ MIN_STAGE_N 的非灰 stage 中 H 最大者**。
    """
    h = pd.read_csv(os.path.join(OUT, f"fig5_hsp_{RULE}.csv"))
    h = h[(h.zone == code) & (~h.grey) & (h.n >= MIN_STAGE_N)]
    if h.empty:
        return None, np.nan
    r = h.loc[h.H.idxmax()]
    return int(r.age_level), int(r.n)


def boot_curves(g, ycol, grid, rng):
    """返回 (点估计曲线, bootstrap 曲线数组, 有效 bootstrap 数)。"""
    s = cap_sample(g, rng)
    xv, yv = s.soil_humid.values, s[ycol].values
    yc = fit_curve(xv, yv, grid)
    blk = s._blk.values
    ub = np.unique(blk)
    pos = {b: np.where(blk == b)[0] for b in ub}
    bc = []
    for _ in range(B):
        pick = rng.choice(ub, len(ub), replace=True)
        ii = np.concatenate([pos[b] for b in pick])
        if len(ii) < 20:
            continue
        bc.append(fit_curve(xv[ii], yv[ii], grid))
    return yc, (np.array(bc) if bc else np.zeros((0, len(grid)))), len(bc)


def crossing(grid, ya, yb):
    """两条曲线的交叉点（符号翻转处线性插值）。返回全部交叉点。"""
    d = ya - yb
    d[np.abs(d) < CROSS_TOL] = CROSS_TOL
    sg = np.sign(d)
    fl = np.where(sg[:-1] * sg[1:] < 0)[0]
    xs = []
    for i in fl:
        x0, x1, d0, d1 = grid[i], grid[i + 1], d[i], d[i + 1]
        xs.append(x0 - d0 * (x1 - x0) / (d1 - d0))
    return xs


def main():
    rng = np.random.RandomState(SEED)
    rows, summ = [], []
    t_all = time.time()
    p7 = os.path.join(OUT, f"cat_hsp_{RULE}.csv")
    s07 = pd.read_csv(p7) if os.path.exists(p7) else None
    for code in CODES:
        d = load(code)
        lvl, n_stage = pick_stage(code)
        if lvl is None:
            print(f"{code}: S06 无非灰 stage，跳过")
            continue
        print(f"\n{code}: 选中 stage={STAGE[lvl]} (n={n_stage})", flush=True)
        for comp in COMPS:
            ycol = comp
            dd = d[d[comp].notna() & (d[comp] > 0)].copy()
            g = dd[dd.age_level == lvl].copy()
            if len(g) < MIN_N:
                print(f"   {comp}: stage n={len(g)} < {MIN_N}，跳过")
                continue
            for tgt, tag in TARGETS:
                gg = g[np.isfinite(g[tgt])].copy()
                if len(gg) < 20:
                    continue
                gg["cat"] = assign_cat(gg[tgt].values, 1.0, "sigma")
                groups = {c: gg[gg.cat == c] for c in (1, 2, 3)}
                if any(len(groups[c]) < 30 for c in (1, 2, 3)):
                    print(f"   {comp} {tag}: 类别 n={[len(groups[c]) for c in (1,2,3)]} 过小，跳过")
                    continue
                lo, hi = common_range([groups[c] for c in (1, 2, 3)])
                if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    continue
                grid = np.linspace(lo, hi, GRID)

                cur, H, S, P, N = {}, {}, {}, {}, {}
                for c in (1, 2, 3):
                    gc = groups[c].copy()
                    yc, bc, nb = boot_curves(gc, ycol, grid, rng)
                    cur[c] = yc
                    H[c] = float(np.trapz(yc, grid) / (hi - lo))
                    S[c] = metrics(grid, yc)[1]
                    P[c] = metrics(grid, yc)[2]
                    N[c] = len(gc)
                    if nb:
                        hs = np.array([np.trapz(b, grid) / (hi - lo) for b in bc])
                        cur[("h", c)] = hs
                        cur[("bc", c)] = bc
                    # 供核对
                for a, b in PAIRS:
                    ha = cur.get(("h", a), np.array([]))
                    hb = cur.get(("h", b), np.array([]))
                    if len(ha) and len(hb):
                        m = min(len(ha), len(hb))
                        dh = ha[:m] - hb[:m]
                        dH = H[a] - H[b]
                        dlo, dhi = np.percentile(dH + (dh - dh.mean()), [2.5, 97.5])
                    else:
                        dH = H[a] - H[b]; dlo = dhi = np.nan
                    # 交叉
                    cr = crossing(grid, cur[a], cur[b])
                    frac = np.nan; clo = chi = np.nan
                    if len(cur.get(("bc", a), [])) and len(cur.get(("bc", b), [])):
                        m = min(len(cur[("bc", a)]), len(cur[("bc", b)]))
                        css = []
                        for i in range(m):
                            xs = crossing(grid, cur[("bc", a)][i], cur[("bc", b)][i])
                            if xs:
                                css.append(min(xs, key=lambda v: abs(v - 0.5 * (lo + hi))))
                        frac = len(css) / m
                        if css:
                            clo, chi = np.percentile(css, [2.5, 97.5])
                    rows.append(dict(zone=code, stage=STAGE[lvl], age_level=lvl,
                                     n_stage=n_stage, component=comp, target=tgt,
                                     tag=tag, cat_a=CAT[a], cat_b=CAT[b],
                                     n_a=N[a], n_b=N[b],
                                     common_lo=lo, common_hi=hi,
                                     H_a=H[a], H_b=H[b], dH=dH,
                                     dH_lo=dlo, dH_hi=dhi,
                                     S_a=S[a], S_b=S[b], P_a=P[a], P_b=P[b],
                                     cross_ssm=(cr[0] if cr else np.nan),
                                     n_cross=len(cr),
                                     frac_boot_cross=frac,
                                     cross_lo=clo, cross_hi=chi,
                                     a_lo=np.percentile(cur[("h", a)], 2.5) if len(ha) else np.nan,
                                     a_hi=np.percentile(cur[("h", a)], 97.5) if len(ha) else np.nan,
                                     b_lo=np.percentile(cur[("h", b)], 2.5) if len(hb) else np.nan,
                                     b_hi=np.percentile(cur[("h", b)], 97.5) if len(hb) else np.nan,
                                     H_vs_S07=np.nan))
                # winner：H 最高且 CI 与其他两类都不重叠
                hi_cat = max(H, key=H.get)
                others = [c for c in (1, 2, 3) if c != hi_cat]
                win = "indistinguishable"
                if len(cur.get(("h", hi_cat), [])):
                    lo_hi = np.percentile(cur[("h", hi_cat)], 2.5)
                    ok = True
                    for o in others:
                        if not len(cur.get(("h", o), [])):
                            ok = False; break
                        if lo_hi <= np.percentile(cur[("h", o)], 97.5):
                            ok = False; break
                    if ok:
                        win = CAT[hi_cat] + "_higher"
                summ.append(dict(zone=code, component=comp, target=tgt, tag=tag,
                                 stage=STAGE[lvl], age_level=lvl,
                                 common_lo=lo, common_hi=hi,
                                 H_low=H[1], H_int=H[2], H_high=H[3],
                                 winner=win, n_high=N[3], n_int=N[2], n_low=N[1]))
                print(f"   {comp} {tag}: " +
                      " ".join(f"{CAT[c]}={H[c]:.0f}" for c in (1, 2, 3)) +
                      f"  winner={win}", flush=True)

    out = pd.DataFrame(rows)
    if len(out) and s07 is not None:
        # 与 S07 的 H 做一致性核对（只有 TC 能与 S07 比；BIO 不参与）
        key = ["zone", "target", "stage"]
        sub = out[out.component == "TC"].copy()
        m = sub.merge(s07[["zone", "target", "stage", "category", "H"]],
                      left_on=key + ["cat_a"], right_on=key + ["category"], how="left")
        out["H_vs_S07"] = np.nan
        out.loc[out.component == "TC", "H_vs_S07"] = (
            m["H"].values - sub["H_a"].values)
        chk = out.loc[out.component == "TC", "H_vs_S07"]
        print(f"\nH 与 S07 的最大绝对差 = {chk.abs().max():.2f} "
              f"（中位 {chk.abs().median():.2f}）")
    out.to_csv(os.path.join(OUT, f"r2_7_crossing_{RULE}.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, f"r2_7_summary_{RULE}.csv"), index=False)
    print(f"done in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main()
