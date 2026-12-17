# -*- coding: utf-8 -*-
"""S07 — Fig. 5 面板 3–5 的三类别 TC–SSM 曲线（R2-8 A/B/C/F）。

与 S06 的分工
-------------
S06 处理**面板 2**：每区五条 stage 曲线。
S07 处理**面板 3–5**：区 × stage × 类别（GSL / SOS / EOS 各 3 类）共 90 条曲线，
以及 μ±σ 的阈值敏感性（方案 §F）。

类别定义（方案已核：均值 ± 1 SD）
---------------------------------
按 zone × stage 内的 `growing` / `greenup` / `dormancy` 算均值 ± k·σ，
`< μ−kσ` → 1，`> μ+kσ` → 3，其余 → 2。

**这里一律重算，不用 CSV 里存的 `GSL_level/SOS_level/EOS_level`**，原因有二：
  * STZ 用的 `亚热带1.csv` 根本没有这三列；
  * 存的标签是在 QA 过滤**之前**的样本上算的，与本脚本的 QA 样本不自洽
    （复现率：CTZ 99.6 %、WTZ 99.3–99.6 %、MTZ 96.5–96.7 %）。
重算后 k 可以连续改，§F 的 k=0.5…1.5σ 敏感性因此只是同一个函数换个 k。

口径
----
* TC = `SOC_tC/ha + AGBC + BGBC`（CSV 的 `SOC` 列在生物量缺测处是伪值）。
* QA 主口径 `keep_frac`。
* 共同水分范围 = 该 stage 三个类别各自 SSM 的 [p2, p98] **交集**。
* LOWESS `frac=0.6`；块 bootstrap（50 km）B=200；每组拟合上限 5000 点。
* n < 100 → `grey=True`：灰显、不解释、不进排序（与 R2-13 统一）。

输出
----
out/fig5/cat_support_<rule>.csv   Table S7：n、SSM 分位、共同范围、20 bins 支撑
out/fig5/cat_hsp_<rule>.csv       Table S8：H/S/P + bootstrap CI + edge_frac
out/fig5/cat_k_sensitivity.csv    Table S9：k=0.5…1.5σ + 三分位的类别排序稳定性
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = os.environ.get("S07_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "fig5")
os.makedirs(OUT, exist_ok=True)

CODES = os.environ.get("S07_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
DO_K = os.environ.get("S07_K_SENS", "1") == "1"
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
CAT = {1: "low", 2: "intermediate", 3: "high"}
FRAC = 0.6
CAP = 5000
B = 200
SEED = 20261020
BLOCK = 50000.0
MIN_N = 100
GRID = 200
NBIN = 20


def assign_cat(v, k=1.0, mode="sigma"):
    """按 μ±kσ（或三分位）划 1/2/3；返回 int 数组。"""
    if mode == "tertile":
        q1, q2 = np.percentile(v, [33.333, 66.667])
        return np.where(v < q1, 1, np.where(v > q2, 3, 2))
    m, s = v.mean(), v.std(ddof=1)
    return np.where(v < m - k * s, 1, np.where(v > m + k * s, 3, 2))


def fit_curve(x, y, grid):
    s = lowess(y, x, frac=FRAC, return_sorted=True)
    return np.interp(grid, s[:, 0], s[:, 1])


def metrics(grid, yc):
    H = float(np.trapz(yc, grid) / (grid[-1] - grid[0]))
    S = float(np.mean(np.gradient(yc, grid)))
    P = float(grid[int(np.argmax(yc))])
    return H, S, P


def common_range(groups):
    lo, hi = -np.inf, np.inf
    for g in groups:
        if len(g) < 3:
            continue
        q = g["soil_humid"].quantile([0.02, 0.98]).values
        lo, hi = max(lo, q[0]), min(hi, q[1])
    return lo, hi


def bin_support(g, lo, hi):
    """共同范围内 20 个等宽 bin 的计数（支撑表用）。"""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.nan, np.nan
    c, _ = np.histogram(g["soil_humid"].clip(lo, hi), bins=NBIN, range=(lo, hi))
    return int(c.min()), float(np.median(c))


def cap_sample(g, rng):
    """按 50 km 块分层抽到 CAP 的上限（LOWESS 是 O(n²)）。"""
    if len(g) <= CAP:
        return g
    frac = CAP / len(g)
    idx = []
    for b, gg in g.groupby("_blk"):
        m = max(1, int(round(len(gg) * frac)))
        idx.append(rng.choice(gg.index.values, min(m, len(gg)), replace=False))
    idx = np.concatenate(idx)
    if len(idx) > CAP:
        idx = rng.choice(idx, CAP, replace=False)
    return g.loc[idx]


def analyse(g, grid, lo, hi, rng, want_boot=True):
    """在 grid 上拟合，返回 H/S/P 与 bootstrap 量。"""
    s = cap_sample(g, rng)
    xv, yv = s["soil_humid"].values, s["TC"].values
    yc = fit_curve(xv, yv, grid)
    H, S, P = metrics(grid, yc)
    out = dict(n_fit=len(s), H=H, S=S, P=P,
               H_lo=np.nan, H_hi=np.nan, S_lo=np.nan, S_hi=np.nan,
               P_lo=np.nan, P_hi=np.nan, edge_frac=np.nan)
    if not want_boot:
        return out, yc, None

    blk = s["_blk"].values
    ub = np.unique(blk)
    pos = {b: np.where(blk == b)[0] for b in ub}
    Hs, Ss, Ps, bc = [], [], [], []
    for _ in range(B):
        pick = rng.choice(ub, len(ub), replace=True)
        ii = np.concatenate([pos[b] for b in pick])
        if len(ii) < 20:
            continue
        c = fit_curve(xv[ii], yv[ii], grid)
        h, sl, p = metrics(grid, c)
        Hs.append(h); Ss.append(sl); Ps.append(p); bc.append(c)
    if Ps:
        edge = float(np.mean((np.array(Ps) <= lo + 0.05 * (hi - lo)) |
                             (np.array(Ps) >= hi - 0.05 * (hi - lo))))
        out.update(H_lo=np.percentile(Hs, 2.5), H_hi=np.percentile(Hs, 97.5),
                   S_lo=np.percentile(Ss, 2.5), S_hi=np.percentile(Ss, 97.5),
                   P_lo=np.percentile(Ps, 2.5), P_hi=np.percentile(Ps, 97.5),
                   edge_frac=edge, n_boot=len(Ps))
    return out, yc, (np.array(bc) if bc else None)


def stage_frames(d, tgt):
    """把一区一个 target 的五 stage 五类别摊平，供多次调用复用。"""
    out = {}
    for lvl, g in d.groupby("age_level"):
        out[int(lvl)] = g
    return out


def main():
    rng = np.random.RandomState(SEED)
    sup, hsp, ksens = [], [], []
    t_all = time.time()
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        d = d[d["TC"].notna() & (d["soil_humid"] > 0) & (d["TC"] > 0)]
        _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
        d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))
        print(f"\n{code}: n={len(d)}", flush=True)

        for tgt, tag in TARGETS:
            for lvl, g in d.groupby("age_level"):
                g = g[np.isfinite(g[tgt])].copy()
                if len(g) < 20:
                    continue
                g["cat"] = assign_cat(g[tgt].values, 1.0, "sigma")
                groups = [g[g.cat == c] for c in (1, 2, 3)]
                lo, hi = common_range(groups)
                if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    continue
                grid = np.linspace(lo, hi, GRID)
                for c, gc in zip((1, 2, 3), groups):
                    if len(gc) == 0:
                        continue
                    bmin, bmed = bin_support(gc, lo, hi)
                    sup.append(dict(zone=code, target=tgt, tag=tag,
                                    stage=STAGE[int(lvl)], age_level=int(lvl),
                                    category=CAT[c], n=len(gc),
                                    ssm_p2=float(gc.soil_humid.quantile(0.02)),
                                    ssm_p98=float(gc.soil_humid.quantile(0.98)),
                                    common_lo=lo, common_hi=hi,
                                    bin_min=bmin, bin_median=bmed,
                                    grey=len(gc) < MIN_N))
                    # LOWESS 在 x 取值几乎全重复时会在内部权重归一化处除零
                    # （HalfMature 的 n=17 类别实测触发）。唯一值太少时不出曲线。
                    if len(gc) < 10 or gc["soil_humid"].nunique() < 10:
                        continue
                    t0 = time.time()
                    r, yc, bc = analyse(gc, grid, lo, hi, rng)
                    hsp.append(dict(zone=code, target=tgt, tag=tag,
                                    stage=STAGE[int(lvl)], age_level=int(lvl),
                                    category=CAT[c], n=len(gc), n_blocks=gc._blk.nunique(),
                                    common_lo=lo, common_hi=hi,
                                    grey=len(gc) < MIN_N, **r))
                    print(f"   {STAGE[int(lvl)]:11s} {tag} {CAT[c]:12s} "
                          f"n={len(gc):6d} H={r['H']:7.1f} S={r['S']:+8.1f} "
                          f"P={r['P']:.3f} edge={r.get('edge_frac', np.nan):.2f} "
                          f"({time.time()-t0:.0f}s)", flush=True)

        # ---- F: μ±σ 阈值敏感性（只比 H 的排序，不做 bootstrap）----
        if DO_K:
            for k in (0.5, 0.75, 1.0, 1.25, 1.5):
                for mode in ("sigma",):
                    _ksens_pass(d, code, k, mode, ksens, rng)
            _ksens_pass(d, code, np.nan, "tertile", ksens, rng)

    pd.DataFrame(sup).to_csv(os.path.join(OUT, f"cat_support_{RULE}.csv"), index=False)
    pd.DataFrame(hsp).to_csv(os.path.join(OUT, f"cat_hsp_{RULE}.csv"), index=False)
    if ksens:
        # 与 s06 同一类问题：primary 与 strict 写同名会互相覆盖，口径写进文件名
        pd.DataFrame(ksens).to_csv(
            os.path.join(OUT, f"cat_k_sensitivity_{RULE}.csv"), index=False)
    print(f"\ndone in {(time.time()-t_all)/60:.1f} min")


def _ksens_pass(d, code, k, mode, ksens, rng):
    """一个区在给定阈值规则下，各 stage 三类别 H 的排序。"""
    label = mode if mode == "tertile" else f"k={k}"
    for tgt, tag in TARGETS:
        for lvl, g in d.groupby("age_level"):
            g = g[np.isfinite(g[tgt])].copy()
            if len(g) < 20:
                continue
            g["cat"] = assign_cat(g[tgt].values, k, mode)
            groups = {c: g[g.cat == c] for c in (1, 2, 3)}
            if any(len(groups[c]) < MIN_N for c in (1, 2, 3)):
                continue          # 有类别不足 100，与主分析一样不参与排序
            lo, hi = common_range([groups[c] for c in (1, 2, 3)])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            grid = np.linspace(lo, hi, GRID)
            Hs = {}
            for c in (1, 2, 3):
                sc = cap_sample(groups[c], rng)
                yc = fit_curve(sc.soil_humid.values, sc.TC.values, grid)
                Hs[c] = metrics(grid, yc)[0]
            order = sorted(Hs, key=lambda c: -Hs[c])
            ksens.append(dict(zone=code, target=tgt, tag=tag,
                              stage=STAGE[int(lvl)], age_level=int(lvl),
                              rule=label,
                              n_low=len(groups[1]), n_int=len(groups[2]),
                              n_high=len(groups[3]),
                              H_low=Hs[1], H_int=Hs[2], H_high=Hs[3],
                              top_category=CAT[order[0]],
                              rank_order=">".join(CAT[c] for c in order)))


if __name__ == "__main__":
    main()
