# -*- coding: utf-8 -*-
"""S06 — Fig. 5 的 TC–SSM 曲线重算（R2-8 A/B/C、R2-5、R3-15、R3-13）。

口径
----
* **TC 显式重建**：`TC = SOC_tC/ha + AGBC + BGBC`，不用 CSV 的 `SOC` 列
  （该列在生物量缺测处是 `SOC_tC/ha − 19998` 的伪值，见 LOG）。
  因此样本 = 生物量有效的像元；每格的 n 必须报出。
* QA 主口径 `keep_frac`。
* **共同水分范围**：区内五个 stage 各自 SSM 的 2–98 分位的交集。
* LOWESS `frac = 0.6`（与原文一致），statsmodels 默认 `it = 3`。
* **重采样单元 = 50 km 块**（不是像元）：block bootstrap B = 200，
  每次重抽等量块、把抽到的块内像元全部带入，重拟合后在同一 SSM 网格上取值。
* LOWESS 是 O(n²)：5,000 点一次 ≈ 1.2 s，所以每格把样本按块分层上限到
  5,000 点（原稿 STZ 也只用了 30 % 子样本）。上限值写进 meta。

三性质（方案 §R2-8 C）
--------------------
H = 共同范围内拟合 TC 的等距积分均值
S = 共同范围内拟合曲线一阶导数的均值
P = 共同范围内 argmax 的 SSM；`edge_frac` = bootstrap 中峰落在共同范围
    边界（10 % 窗口内）的比例，> 0.20 视为"无内部峰"

输出
----
out/fig5/fig5_support.csv       Table S7（每格 n、SSM 分位、共同范围）
out/fig5/fig5_hsp.csv           Table S8（H/S/P + bootstrap CI）
out/fig5/fig5_curves_<zone>.npz 拟合曲线与 bootstrap 曲线
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = os.environ.get("S06_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
PREP = os.environ.get("S06_PREP", os.path.join(REV_ROOT, "out", "prep"))
OUT = os.environ.get("S06_OUT", os.path.join(REV_ROOT, "out", "fig5"))
os.makedirs(OUT, exist_ok=True)

CODES = os.environ.get("S06_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
FRAC = 0.6
CAP = 5000
B = int(os.environ.get("S06_B", "200"))   # 0 = point estimates only (impact diff)
SEED = 20261020
BLOCK = 50000.0
MIN_N = 100          # 与 R2-13 的 n<100 灰显规则一致
GRID = 200


def fit_curve(x, y, grid):
    s = lowess(y, x, frac=FRAC, return_sorted=True)
    return np.interp(grid, s[:, 0], s[:, 1])


def metrics(grid, yc):
    """共同范围内的 H（积分均值）、S（平均一阶导）、P（argmax）。"""
    H = float(np.trapz(yc, grid) / (grid[-1] - grid[0]))
    S = float(np.mean(np.gradient(yc, grid)))
    P = float(grid[int(np.argmax(yc))])
    return H, S, P


def main():
    rng = np.random.RandomState(SEED)
    sup, hsps = [], []
    t_all = time.time()
    for code in CODES:
        d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        d = d[d["TC"].notna() & (d["soil_humid"] > 0) & (d["TC"] > 0)]
        _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
        d["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))

        # ---- 共同水分范围：各 stage SSM 的 [p2, p98] 交集 ----
        lo, hi = -np.inf, np.inf
        for lvl, g in d.groupby("age_level"):
            q = g["soil_humid"].quantile([0.02, 0.98]).values
            lo, hi = max(lo, q[0]), min(hi, q[1])
            sup.append(dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                            n=len(g), ssm_p2=q[0], ssm_p98=q[1],
                            ssm_median=float(g["soil_humid"].median())))
        grid = np.linspace(lo, hi, GRID)
        print(f"{code}: common SSM {lo:.3f}–{hi:.3f}  n={len(d)}", flush=True)

        curves = {}
        for lvl, g in d.groupby("age_level"):
            if len(g) < 30:
                continue
            # 按块分层抽样上限 CAP
            if len(g) > CAP:
                frac = CAP / len(g)
                idx = []
                for b, gg in g.groupby("_blk"):
                    m = max(1, int(round(len(gg) * frac)))
                    idx.append(rng.choice(gg.index.values, min(m, len(gg)), replace=False))
                idx = np.concatenate(idx)
                if len(idx) > CAP:
                    idx = rng.choice(idx, CAP, replace=False)
                s = g.loc[idx]
            else:
                s = g
            xv, yv = s["soil_humid"].values, s["TC"].values
            yc = fit_curve(xv, yv, grid)
            H, S, P = metrics(grid, yc)

            # ---- 块 bootstrap ----
            blk = s["_blk"].values
            ub = np.unique(blk)
            pos = {b: np.where(blk == b)[0] for b in ub}
            Hs, Ss, Ps = [], [], []
            boot_curves = []
            t0 = time.time()
            for _ in range(B):
                pick = rng.choice(ub, len(ub), replace=True)
                ii = np.concatenate([pos[b] for b in pick])
                if len(ii) < 30:
                    continue
                bc = fit_curve(xv[ii], yv[ii], grid)
                h, sl, p = metrics(grid, bc)
                Hs.append(h); Ss.append(sl); Ps.append(p); boot_curves.append(bc)
            # 峰值落在共同范围两端 5 % 视为边界（"无内部峰"）
            edge = float(np.mean((np.array(Ps) <= lo + 0.05 * (hi - lo)) |
                                 (np.array(Ps) >= hi - 0.05 * (hi - lo)))) if Ps else np.nan
            if B == 0:   # impact-diff mode: point estimates only, no intervals
                H_lo = H_hi = S_lo = S_hi = P_lo = P_hi = np.nan
            else:
                H_lo, H_hi = np.percentile(Hs, [2.5, 97.5])
                S_lo, S_hi = np.percentile(Ss, [2.5, 97.5])
                P_lo, P_hi = np.percentile(Ps, [2.5, 97.5])
            hsps.append(dict(
                zone=code, stage=STAGE[int(lvl)], age_level=int(lvl),
                n=len(g), n_fit=len(s), n_blocks=len(ub),
                common_lo=lo, common_hi=hi,
                H=H, H_lo=H_lo, H_hi=H_hi,
                S=S, S_lo=S_lo, S_hi=S_hi,
                P=P, P_lo=P_lo, P_hi=P_hi,
                edge_frac=edge, grey=len(g) < MIN_N))
            curves[int(lvl)] = dict(grid=grid, y=yc, boot=np.array(boot_curves))
            print(f"   {STAGE[int(lvl)]:11s} n={len(g):6d} fit={len(s):5d} "
                  f"H={H:7.1f} S={S:+.1f} P={P:.3f} edge={edge:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        blob = {"grid": grid}
        for k, v in curves.items():
            blob[f"y_{k}"] = v["y"]
            blob[f"boot_{k}"] = v["boot"]
        # 口径写进文件名：primary 与 strict 跑同一个 OUT 目录，不加后缀会互相覆盖
        np.savez_compressed(os.path.join(OUT, f"fig5_curves_{code}_{RULE}.npz"), **blob)

    pd.DataFrame(sup).to_csv(os.path.join(OUT, f"fig5_support_{RULE}.csv"), index=False)
    pd.DataFrame(hsps).to_csv(os.path.join(OUT, f"fig5_hsp_{RULE}.csv"), index=False)
    print(f"\ndone in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main()
