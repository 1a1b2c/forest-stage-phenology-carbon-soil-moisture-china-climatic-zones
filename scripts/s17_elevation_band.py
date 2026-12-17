# -*- coding: utf-8 -*-
"""S17 — R3-15 §3D：海拔带内分层比较（在带内检验 stage 效应是否仍成立）。

为什么这一步是 R3-15 的核心证据
-------------------------------
S15 查明：PZ 老龄林占据的地形**方差更小**，所以"方差膨胀"解释不成立；
但分布位置不同（老龄在更高海拔）仍可能让 stage 效应混入海拔效应。
S16 查明：PZ 的 origin 在幼龄端缺失近八成，natural-only 无法执行。
**因此海拔分带是唯一同时可行、又不依赖 origin 的检验。**

设计（方案 §3D）
---------------
- 带：elevation 按 500 m 分组（<3000, 3000–3500, …, >4500；各区按分位数另给一版）。
- 带内：对 GSL / SOS / EOS 做 Kruskal–Wallis（stage 为因子），
  报告 H 统计量、p、**ε² = (H − k + 1)/(n − k)** 作为效应量。
- 判据：若 stage 效应在**每个带内**都显著且同向 → 不是分布差异；
  若只在部分带出现 → 是分布 × 地形的交互，必须改写。
- 另给每个带的 stage 中位数，方便正文直接引数。

注意事项
--------
- 带内样本 < 200 的格标 `small`，不参与"是否成立"的判断。
- 某个 stage 在某带完全缺席时不报该带的 KW（n_groups < 2）。
- 这是**观察性分层**，不是因果识别；正文措辞不能用 "controlling for"。

输出
----
out/terrain/elevband_stage_{zone}_{RULE}.csv
out/terrain/elevband_summary_{RULE}.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S17_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "terrain")
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S17_ZONES", "PZ,STZ,MTZ").split(",")
TARGETS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
BAND = float(os.environ.get("S17_BAND", "500"))
MIN_BAND_N = 200
MIN_STAGE_N = 100


def band_label(lo, hi):
    a = int(lo)
    b = "∞" if not np.isfinite(hi) else f"{int(hi)}"
    return f"{a}–{b} m"


def main():
    summary = []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d = d[np.isfinite(d["dem"])].copy()
        edges = np.arange(0, np.ceil(d.dem.max() / BAND) * BAND + BAND, BAND)
        d["band"] = pd.cut(d["dem"], edges, right=False,
                           labels=[band_label(e, edges[i + 1])
                                   for i, e in enumerate(edges[:-1])])
        d = d[d["band"].notna()]
        rows = []
        print(f"\n{code}: n={len(d)}  带数={d.band.nunique()}", flush=True)
        for band, gb in d.groupby("band", observed=True):
            if len(gb) < MIN_BAND_N:
                continue
            for tgt, tag in TARGETS:
                gg = gb[np.isfinite(gb[tgt])]
                groups = [gg[gg.age_level == lv][tgt].values for lv in sorted(STAGE)]
                groups = [x for x in groups if len(x) >= MIN_STAGE_N]
                k = len(groups)
                rec = dict(zone=code, band=str(band), band_lo=edge_lo(band),
                           band_hi=edge_hi(band), target=tgt, tag=tag,
                           n=len(gg), k_groups=k,
                           small=len(gg) < MIN_BAND_N)
                if k >= 2:
                    H, p = kruskal(*groups)
                    nn = sum(len(x) for x in groups)
                    rec.update(kw_H=float(H), kw_p=float(p),
                               eps2=float((H - k + 1) / (nn - k)))
                else:
                    rec.update(kw_H=np.nan, kw_p=np.nan, eps2=np.nan)
                for lv, name in STAGE.items():
                    v = gg[gg.age_level == lv][tgt]
                    rec[f"med_{name}"] = float(v.median()) if len(v) else np.nan
                    rec[f"n_{name}"] = int(len(v))
                rows.append(rec)
                if not np.isnan(rec["kw_p"]):
                    print(f"   {str(band):14s} {tag}: n={len(gg):6d} k={k} "
                          f"H={rec['kw_H']:8.1f} p={rec['kw_p']:.1e} "
                          f"eps2={rec['eps2']:.3f}  "
                          f"med 1→5: {rec['med_Young']:.0f}→{rec['med_Overmature']:.0f}",
                          flush=True)
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(OUT, f"elevband_stage_{code}_{RULE}.csv"), index=False)
        summary.append(out)

    s = pd.concat(summary, ignore_index=True)
    s.to_csv(os.path.join(OUT, f"elevband_summary_{RULE}.csv"), index=False)
    print("\n== 带内 stage 效应汇总（p<0.05 的带 / 可比带）==")
    for (z, tag), g in s.groupby(["zone", "tag"]):
        g = g[g.kw_p.notna()]
        if not len(g):
            continue
        sig = (g.kw_p < 0.05).sum()
        print(f"  {z} {tag}: {sig}/{len(g)} 带显著；"
              f"p 范围 {g.kw_p.min():.1e}–{g.kw_p.max():.1e}；"
              f"ε² 中位 {g.eps2.median():.3f}")


def edge_lo(b):
    return float(str(b).split("–")[0])


def edge_hi(b):
    v = str(b).split("–")[1].replace(" m", "")
    return np.inf if v == "∞" else float(v)


if __name__ == "__main__":
    main()
