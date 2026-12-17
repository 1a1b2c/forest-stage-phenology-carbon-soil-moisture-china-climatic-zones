# -*- coding: utf-8 -*-
"""S17b — 海拔带内的 stage **形状**是否与全区一致（R3-15 §3D 的补充判据）。

S17 只报"带内 KW 是否显著"，但显著不等于方向一致。stage 剖面是非单调的
（PZ 在 Mature 达峰），所以"Over > Near 有几个带"这种端点比较会误导。
本脚本改成**形状一致性**：对每个带，取 5 个 stage 的中位数向量，
与全区的 5 个 stage 中位数向量做 Spearman 相关。
ρ 接近 1 表示"该带内的 stage 排序形状与全区相同"，即海拔不改变 stage 的相对关系。

只在 n ≥ MIN_N 的带、且该带至少 4 个 stage 有 n ≥ MIN_STAGE_N 时计算。

输出
----
out/terrain/band_shape_{RULE}.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S17_RULE", "primary")
OUT = os.path.join(REV_ROOT, "out", "terrain")
STAGES = ["Young", "HalfMature", "NearMature", "Mature", "Overmature"]
MIN_BAND_N = 2000
MIN_STAGE_N = 150


def main():
    s = pd.read_csv(os.path.join(OUT, f"elevband_summary_{RULE}.csv"))
    rows = []
    for (z, tag), g in s.groupby(["zone", "tag"]):
        med = g[[f"med_{x}" for x in STAGES]].values
        nn = g[[f"n_{x}" for x in STAGES]].values
        # 全区向量 = 带内中位数的加权中位（用带 n 加权，近似全区）
        w = g.n.values
        ok = np.isfinite(med)
        global_v = np.array([np.average(med[ok[:, j], j], weights=w[ok[:, j]])
                             if ok[:, j].any() else np.nan for j in range(5)])
        for i, (_, r) in enumerate(g.iterrows()):
            keep = (nn[i] >= MIN_STAGE_N) & np.isfinite(med[i])
            if r.n < MIN_BAND_N or keep.sum() < 4:
                continue
            rho, p = spearmanr(med[i][keep], global_v[keep])
            rows.append(dict(zone=z, tag=tag, band=r.band, n=int(r.n),
                             k_used=int(keep.sum()), rho_shape=rho, p=p,
                             **{f"med_{STAGES[j]}": med[i][j] for j in range(5)}))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"band_shape_{RULE}.csv"), index=False)
    print(out[["zone", "tag", "band", "n", "k_used", "rho_shape", "p"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n== 每区每变量的形状一致性 ==")
    for (z, tag), g in out.groupby(["zone", "tag"]):
        print(f"  {z} {tag}: 带数={len(g)}  ρ 中位={g.rho_shape.median():.2f}  "
              f"ρ≥0.8 的带={int((g.rho_shape >= 0.8).sum())}/{len(g)}  "
              f"ρ<0 的带={int((g.rho_shape < 0).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
