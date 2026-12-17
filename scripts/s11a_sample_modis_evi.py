# -*- coding: utf-8 -*-
"""S11a —— 在分析像元位置采样 MOD13A3 2020 年 12 个月 EVI（W3 / R1-1 第二交叉检验）。

**需要带 rasterio 的 Python 环境**（主分析环境不含 rasterio）。

输入
----
`out/evi/{code}_coords.csv`  由 `s11_evi_crosscheck.py --export` 生成（FID, lon, lat）
`数据/MOD13A3_061/EVI_2020_MM_3000.tif`  12 个月，EPSG:4326，0.03°，float32

为什么用 3 km 版：与本文 3 km 分析网格分辨率一致，避免把重采样放大当成信号。
1 km 版是 int16 定标值，3 km 版是 float32，两套都在同一目录。

处理
----
* nodata（−3.40e38）→ NaN。
* 最近邻采样，**行列从栅格自带的 transform 算，绝不写死 0.03**。
  实测像元为 0.026949°、原点 (69.99673, 56.45912)，与"0.03°"差 11 %，
  到 135°E 处累积成约 245 列（≈6.6°）的错位——2026-10-20 的第一版正是
  写死了 0.03，导致 EVI 与 MCD12Q2 的像元级相关全线 ≈0 的假阴性。
  MOD13A3 网格与正弦网格不重合，最近邻是唯一不引入插值平滑的选择；
  这也意味着**每月值代表约 3 km 像元内的区域条件**，不是该点的观测。
* **不动数值**：EVI 有负值（水/雪/云残留，最小约 −1512），保留原样。
  该 float32 版**仍是 ×10⁴ 定标值**（实测 min −1512、max 7905、7 月中位数
  2078–5483），不是 0–1 的真值。本文件的阈值法（min + 0.15×amp）与振幅比
  都是尺度不变的，所以不影响结论；但**任何要报绝对 EVI 的地方必须除以 10⁴**。

输出
----
`out/evi/{code}_evi.csv`   FID, EVI_01…EVI_12
"""
import os
import sys

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MOD13A3_DIR, REV_ROOT  # noqa: E402

SRC = MOD13A3_DIR
OUT = os.path.join(REV_ROOT, "out", "evi")
CODES = os.environ.get("S11_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")


def main():
    os.makedirs(OUT, exist_ok=True)
    # 12 个月一次读进内存：2487×1557 float32 ≈ 15.5 MB/月，共 ~186 MB
    months = []
    T = None
    for m in range(1, 13):
        p = os.path.join(SRC, f"EVI_2020_{m:02d}_3000.tif")
        with rasterio.open(p) as s:
            a = s.read(1).astype(np.float32)
            nd = s.nodata
            if nd is not None:
                a[a == np.float32(nd)] = np.nan
            if T is None:
                T = s.transform
        months.append(a)
        print(f"  read {os.path.basename(p)} {a.shape}", flush=True)
    H, W = months[0].shape
    print(f"  grid: origin=({T.c:.6f}, {T.f:.6f}) res={T.a:.9f} size={W}x{H}")

    for code in CODES:
        cp = os.path.join(OUT, f"{code}_coords.csv")
        if not os.path.exists(cp):
            print(f"{code}: 缺 {cp}，跳过")
            continue
        d = pd.read_csv(cp)
        # 用栅格自带的 transform，而不是写死的 0.03°
        col = np.floor((d.lon.values - T.c) / T.a).astype(np.int64)
        row = np.floor((d.lat.values - T.f) / T.e).astype(np.int64)
        inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        vals = np.full((len(d), 12), np.nan, dtype=np.float32)
        for i, a in enumerate(months):
            vals[inside, i] = a[row[inside], col[inside]]
        out = pd.DataFrame(vals, columns=[f"EVI_{m:02d}" for m in range(1, 13)])
        out.insert(0, "FID", d.FID.values)
        out.to_csv(os.path.join(OUT, f"{code}_evi.csv"), index=False)
        n_ok = int(np.isfinite(vals).any(axis=1).sum())
        print(f"{code}: n={len(d)} 落界内={int(inside.sum())} 至少一月有效={n_ok} "
              f"中位 EVI(7月)={np.nanmedian(vals[:, 6]):.3f}", flush=True)


if __name__ == "__main__":
    main()
