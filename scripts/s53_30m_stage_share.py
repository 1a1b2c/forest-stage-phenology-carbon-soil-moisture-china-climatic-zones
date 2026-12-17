# -*- coding: utf-8 -*-
"""S53 — 用 30 m 林龄图（zone ∩ forest 的交集栅格）直接统计各 stage 的面积占比，
用来判定 Table S1 的占比到底是"30 m 图面积占比"还是"3 km 分析像元计数"。

背景（LOG S59 §5b）：Table S1 的 STZ 行（1.195/20.441/44.395/25.396/8.573）与现行
3 km STZ 像元计数（1.30/22.49/48.98/21.64/5.59）差最多 4.6 pp，其余五区却吻合到
0.01 pp。两种可能：(i) S1 是 30 m 面积占比，STZ 的差别是支撑差异；(ii) S1 的 STZ 行
过期。本脚本用 30 m 交集栅格逐像元统计，直接判定。

口径：
  * 输入 `数据/裁剪/<区>/China_Forest_Age_<suf>_intersection.tif`（uint16，nodata 65535）
  * 有效像元 = age ≥ 1 且 ≠ nodata；分箱阈值取 s47 / Table S1 的同一套
  * 输出各 stage 像元占比（面积占比；30 m 栅格像元大小在经纬度下随纬度变化，
    EPSG:4326 不是等积投影，故本脚本同时输出"像元数占比"和"按 cos(lat) 加权占比"）

输出：out/tables/TableS1_30m_stage_share.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, CLIP_DIR

CLIP = CLIP_DIR
OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

ZONES = [
    ("CTZ", "寒温带", "hwd", [26, 51, 81, 121]),
    ("MTZ", "中温带", "zwd", [21, 46, 71, 101]),
    ("WTZ", "暖温带", "nwd", [16, 36, 56, 86]),
    ("STZ", "中亚热带", "zyrd", [11, 26, 46, 71]),
    ("TZ", "热带", "rd", [6, 16, 31, 51]),
    ("PZ", "青藏高原区", "qzgy", [21, 41, 71, 101]),
]
STAGES = ["Young", "HalfMature", "NearMature", "Mature", "Overmature"]
NODATA = 65535


def one_zone(code, folder, suf, thr):
    p = os.path.join(CLIP, folder, f"China_Forest_Age_{suf}_intersection.tif")
    with rasterio.open(p) as s:
        H, W = s.height, s.width
        tr = s.transform
        # 每行的中心纬度（用于 cos(lat) 面积权重）
        lat = tr.f + (np.arange(H) + 0.5) * tr.e
        w_row = np.cos(np.deg2rad(lat))

        cnt = np.zeros(5, np.int64)
        wsum = np.zeros(5, np.float64)
        step = 512
        for r0 in range(0, H, step):
            r1 = min(r0 + step, H)
            a = s.read(1, window=((r0, r1), (0, W)))
            ok = (a != NODATA) & (a >= 1)
            if not ok.any():
                continue
            b = np.digitize(a, thr)  # 0..4，无效值落在 0 但已被 ok 掩掉
            rowcnt = np.stack([(ok & (b == k)).sum(axis=1) for k in range(5)],
                              axis=1).astype(np.float64)
            cnt += rowcnt.sum(axis=0).astype(np.int64)
            wsum += (rowcnt * w_row[r0:r1, None]).sum(axis=0)
            print(f"  {code} rows {r0}-{r1}/{H}", flush=True)

    n = cnt.sum()
    pc = 100.0 * cnt / n
    pa = 100.0 * wsum / wsum.sum()
    return dict(zone=code, n_pixels=int(n),
                **{f"pct_pixel_{s}": round(pc[i], 3) for i, s in enumerate(STAGES)},
                **{f"pct_area_{s}": round(pa[i], 3) for i, s in enumerate(STAGES)})


def main():
    rows = []
    for code, folder, suf, thr in ZONES:
        print(f"[{code}] {folder}", flush=True)
        rows.append(one_zone(code, folder, suf, thr))
    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "TableS1_30m_stage_share.csv")
    df.to_csv(p, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print("wrote", p)


if __name__ == "__main__":
    main()
