# -*- coding: utf-8 -*-
"""S15 — R3-15 §3A：zone × stage 的地形/气候范围表（**Table S1f**）。

审稿人 R3-15 的指控是**范围限制**：PZ 的老龄林占高海拔陡坡、幼龄林在低海拔缓坡，
所以"地形贡献随 stage 增大"可能只是地形方差更大，不是生理更敏感。
要做共同支撑域（B）和匹配（C），第一步必须先把每个 zone × stage 的地形与气候
**范围**摊开——本脚本出这张表。

列
--
n、elevation 的 mean/SD/P5/P95（range = P95−P5）、slope 同样、
aspect 的 sin/cos 合向量长度（circular concentration，1 = 完全集中，0 = 均匀）、
LST 与降水的 mean/SD、TC 均值。

为什么 aspect 不能报均值：359° 与 1° 的算术平均是 180°，正相反。
用合向量长度 R = sqrt(mean(sin)²+mean(cos)²) 表示集中程度，用平均方向表示中心。

输出
----
out/terrain/TableS1f_terrain_range_primary.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S15_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "terrain")
os.makedirs(OUT, exist_ok=True)
CODES = os.environ.get("S15_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}


def aspect_stats(a_deg):
    a = np.deg2rad(a_deg[np.isfinite(a_deg)])
    if len(a) == 0:
        return np.nan, np.nan
    s, c = np.sin(a).mean(), np.cos(a).mean()
    R = float(np.hypot(s, c))
    mu = float(np.rad2deg(np.arctan2(s, c)) % 360)
    return R, mu


def main():
    rows = []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].copy()
        d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
        for lv, g in d.groupby("age_level"):
            dem = g["dem"].values.astype(float)
            slp = g["slope"].values.astype(float)
            R, mu = aspect_stats(g["aspect"].values.astype(float))
            rows.append(dict(
                zone=code, stage=STAGE[int(lv)], age_level=int(lv), n=len(g),
                dem_mean=np.nanmean(dem), dem_sd=np.nanstd(dem),
                dem_p5=np.nanpercentile(dem, 5), dem_p95=np.nanpercentile(dem, 95),
                dem_range=np.nanpercentile(dem, 95) - np.nanpercentile(dem, 5),
                slope_mean=np.nanmean(slp), slope_sd=np.nanstd(slp),
                slope_p5=np.nanpercentile(slp, 5),
                slope_p95=np.nanpercentile(slp, 95),
                slope_range=np.nanpercentile(slp, 95) - np.nanpercentile(slp, 5),
                aspect_R=R, aspect_mu=mu,
                lst_mean=g["Tem_mean"].mean(), lst_sd=g["Tem_mean"].std(),
                pre_mean=g["pre_mean"].mean(), pre_sd=g["pre_mean"].std(),
                ssm_mean=g["soil_humid"].mean(), ssm_sd=g["soil_humid"].std(),
                tc_mean=g["TC"].mean(), tc_med=g["TC"].median(),
                grey=len(g) < 100))
        print(f"{code}: done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"TableS1f_terrain_range_{RULE}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out[["zone", "stage", "n", "dem_p5", "dem_p95", "dem_sd",
               "slope_p5", "slope_p95", "slope_sd", "aspect_R"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    # PZ 的范围限制诊断：幼 vs 老
    for code in CODES:
        s = out[out.zone == code].set_index("age_level")
        if {3, 5} <= set(s.index):
            # slope 单位未在数据产品中记录（见 LOG S15 §4），故只写数值不加 °
            print(f"\n{code}: NearMature→Overmature  "
                  f"dem SD {s.loc[3,'dem_sd']:.0f}→{s.loc[5,'dem_sd']:.0f} m  "
                  f"slope SD {s.loc[3,'slope_sd']:.2f}→{s.loc[5,'slope_sd']:.2f}  "
                  f"ratio {s.loc[5,'dem_sd']/s.loc[3,'dem_sd']:.2f}")


if __name__ == "__main__":
    main()
