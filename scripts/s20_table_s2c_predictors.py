# -*- coding: utf-8 -*-
"""S20 — 生成 Table S2c：12 个预测因子的原生分辨率与有效支撑（R3-8 §4 方案 A-3）。

为什么单列"交付网格"和"有效支撑"两栏
------------------------------------
审稿人 R3-8 的核心区分是：文件格点密 ≠ 空间信息多。
SSR 的文件是 0.05°（由 ERA5 0.25° 经 CDO 插值而来），若只写 0.05° 就等于把插值
当成分辨率提升，正好撞在审稿人枪口上。所以两栏都必须写。

数据来源
--------
分辨率与重采样方式**全部来自方案 R3-8 §2 的已核事实表**（2026-10-20 核对），
本脚本只是把它落成 CSV，不新增任何数值。
km 换算统一在 35°N 计算：1° 纬 = 111.32 km，1° 经 = 111.32·cos(35°) = 91.2 km。
（CO₂ 的 0.625° 经向在此纬度约 57 km，与纬向 0.5° 的 55.6 km 接近，故写 ≈55 × 57。）

输出
----
out/tables/TableS2c_native_resolution.csv
"""
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

DEG_LAT = 111.32
DEG_LON35 = 111.32 * math.cos(math.radians(35.0))


def km(dlat, dlon=None):
    dlon = dlat if dlon is None else dlon
    if dlat == dlon:
        return f"{dlat * DEG_LAT:.0f}"
    return f"{dlat * DEG_LAT:.0f} × {dlon * DEG_LON35:.0f}"


ROWS = [
    # predictor, dataset, native, resampling, effective_support_note, role
    ("LST (Tem_mean)", "TRIMS (Tang et al., 2024)", "1 km",
     "area-weighted mean", "1 km", "fine"),
    ("Precipitation (pre_mean)", "Peng et al. (2019)", "1 km",
     "area-weighted mean", "1 km", "fine"),
    ("CO2 (CO2_mean)", "OCO2_GEOS_L3CO2_MONTH", "0.5° × 0.625°",
     "nearest containing cell", f"{km(0.5, 0.625)} km", "coarse"),
    ("SSR", "ERA5 surface net solar radiation (Hersbach et al., 2020)",
     "delivered 0.05° / effective 0.25°",
     "nearest containing cell", "28 km (effective support 0.25°)", "coarse"),
    ("VPD", "CHM_Drought v1.0", "0.1°",
     "nearest containing cell", "11 km", "coarse"),
    ("EDDI", "CHM_Drought v1.0", "0.1°",
     "nearest containing cell", "11 km", "coarse"),
    ("SC_PDSI", "CHM_Drought v1.0", "0.1°",
     "nearest containing cell", "11 km", "coarse"),
    ("Longitude (lon)", "3 km grid centre", "0.027°",
     "—", "3 km", "grid"),
    ("Latitude (lat)", "3 km grid centre", "0.027°",
     "—", "3 km", "grid"),
    ("Elevation (dem)", "GEBCO_2020", "15″ (≈450 m)",
     "area-weighted mean", "0.45 km", "fine"),
    ("Slope (slope)", "derived from GEBCO_2020 on a 0.029° grid",
     "0.029° (≈3.2 km)",
     "computed on the 0.029° aggregated DEM, then assigned to the containing cell",
     "3.2 km", "grid"),
    ("Aspect (aspect)", "derived from GEBCO_2020 on a 0.029° grid",
     "0.029° (≈3.2 km)",
     "computed on the 0.029° aggregated DEM, then assigned to the containing cell",
     "3.2 km", "grid"),
    ("Forest age", "Cheng et al. (2024b)", "30 m",
     "area-weighted mean", "0.03 km", "fine"),
]


def main():
    d = pd.DataFrame(ROWS, columns=["predictor", "dataset", "native_resolution",
                                    "resampling", "effective_support_km", "role"])
    # S-a 只剔除**粗于 0.1°**的（CO₂ 0.5°、SSR 0.25°）；恰好 0.1° 的 VPD/EDDI/SC_PDSI 保留
    native_deg = {"CO2 (CO2_mean)": 0.5, "SSR": 0.25}
    d["coarser_than_3km"] = d.role.map({"coarse": "yes", "fine": "no", "grid": "no"})
    d["used_in_SA"] = [("no" if native_deg.get(p, 0.0) > 0.1 else "yes")
                       for p in d.predictor]
    d["note"] = ""
    d.loc[d.predictor.str.startswith("SSR"), "note"] = (
        "Delivered on a 0.05° grid produced by CDO interpolation from 0.25°; "
        "the effective support remains 0.25°. Both numbers must be reported.")
    d.loc[d.predictor.str.startswith("CO2"), "note"] = (
        "National range in 2020 is small (~405–415 ppm), so this predictor is "
        "effectively a regional constant.")
    d.loc[d.predictor.str.startswith(("Slope", "Aspect")), "note"] = (
        "Computed by the ArcGIS Slope and Aspect tools on a 7 × 7 mean "
        "aggregation of the 15″ GEBCO grid: the 0.029° block is 8% wider than "
        "the 0.027° analysis grid, so the support is at, not below, the "
        "analysis scale.")
    p = os.path.join(OUT, "TableS2c_native_resolution.csv")
    d.to_csv(p, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(d[["predictor", "native_resolution", "effective_support_km",
             "role", "used_in_SA"]].to_string(index=False))
    print(f"\nsaved {p}")
    print(f"\n粗于 0.1° 的变量（S-a 剔除）：{list(d.loc[d.used_in_SA == 'no', 'predictor'])}")


if __name__ == "__main__":
    main()
