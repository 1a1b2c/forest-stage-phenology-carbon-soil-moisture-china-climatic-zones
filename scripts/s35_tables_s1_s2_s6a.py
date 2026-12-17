# -*- coding: utf-8 -*-
"""S35 — Table S1 / S2 / S6a：三张纯文档表（不重算任何数据）。

三张表的内容都**来自已核对的产品元数据**，而不是新计算的结果：
  * Table S1  龄级阈值与面积占比——原样取自现行补充材料 Table S1
              （`supplementary information revised.docx` 的第 1 张表），
              本脚本只重排成 tidy 格式并加表注。
  * Table S2  14 行 × 10 列环境变量表——分辨/时段/2020 层/聚合方式取自
              方案 §R3-8 的已核事实表，重采样与有效支撑取自 S20 的
              `TableS2c_native_resolution.csv`（同一批事实）。
  * Table S6a 碳与水分的参考期/深度/单位——取自方案 §R2-7 A 的事实表。

因此本脚本**没有可复算的量**；若产品元数据未变，输出即最终稿。
唯一需要人工确认的是 Table S1 的面积占比：它是 30 m 林龄图按 stage 的面积占比，
与分析像元计数（Table S1b）不是同一口径，两者不应互相校验。

输出：out/tables/TableS1_age_thresholds.csv
      out/tables/TableS2_environment_variables.csv
      out/tables/TableS6a_carbon_metadata.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ Table S1
# 阈值是分区清查等级（不重算）；占比由 s53 在 30 m 林龄图上逐像元统计后读入。
# 2026-10-22（LOG S60）：原实现把旧 SI 的一组数字硬编码在此，那组数字经核对
# 实为"3 km 分析样本（质检前）的像元占比"，与表注所称的 30 m 图面积占比不符，
# 且 STZ 行任何现有数据都复现不了。现改为从 s53 的输出读取，六区全部可复算。
THRESH_TEXT = {
    "CTZ": ["0–26", "26–51", "51–81", "81–121", ">121"],
    "MTZ": ["0–21", "21–46", "46–71", "71–101", ">101"],
    "WTZ": ["0–16", "16–36", "36–56", "56–86", ">86"],
    "STZ": ["0–11", "11–26", "26–46", "46–71", ">71"],
    "TZ": ["0–6", "6–16", "16–31", "31–51", ">51"],
    "PZ": ["0–21", "21–41", "41–71", "71–101", ">101"],
}
STAGES = ["Young", "HalfMature", "NearMature", "Mature", "Overmature"]
SHARE_CSV = os.path.join(OUT, "TableS1_30m_stage_share.csv")


def s1_rows():
    """读 s53 的 30 m 面积占比，返回 ("阈值 / 面积占比 %") 六行。"""
    if not os.path.exists(SHARE_CSV):
        raise SystemExit(
            "缺少 %s：先运行 s53_30m_stage_share.py（需 DL 环境，含 rasterio）"
            % SHARE_CSV)
    d = pd.read_csv(SHARE_CSV).set_index("zone")
    rows = []
    for z in ("CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"):
        vals = [float(d.loc[z, f"pct_area_{s}"]) for s in STAGES]
        assert abs(sum(vals) - 100.0) < 1e-6, (z, vals)
        rows.append((z,) + tuple(f"{t} / {v:.3f}"
                                 for t, v in zip(THRESH_TEXT[z], vals)))
    return rows


S1_NOTE = (
    "Each cell gives the age threshold (years) and, after the slash, the area "
    "proportion (%) of that stage within the zone. Proportions were computed at "
    "30 m on the China forest-age map intersected with the zone boundaries, "
    "weighting each raster row by the cosine of its latitude so that the share "
    "is an area share on the geographic grid (s53_30m_stage_share.py). The "
    "quality-controlled phenological sample analysed in the paper has a "
    "different composition, because MCD12Q2 quality screening and the 3 km grid "
    "retain different fractions of each stage in each zone; the pixel count of "
    "every zone × stage group is given in Table S2, and the two sets of shares "
    "are therefore not expected to coincide. Thresholds are zone-specific "
    "inventory classes (State Forestry Administration, 2014; Lei et al., 2018); "
    "'overmature' is the inventory class beyond maturity and does not imply "
    "physiological senescence. Thresholds were not tuned to the phenology data."
)

# ------------------------------------------------------------------ Table S2
# 事实来源：方案 §R3-8 §2 已核表 + S20 的 TableS2c。
S2_COLS = ["variable", "product_version", "native_resolution", "native_grid",
           "period", "layer_2020", "temporal_aggregation", "unit_raw_to_working",
           "resampling_to_3km", "role", "note"]
S2 = [
    dict(variable="Land surface temperature (LST)",
         product_version="TRIMS LST (Tang et al., 2024)",
         native_resolution="1 km", native_grid="regular lat/lon",
         period="2000–2022, daily", layer_2020="yes",
         temporal_aggregation="daily → monthly mean → 12-month mean",
         unit_raw_to_working="K (no conversion)",
         resampling_to_3km="area-weighted mean", role="predictor",
         note="All-weather merged reanalysis–thermal product."),
    dict(variable="Precipitation (PRE)",
         product_version="1 km monthly precipitation (method: Peng et al., 2019; "
                         "National Earth System Science Data Center)",
         native_resolution="1 km", native_grid="regular lat/lon",
         period="1901–2020 (data provider; version number not carried by the files)",
         layer_2020="yes (pre_2020/1–12.tif)",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="0.1 mm → mm month⁻¹",
         resampling_to_3km="area-weighted mean", role="predictor",
         note="Dataset is cited only through the year used (2020); no later "
              "version is claimed."),
    dict(variable="Atmospheric CO₂ (CO₂)",
         product_version="OCO2_GEOS_L3CO2_MONTH (NASA GMAO)",
         native_resolution="0.5° × 0.625°", native_grid="regular lat/lon",
         period="2014–present, monthly", layer_2020="yes",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="volume % → ppm (0.041 % ≈ 410 ppm; ×10⁴)",
         resampling_to_3km="nearest containing cell (grid alignment only)",
         role="predictor (coarse)",
         note="Effective support 56 × 57 km; national 2020 range is narrow "
              "(≈405–415 ppm), so the field acts as a regional constant. "
              "Scaling is rank-preserving, so RF results are unchanged."),
    dict(variable="Surface net solar radiation (SSR)",
         product_version="ERA5 monthly averaged surface net solar radiation, "
                         "0.25°, 1982–2020 (Hersbach et al., 2020)",
         native_resolution="delivered 0.05° (≈5.5 km); effective support 0.25°",
         native_grid="regular lat/lon",
         period="1982–2020, monthly", layer_2020="yes (SSR_20201–012.asc)",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="J m⁻² d⁻¹ (no conversion)",
         resampling_to_3km="nearest containing cell (grid alignment only)",
         role="predictor (coarse)",
         note="The 0.05° grid was produced by CDO interpolation from 0.25°; "
              "resampling adds no spatial information. Both numbers are reported."),
    dict(variable="Vapour pressure deficit (VPD)",
         product_version="CHM_Drought v1.0 (Zhang & Miao, 2024)",
         native_resolution="0.1°", native_grid="regular lat/lon",
         period="1961–2022, monthly", layer_2020="yes (2020 months 1–12)",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="hPa (no conversion)",
         resampling_to_3km="nearest containing cell (grid alignment only)",
         role="predictor (coarse)", note="Effective support ≈11 km."),
    dict(variable="Evaporative demand drought index (EDDI)",
         product_version="CHM_Drought v1.0 (Zhang & Miao, 2024)",
         native_resolution="0.1°", native_grid="regular lat/lon",
         period="1961–2022, monthly", layer_2020="yes",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="dimensionless",
         resampling_to_3km="nearest containing cell (grid alignment only)",
         role="predictor (coarse)", note="Effective support ≈11 km."),
    dict(variable="Self-calibrating PDSI (SC_PDSI)",
         product_version="CHM_Drought v1.0 (Zhang & Miao, 2024)",
         native_resolution="0.1°", native_grid="regular lat/lon",
         period="1961–2022, monthly", layer_2020="yes",
         temporal_aggregation="12-month mean",
         unit_raw_to_working="dimensionless",
         resampling_to_3km="nearest containing cell (grid alignment only)",
         role="predictor (coarse)", note="Effective support ≈11 km."),
    dict(variable="Elevation (DEM)",
         product_version="GEBCO_2020 Grid",
         native_resolution="15 arc-sec (≈450 m)", native_grid="regular lat/lon",
         period="2020 (static)", layer_2020="static",
         temporal_aggregation="—",
         unit_raw_to_working="m (no conversion)",
         resampling_to_3km="area-weighted mean", role="predictor", note=""),
    dict(variable="Slope",
         product_version="derived from GEBCO_2020 on a 0.029° grid",
         native_resolution="0.029° (≈3.2 km)", native_grid="regular lat/lon",
         period="2020 (static)", layer_2020="static",
         temporal_aggregation="—",
         unit_raw_to_working="° (no conversion)",
         resampling_to_3km="computed on the 0.029° aggregated DEM, then assigned to the containing cell",
         role="predictor", note="Degrees from the ArcGIS Slope tool."),
    dict(variable="Aspect",
         product_version="derived from GEBCO_2020 on a 0.029° grid",
         native_resolution="0.029° (≈3.2 km)", native_grid="regular lat/lon",
         period="2020 (static)", layer_2020="static",
         temporal_aggregation="—",
         unit_raw_to_working="° (no conversion)",
         resampling_to_3km="computed on the 0.029° aggregated DEM, then assigned to the containing cell",
         role="predictor", note="Degrees from the ArcGIS Aspect tool; sine and cosine components were used where a circular treatment was required."),
    dict(variable="Longitude (lon)",
         product_version="3 km analysis grid centre",
         native_resolution="0.027°", native_grid="regular lat/lon",
         period="static", layer_2020="static", temporal_aggregation="—",
         unit_raw_to_working="° (no conversion)", resampling_to_3km="—",
         role="predictor", note=""),
    dict(variable="Latitude (lat)",
         product_version="3 km analysis grid centre",
         native_resolution="0.027°", native_grid="regular lat/lon",
         period="static", layer_2020="static", temporal_aggregation="—",
         unit_raw_to_working="° (no conversion)", resampling_to_3km="—",
         role="predictor", note=""),
    dict(variable="Phenology: GSL, SOS, EOS",
         product_version="MCD12Q2 v6.1 (Friedl et al., 2022)",
         native_resolution="500 m", native_grid="MODIS sinusoidal",
         period="2020", layer_2020="yes",
         temporal_aggregation="single-year metrics (no temporal averaging)",
         unit_raw_to_working="days since 1970-01-01 → DOY (−18261)",
         resampling_to_3km="averaged to 3 km after nearest-neighbour assignment "
                           "to the 30 m age grid",
         role="response", note="GSL = EOS − SOS = dormancy − greenup + 186."),
    dict(variable="Forest age",
         product_version="China 30 m forest age map, 2020 (Cheng et al., 2024)",
         native_resolution="30 m", native_grid="regular lat/lon",
         period="2020", layer_2020="yes",
         temporal_aggregation="single map",
         unit_raw_to_working="years (no conversion)",
         resampling_to_3km="area-weighted mean, then classified with "
                           "zone-specific thresholds (Table S1)",
         role="stratification", note="A 3 km pixel carries the stage of its mean "
                                     "stand age, not a majority vote."),
]

# ---------------------------------------------------------------- Table S6a
S6A = [
    dict(component="SOC", product="SoilGrids 2.0 `soc`",
         native_resolution="250 m",
         depth_or_support="0–5, 5–15, 15–30, 30–60, 60–100, 100–200 cm",
         reference_period="Static model prediction from legacy soil profiles; "
                          "the 2020 layer is a prediction, not a 2020 inventory",
         processing_to_3km="3 km product (`*_3000.tif`); native 250 m",
         unit_raw_to_working="dg kg⁻¹ → g kg⁻¹ (÷10)"),
    dict(component="BD", product="SoilGrids 2.0 `bdod`",
         native_resolution="250 m", depth_or_support="same six layers",
         reference_period="as SOC", processing_to_3km="as SOC",
         unit_raw_to_working="cg cm⁻³ → kg m⁻³ (×10)"),
    dict(component="AGBC", product="Chen et al. (2023)",
         native_resolution="1 km", depth_or_support="canopy",
         reference_period="annual 2002–2021; 2020 layer used",
         processing_to_3km="3 × 3 mean (ArcGIS Aggregate MEAN)",
         unit_raw_to_working="tC ha⁻¹ (= Mg C ha⁻¹)"),
    dict(component="BGBC", product="Chen et al. (2023)",
         native_resolution="1 km", depth_or_support="root",
         reference_period="annual 2002–2021; 2020 layer used",
         processing_to_3km="3 × 3 mean (ArcGIS Aggregate MEAN)",
         unit_raw_to_working="tC ha⁻¹ (= Mg C ha⁻¹)"),
    dict(component="SSM", product="SSD_SMAP (Yang & Wang, 2023)",
         native_resolution="36 km", depth_or_support="0–50 mm",
         reference_period="daily 2015–2021; 2020 annual mean used",
         processing_to_3km="resampled to 3 km; no new information is added",
         unit_raw_to_working="m³ m⁻³"),
    dict(component="Phenology", product="MCD12Q2 v6.1",
         native_resolution="500 m", depth_or_support="—",
         reference_period="2020", processing_to_3km="averaged to 3 km",
         unit_raw_to_working="DOY"),
]
S6A_NOTE = (
    "1 Mg C ha⁻¹ = 1 tC ha⁻¹. SOC stocks to 200 cm were computed as "
    "Σᵢ SOCᵢ·BDᵢ·Dᵢ/100 over the six SoilGrids layers, without a "
    "coarse-fragment correction. "
    "SoilGrids uncertainty is reported at product level; no per-pixel "
    "q0.05/q0.95 layers were propagated to the 3 km grid, so the 5–95 % "
    "ranges given in Table S6 are spatial (pixel) ranges, not uncertainty "
    "intervals."
)


def main():
    t1 = pd.DataFrame(s1_rows(), columns=["zone", "young", "half_mature",
                                          "near_mature", "mature", "overmature"])
    t1.to_csv(os.path.join(OUT, "TableS1_age_thresholds.csv"), index=False)

    t2 = pd.DataFrame(S2, columns=S2_COLS)
    assert len(t2) == 14, f"Table S2 应为 14 行，实际 {len(t2)}"
    t2.to_csv(os.path.join(OUT, "TableS2_environment_variables.csv"), index=False)

    t6 = pd.DataFrame(S6A)
    t6.to_csv(os.path.join(OUT, "TableS6a_carbon_metadata.csv"), index=False)

    with open(os.path.join(OUT, "TableS1_S2_S6a_notes.md"), "w",
              encoding="utf-8") as f:
        f.write("## Table S1 – note\n\n" + S1_NOTE + "\n\n")
        f.write("## Table S6a – note\n\n" + S6A_NOTE + "\n")

    pd.set_option("display.width", 200)
    print(t1.to_string(index=False))
    print("\nTable S2:", len(t2), "行 ×", len(t2.columns), "列")
    print(t2[["variable", "native_resolution", "period", "role"]]
          .to_string(index=False))
    print("\nTable S6a:", len(t6), "行")


if __name__ == "__main__":
    main()
