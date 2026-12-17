# Forest Stage Phenology and Its Associations with Carbon and Soil Moisture Across China's Climatic Zones

Repository for the analysis code and derived summary tables of the manuscript
*Forest Stage Phenology and Its Associations with Carbon and Soil Moisture
Across China's Climatic Zones*.

## Contents

| Path | What it is |
|---|---|
| `scripts/` | Analysis scripts (`sNN_*.py`, plus `common.py` and the `r22_*.py` origin/forest-type sensitivity scripts) |
| `SCRIPT_MAP.csv` | Mapping between working script names and the names used here |
| `derived_tables/` | Summary CSVs, prefixed by their `out/` subdirectory |
| `si_tables/` | Supporting tables A1-A28, with captions and notes in `si_tables/SI_tables_README.md` |
| `environment.yml` | Package versions measured from the environments that produced the tables |
| `LICENSE-CODE.txt` / `LICENSE-DATA.txt` | MIT (code) / CC-BY-4.0 (derived tables) |
| `MANIFEST.csv` | Relative path, size and SHA-256 of every file |

## What is not included

Raw and intermediate data are not redistributed. In particular the 3 km
pixel stores (`out/prep/*.pkl`), the fitted random-forest models, per-pixel
extraction results, and all `.npz` / `.joblib` / `.pkl` / `.h5` files are
excluded. The scripts assume these are regenerated from the source products
below by running them in numeric order.

## Source products

Generated from `derived_tables/tables__TableS2_environment_variables.csv`
(the environmental-variable summary in the Supplementary Information):

| Variable | Product / version | Native resolution | Period |
|---|---|---|---|
| Land surface temperature (LST) | TRIMS LST (Tang et al., 2024) | 1 km | 2000-2022, daily |
| Precipitation (PRE) | 1 km monthly precipitation (method: Peng et al., 2019; National Earth System Science Data Center) | 1 km | 1901-2020 (data provider; version number not carried by the files) |
| Atmospheric CO2 (CO2) | OCO2_GEOS_L3CO2_MONTH (NASA GMAO) | 0.5 deg x 0.625 deg | 2014-present, monthly |
| Surface net radiation (SSR) | ERA5-based net solar radiation for China, 1982-2020 (Wang, 2021, Atmosphere 12:1390) | delivered 0.05 deg (~5.5 km); effective support 0.25 deg | 1982-2020, monthly |
| Vapour pressure deficit (VPD) | CHM_Drought v1.0 (Zhang & Miao, 2024) | 0.1 deg | 1961-2022, monthly |
| Evaporative demand drought index (EDDI) | CHM_Drought v1.0 (Zhang & Miao, 2024) | 0.1 deg | 1961-2022, monthly |
| Self-calibrating PDSI (SC_PDSI) | CHM_Drought v1.0 (Zhang & Miao, 2024) | 0.1 deg | 1961-2022, monthly |
| Elevation (DEM) | GEBCO_2020 Grid | 15 arc-sec (~450 m) | 2020 (static) |
| Slope | derived from GEBCO_2020 on a 0.029 deg grid | 0.029 deg (~3.2 km) | 2020 (static) |
| Aspect | derived from GEBCO_2020 on a 0.029 deg grid | 0.029 deg (~3.2 km) | 2020 (static) |
| Longitude (lon) | 3 km analysis grid centre | 0.027 deg | static |
| Latitude (lat) | 3 km analysis grid centre | 0.027 deg | static |
| Phenology: GSL, SOS, EOS | MCD12Q2 v6.1 (Friedl et al., 2022) | 500 m | 2020 |
| Forest age | China 30 m forest age map, 2020 (Cheng et al., 2024) | 30 m | 2020 |
| Land cover (forest type) | MCD12Q1 | 463 m | 2019 |
| Planted vs natural forest | China planted and natural forest map 1990-2020 | 1 km | 2020 |
| EVI | MOD13A3.061 | 1 km / 3 km | 2020, monthly |
| NPP | MOD17A3HGF | 500 m | 2020, annual |

Each source product remains under its own licence; obtain it from the
provider. The derived tables here are the only material that this
repository redistributes.

## Configuring and running

All machine-specific locations are read from environment variables in
`scripts/common.py`. Without them, defaults assume this layout:

```
<repo>/
  data/snapshot/{zone}1.csv     the 12 pre-extracted pixel tables (one row per 3 km pixel)
  data/MOD13A3_061/             MOD13A3 3 km EVI_2020_MM_3000.tif (s11a)
  data/clip/                    30 m forest-age clip rasters (s47, s53)
  data/2020pnf.tif              planted/natural forest map (r22_01)
  data/MCD12Q1_export/          MCD12Q1 tiles (r22_01)
  run/out/...                   all outputs
```

| Variable | Purpose |
|---|---|
| `FOREST_TILE_DIR` | MCD12Q2 C6.1 HDF4 tiles (default `C:\mcd`, an ASCII junction to the tiles) |
| `FOREST_DATA_SNAPSHOT` | folder with the 12 pixel tables `{zone}1.csv` (Chinese zone names) |
| `FOREST_RUN_DIR` | output root; every script writes under `<run>/out/` |
| `FOREST_MOD13A3_DIR` | MOD13A3 EVI rasters for `s11a` |
| `FOREST_CLIP_DIR` | 30 m forest-age clip rasters for `s47`, `s53` |
| `FOREST_PNF_TIF` | planted/natural forest map 2020 for `r22_01` |
| `FOREST_MCD12Q1_DIR` | MCD12Q1 tiles for `r22_01` |
| `FOREST_OLD_FIT_CSV` | optional pre-QA GMM fit table enabling the old-fit comparison in `s52` |

The 12 environmental predictors and the phenology, age and terrain inputs of
the pixel tables are documented above (product list from Table S2 of the
Supplementary Information). The 113-column pixel tables hold those inputs
together with the response variables (total carbon, surface soil moisture),
monthly climate series, SIF, NPP and the planted-origin flag. `s01`
adds MODIS QA flags from the raw MCD12Q2 tiles, and `s02` attaches them and the
primary/strict QA filters; everything downstream reads `out/prep/<ZONE>.pkl`.

Run order: `s01` -> `s02` -> `s03` -> `s04` -> `s05` -> ... in numeric order.
A second environment is needed only for the GDAL/HDF4 and rasterio steps
(`s01`, `s02`, `s11a`, `s26`, `s47`, `s53`, `r22_01`); see `environment.yml`.
The R2-2 sensitivity scripts (`r22_01` to `r22_08`) run after `s02` and write
under `out/r2_2/`.

## Reproducing Fig. 2

The curves in Fig. 2b-g are Gaussian mixture fits to the pooled
phenological distributions of each zone x stage group on the
quality-controlled sample (n = 376,104). Their parameters are in
`derived_tables/tables__fig2_gmm_params_primary.csv` (n, AIC/BIC,
component means, standard deviations, weights, weighted mean and
weighted SD per group), and `scripts/s52_fig2_height_curves.py` regenerates
both the fits and the panel block from the prepared pixel stores.
The zone x stage GMM-GAM comparison quoted in Section 2.2 is
`si_tables/TableA7_gmm_vs_gam.csv` (subtropical zone only).

## Supporting tables A1-A28

`si_tables/` holds 28 summary tables that were printed as Tables
S1c-S9 in an earlier version of the Supplementary Information, plus
two tables new in this revision. They are deposited here, with
`si_tables/SI_tables_README.md` giving the caption and note of each.
The Supplementary Information now carries only Tables S1-S7. The
manuscript does not cite the A tables; Text S7 of the Supplementary
Information points to A25 for the full interaction tests, and the
response letter cites A25a and A25b. Every number taken from them is
stated in the text, in Tables S1-S7, or in the response letter. Each
CSV was exported from the built supplementary document rather than
recomputed, so the cells are identical to those printed.

## Data note

`derived_tables/evi__` and `derived_tables/sif__` contain only the
summary tables (`Table*`-prefixed files). The per-pixel extraction
outputs are excluded because they reproduce the source rasters at
pixel level.
