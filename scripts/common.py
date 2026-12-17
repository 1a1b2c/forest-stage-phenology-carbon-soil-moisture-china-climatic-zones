# -*- coding: utf-8 -*-
"""Shared helpers for the code of

    Forest Stage Phenology and Its Associations with Carbon and Soil Moisture
    Across China's Climatic Zones

Paths are supplied through environment variables, so no machine-specific
location is hard-coded. Defaults assume the layout described in README.md:
scripts/ and data/ as siblings, outputs written under run/.

Environment variables
---------------------
FOREST_TILE_DIR       MCD12Q2 C6.1 HDF4 tiles. Use an ASCII path (or a
                      junction/symlink as C:\mcd) because on some Windows
                      installs GDAL's HDF4 driver cannot open paths that
                      contain non-ASCII characters.
FOREST_DATA_SNAPSHOT  directory holding the 12 pre-extracted pixel tables
                      ({zone}1.csv, one per climatic zone; see README.md)
FOREST_RUN_DIR        output root; scripts write to <run>/out/...
FOREST_MOD13A3_DIR    directory with the MOD13A3 3 km EVI rasters (s11a)
FOREST_CLIP_DIR       directory with the 30 m forest-age clip rasters (s47, s53)
FOREST_PNF_TIF        China planted/natural forest map 2020 (r22_01)
FOREST_MCD12Q1_DIR    directory with the MCD12Q1 land-cover tiles (r22_01)

Grid facts (MCD12Q2 C6.1)
-------------------------
  * Grid: 2400 x 2400, sinusoidal, pixel 463.3127165279165 m,
    tile width 1111950.519667 m.
  * Date layers are packed int16 = days since 1970-01-01, fill = 32767,
    two bands = Num_Modes (up to 2 cycles).
    CSV greenup = raw - 18341 (2020-03-20, DOY 80 of a leap year)
    CSV dormancy = raw - 18527 (2020-09-22, DOY 266)
    hence GSL = dormancy - greenup + 186 exactly (verified: SD 3e-4 d).
  * QA_Detailed / QA_Overall are separate layers with Num_Modes bands;
    QA_Detailed takes 0..3 (plus 32767 fill), 0=best 1=good 2=caution 3=bad.
"""
import math
import os

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

R_EARTH = 6371007.181
TILE_SIZE = 1111950.519667
PIXEL = 463.3127165279165

TILE_DIR = os.environ.get("FOREST_TILE_DIR", r"C:\mcd")
DATA_SNAPSHOT = os.environ.get("FOREST_DATA_SNAPSHOT",
                               os.path.join(_REPO_ROOT, "data", "snapshot"))
REV_ROOT = os.environ.get("FOREST_RUN_DIR", os.path.join(_REPO_ROOT, "run"))
MOD13A3_DIR = os.environ.get("FOREST_MOD13A3_DIR",
                             os.path.join(_REPO_ROOT, "data", "MOD13A3_061"))
CLIP_DIR = os.environ.get("FOREST_CLIP_DIR",
                          os.path.join(_REPO_ROOT, "data", "clip"))
PNF_TIF = os.environ.get("FOREST_PNF_TIF",
                         os.path.join(_REPO_ROOT, "data", "2020pnf.tif"))
MCD12Q1_DIR = os.environ.get("FOREST_MCD12Q1_DIR",
                             os.path.join(_REPO_ROOT, "data", "MCD12Q1_export"))

ZONES = ["寒温带", "中温带", "暖温带", "亚热带", "热带", "青藏高原"]
ZONE_CODE = {"寒温带": "CTZ", "中温带": "MTZ", "暖温带": "WTZ",
             "亚热带": "STZ", "热带": "TZ", "青藏高原": "PZ"}

FILL = 32767
GREENUP_EPOCH = 18341   # raw -> CSV offset for greenup / SOS
DORMANCY_EPOCH = 18527  # raw -> CSV offset for dormancy / EOS
DOY_SOS_BASE = 80       # 2020-03-20 in a leap year
DOY_EOS_BASE = 266      # 2020-09-22


def snapshot_csv(zone):
    """Path to the pre-QA pixel table of one climatic zone in DATA_SNAPSHOT."""
    return os.path.join(DATA_SNAPSHOT, f"{zone}1.csv")


def tile_index(lon, lat):
    """Return (hv, x, y) sinusoidal tile id and coordinates (vectorised)."""
    x = R_EARTH * np.radians(lon) * np.cos(np.radians(lat))
    y = R_EARTH * np.radians(lat)
    h = 18 + np.floor(x / TILE_SIZE).astype(int)
    v = 8 - np.floor(y / TILE_SIZE).astype(int)
    hv = np.char.add(np.char.add(np.char.add("h", np.char.zfill(h.astype(str), 2)),
                                 "v"), np.char.zfill(v.astype(str), 2))
    return hv, x, y, h, v


def pixel_index(hv, x, y, h, v):
    col = np.floor((x - (h - 18) * TILE_SIZE) / PIXEL).astype(int)
    row = np.floor(((9 - v) * TILE_SIZE - y) / PIXEL).astype(int)
    return row, col


def tile_path(hv):
    for f in os.listdir(TILE_DIR):
        if f.endswith(".hdf") and f.split(".")[2] == hv:
            return os.path.join(TILE_DIR, f)
    return None


def _subdataset(path, name):
    from osgeo import gdal  # kept local: only S01 needs GDAL, the analysis env does not ship it
    ds = gdal.Open(path)
    for s in ds.GetSubDatasets():
        if s[0].endswith(":" + name):
            return s[0]
    raise KeyError(name)


def read_layer(hv, name, band=1, fill_to_nan=True):
    """Read one band of one EOS grid layer as float32 with fill -> NaN."""
    from osgeo import gdal
    path = tile_path(hv)
    sub = _subdataset(path, name)
    ds = gdal.Open(sub)
    b = ds.GetRasterBand(band)
    buf = b.ReadRaster(0, 0, ds.RasterXSize, ds.RasterYSize, buf_type=gdal.GDT_Int32)
    a = np.frombuffer(buf, dtype=np.int32).reshape(ds.RasterYSize, ds.RasterXSize).astype(np.float32)
    if fill_to_nan:
        a[a == FILL] = np.nan
    return a
