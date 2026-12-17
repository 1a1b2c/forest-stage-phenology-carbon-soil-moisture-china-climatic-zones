# -*- coding: utf-8 -*-
"""R2-2 D1 — 建立 3 km 分析表（QA 主口径）并重算起源/林型。

为什么要重算 origin
-------------------
CSV 里的 `N_P_CN` 是 1 km 人工林图（2=natural, 33=planted）**双线性重采样**到
3 km 的结果，−128 的 nodata 会把邻域权重污染成缺失。实测缺失率按 stage 极不均衡
（young 21–51 % vs mature 95–100 %），直接用它做天然/人工分层会引入阶段偏差。
这里改为在**原始 1 km 栅格**上取 3×3 窗口，直接算
    frac_planted = planted / (planted + natural)
    frac_natural = natural / (planted + natural)
    origin_cov   = (planted + natural) / 9      # 窗口内有效比例
缺失只发生在真正没有森林分类的地方，不再受重采样影响。

林型
----
MCD12Q1 2019（463 m, IGBP, 类别 1–5 = ENF/EBF/DNF/DBF/MF），两张瓦片
(lon60–120 / lon120–180)。按 7×7 窗口（≈3.2 km）算五类比例，分母为窗口内
类别 1–5 的像元数；林型覆盖率为森林像元占窗口比例。

输出
----
out/r2_2_table.pkl        六区合并表
out/origin_recompute.csv  CSV 双线性值 vs 栅格重算值的覆盖对照
"""
import os
import sys

import numpy as np
import pandas as pd
import pyproj
from osgeo import gdal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT as REV, PNF_TIF as PNF, MCD12Q1_DIR as LC_DIR  # noqa: E402

LC_TILES = [("LC_Type1_lon60_120.tif", -180.0, 120.0),
            ("LC_Type1_lon120_180.tif", 120.0, 180.0)]

OUT = os.path.join(REV, "out", "r2_2")
os.makedirs(OUT, exist_ok=True)

CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]

FOREST = {1: "ENF", 2: "EBF", 3: "DNF", 4: "DBF", 5: "MF"}


def read_tile(path, band=1):
    ds = gdal.Open(path)
    b = ds.GetRasterBand(band)
    buf = b.ReadRaster(0, 0, ds.RasterXSize, ds.RasterYSize, buf_type=gdal.GDT_Int32)
    a = np.frombuffer(buf, dtype=np.int32).reshape(ds.RasterYSize, ds.RasterXSize)
    return a, ds.GetGeoTransform(), ds


def window_index(x, y, gt, n, half):
    """(x,y) in raster CRS -> integer col/row, clipped so the window is in bounds."""
    col = np.floor((x - gt[0]) / gt[1]).astype(np.int64)
    row = np.floor((y - gt[3]) / gt[5]).astype(np.int64)
    col = np.clip(col, half, n[1] - half - 1)
    row = np.clip(row, half, n[0] - half - 1)
    return row, col


def main():
    # ---------- PNF (1 km, Krasovsky Albers) ----------
    print("loading 2020pnf ...")
    pnf, pgt, pds = read_tile(PNF)
    pnf = pnf.astype(np.int16)
    nod = int(pds.GetRasterBand(1).GetNoDataValue())
    print("  valid classes:", {int(k): int(v) for k, v in
                               zip(*np.unique(pnf, return_counts=True))})
    tr = pyproj.Transformer.from_crs(
        "EPSG:4326", pyproj.CRS.from_wkt(pds.GetProjection()), always_xy=True)

    # ---------- MCD12Q1 ----------
    print("loading MCD12Q1 tiles ...")
    lc = []
    for name, lo, hi in LC_TILES:
        a, gt, _ = read_tile(os.path.join(LC_DIR, name))
        lc.append((a, gt, lo, hi))
        print(f"  {name}: {a.shape}")

    frames, cov_rows = [], []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV, "out", "prep", f"{code}.pkl"))
        n0 = len(d)
        d = d[d[KEEP]].copy()
        lon = d["lon"].values
        lat = d["lat"].values

        # --- origin on native 1 km grid: 3x3 window ---
        x, y = tr.transform(lon, lat)
        r, c = window_index(x, y, pgt, pnf.shape, 1)
        win = np.stack([pnf[r + dr, c + dc]
                        for dr in (-1, 0, 1) for dc in (-1, 0, 1)], axis=1)
        nat = (win == 2).sum(1)
        pla = (win == 33).sum(1)
        val = nat + pla
        with np.errstate(invalid="ignore", divide="ignore"):
            frac_planted = np.where(val > 0, pla / val, np.nan)
            frac_natural = np.where(val > 0, nat / val, np.nan)
        d["frac_planted_native"] = frac_planted
        d["frac_natural_native"] = frac_natural
        d["origin_cov_native"] = val / 9.0

        # --- forest type on 463 m grid: 7x7 window ---
        labels = np.full(len(d), "", dtype=object)
        fr = {k: np.full(len(d), np.nan) for k in FOREST.values()}
        cov_f = np.zeros(len(d))
        for a, gt, lo, hi in lc:
            m = (lon >= lo) & (lon < hi)
            if not m.any():
                continue
            rr, cc = window_index(lon[m], lat[m], gt, a.shape, 3)
            w = np.stack([a[rr + dr, cc + dc]
                          for dr in range(-3, 4) for dc in range(-3, 4)], axis=1)
            isnat = np.isin(w, list(FOREST))
            tot = isnat.sum(1)
            cov_f[m] = tot / w.shape[1]
            for k, nm in FOREST.items():
                fr[nm][m] = np.where(tot > 0, (w == k).sum(1) / np.maximum(tot, 1), np.nan)
            # dominant class
            counts = np.stack([(w == k).sum(1) for k in FOREST], axis=1)
            dom = counts.argmax(1)
            keys = list(FOREST)          # [1, 2, 3, 4, 5]; dom is a 0-based column index
            lab = np.array([FOREST[keys[d]] if counts[i, d] > 0 else ""
                            for i, d in enumerate(dom)], dtype=object)
            labels[m] = lab
        d["forest_type_dom"] = labels
        d["ft_cov"] = cov_f
        # 已核实的数据缺口：lon>=120 的瓦片在 lat>52 全部为 0（GEE 导出被截断），
        # 不是"当地没有森林"。标记出来，统计时单独处理，不要当成缺失随机。
        d["lc_gap"] = (lon >= 120) & (lat > 52)
        for nm, v in fr.items():
            d[f"ft_{nm}"] = v

        frames.append(d)

        # --- coverage comparison ---
        old = np.clip((d["N_P_CN"] - 2.0) / 31.0, 0, 1)
        cov_rows.append(dict(
            zone=code, n_after_qa=len(d), n_before_qa=n0,
            cov_csv_bilinear=float(d["N_P_CN"].notna().mean()),
            cov_native_3x3=float((val > 0).mean()),
            cov_native_full=float((val == 9).mean()),
            ft_cov_mean=float(np.mean(cov_f)),
        ))
        print(f"  {code}: n={len(d)}  csv_cov={d['N_P_CN'].notna().mean():.3f}  "
              f"native_cov={(val > 0).mean():.3f}  ft_cov={np.mean(cov_f):.3f}")

    tab = pd.concat(frames, ignore_index=True)
    tab.to_pickle(os.path.join(OUT, f"r2_2_table_{RULE}.pkl"))
    pd.DataFrame(cov_rows).to_csv(os.path.join(OUT, "origin_recompute.csv"), index=False)
    print(f"\nwrote {len(tab)} rows -> r2_2_table_{RULE}.pkl")

    print("\n== 原生栅格口径下的起源覆盖（按区×阶段） ==")
    t = tab.dropna(subset=["frac_planted_native"])
    print(t.pivot_table(index="zone", columns="age_level",
                        values="origin_cov_native", aggfunc="mean").round(3).to_string())

    print("\n== 各阶段 %planted（原生口径，仅有效像元） ==")
    tab["_p"] = tab["frac_planted_native"]
    print(tab.pivot_table(index="zone", columns="age_level",
                          values="_p", aggfunc="median").round(3).to_string())

    # ---- 选择性诊断：origin 缺失点与有效点在表型/地形上是否不同 ----
    tab["_ok"] = tab["frac_planted_native"].notna()
    rows = []
    for (z, s), g in tab.groupby(["zone", "age_level"]):
        if g["_ok"].mean() > 0.98 or g["_ok"].mean() < 0.02:
            continue
        a, b = g[g["_ok"]], g[~g["_ok"]]
        rows.append(dict(zone=z, age_level=s, cov=g["_ok"].mean(),
                         d_gsl=a["growing"].median() - b["growing"].median(),
                         d_dem=a["dem"].median() - b["dem"].median(),
                         d_slope=a["slope"].median() - b["slope"].median(),
                         d_loss=a["loss_fores"].median() - b["loss_fores"].median()
                         if "loss_fores" in g else np.nan))
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(OUT, "origin_selection_check.csv"), index=False)
    print("\n== 起源缺失的选择性（有效中位数 − 缺失中位数） ==")
    print(sel.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
