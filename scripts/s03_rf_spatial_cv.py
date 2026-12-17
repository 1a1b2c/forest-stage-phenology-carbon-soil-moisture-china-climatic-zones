# -*- coding: utf-8 -*-
"""S03 — zone x stage random-forest models with spatially blocked validation.

Answers R2-5 (spatially separated validation, effect sizes with uncertainty) and
R3-11 (residual spatial autocorrelation).  For every zone x stage x target we
report, side by side:
    R2_random   the original 80/20 random split (random_state 42, 100 trees)
    R2_spatial  10-fold GroupKFold on 50 km blocks of the MODIS sinusoidal grid
    RMSE / MAE  for both
    Moran_I     Moran's I (k = 8 nearest neighbours, row standardised) of the
                out-of-fold residuals

The fitted full-data model is dumped so that S05 can compute SHAP without
refitting.  Groups with n < 100 are flagged `grey=True` and are not interpreted
(pre-committed rule of the plan).

Usage:  python s03_rf_spatial_cv.py [primary|strict]
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, ZONE_CODE, tile_index

PRED = ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD", "SC_PDSI", "EDDI",
        "aspect", "dem", "slope", "lon", "lat"]
TARGETS = ["growing", "greenup", "dormancy"]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
BLOCK = 50000.0

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", f"rf_{RULE}")
MODELS = os.path.join(OUT, "models")
os.makedirs(MODELS, exist_ok=True)
print(f"rule={RULE} -> {KEEP}")


def morans_i(coords, resid, k=8, max_n=20000, seed=0):
    """Moran's I of residuals on a k-nearest-neighbour graph."""
    n = len(resid)
    if n < 50:
        return np.nan
    if n > max_n:
        idx = np.random.RandomState(seed).choice(n, max_n, replace=False)
        coords, resid = coords[idx], resid[idx]
        n = max_n
    z = resid - resid.mean()
    tree = cKDTree(coords)
    _, nn = tree.query(coords, k=k + 1)
    nn = nn[:, 1:]
    w = np.ones_like(nn, dtype=np.float64) / k
    zz = z[nn] * z[:, None]
    I = (n / (k * n)) * zz.sum() / (z ** 2).sum()
    return float(I)


def main():
    recs = []
    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        df = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        df = df[df[KEEP]]
        _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
        df = df.assign(_x=x, _y=y)
        df["_blk"] = (np.floor(df._x / BLOCK).astype(np.int64) * 100003
                      + np.floor(df._y / BLOCK).astype(np.int64))
        for lvl, g in df.groupby("age_level"):
            g = g.dropna(subset=PRED + TARGETS)
            if len(g) < 30:
                print(f"  skip {code} {STAGE.get(int(lvl), lvl)} n={len(g)}")
                continue
            X = g[PRED].astype(np.float64).values
            coords = g[["_x", "_y"]].values
            blocks = g["_blk"].values
            nblk = len(np.unique(blocks))
            grey = len(g) < 100
            Xtr, Xte = train_test_split(np.arange(len(g)), test_size=0.2, random_state=42)
            k = min(10, nblk)
            gkf = GroupKFold(n_splits=k)
            for tgt in TARGETS:
                yv = g[tgt].astype(np.float64).values
                t0 = time.time()
                rf_r = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                rf_r.fit(X[Xtr], yv[Xtr])
                p_r = rf_r.predict(X[Xte])
                oof = np.full(len(g), np.nan)
                for tr, te in gkf.split(X, yv, groups=blocks):
                    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                    m.fit(X[tr], yv[tr])
                    oof[te] = m.predict(X[te])
                ok = ~np.isnan(oof)
                rf_full = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                rf_full.fit(X, yv)
                joblib.dump(rf_full, os.path.join(MODELS, f"{code}_{int(lvl)}_{tgt}.joblib"))
                recs.append(dict(
                    zone=code, stage=STAGE.get(int(lvl), lvl), age_level=int(lvl), target=tgt,
                    n=len(g), n_blocks=nblk, grey=grey,
                    R2_random=r2_score(yv[Xte], p_r),
                    RMSE_random=np.sqrt(mean_squared_error(yv[Xte], p_r)),
                    MAE_random=mean_absolute_error(yv[Xte], p_r),
                    R2_spatial=r2_score(yv[ok], oof[ok]),
                    RMSE_spatial=np.sqrt(mean_squared_error(yv[ok], oof[ok])),
                    MAE_spatial=mean_absolute_error(yv[ok], oof[ok]),
                    Moran_I=morans_i(coords[ok], yv[ok] - oof[ok]),
                ))
                print(f"{code} {STAGE.get(int(lvl), lvl):11s} {tgt:9s} n={len(g):6d} "
                      f"R2r={recs[-1]['R2_random']:.3f} R2s={recs[-1]['R2_spatial']:.3f} "
                      f"I={recs[-1]['Moran_I']:.3f} ({time.time()-t0:.0f}s)")
                pd.DataFrame(recs).to_csv(os.path.join(OUT, "rf_metrics.csv"), index=False)
    print("saved", os.path.join(OUT, "rf_metrics.csv"))


if __name__ == "__main__":
    main()
