# -*- coding: utf-8 -*-
"""S361 — stage contrasts adjusted for terrain and stand origin (R3-15).

The main text (Section 2.5) and Text S3 describe three nested models per zone
and metric: stage alone, stage with terrain splines, and stage with terrain
splines plus the within-pixel planted fraction.  The retention rule is
attenuation <= 30 %, unchanged sign, and an adjusted interval that excludes
zero.  The adjusted numbers themselves were never written to `out/`; this
script produces them.

Implementation follows the described method exactly:

* 50 km blocks on the MODIS sinusoidal grid, as in S04;
* OLS with stage dummies (Mature = reference), cubic B-splines of elevation and
  slope (5 basis functions each), sine and cosine of aspect, and p_planted =
  clip((N_P_CN - 2) / 31, 0, 1) with -9999 treated as missing;
* all three models fitted on the same pixels, namely those that carry an origin
  value, a complete terrain vector and a phenological value;
* standard errors clustered on the 50 km blocks;
* the stage contrast is the stage dummy (constant marginal effect at any
  covariate value in an additive model), so no covariate grid is needed for
  the point estimate;
* attenuation follows the wording of Methods/Text S3, "the share of the
  unadjusted contrast removed by adjustment, was at most 30 %", so a negative
  attenuation (adjustment enlarged the contrast) passes that criterion.

Output: out/contrasts/terrain_origin_adjustment.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
OUT = os.path.join(REV_ROOT, "out", "contrasts")
os.makedirs(OUT, exist_ok=True)

ZONES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
VARS = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
REF = 4
BLOCK = 50000.0
MISSING = -9999
ATTEN_MAX = 0.30


def blocks(df):
    _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
    return (np.floor(x / BLOCK).astype(np.int64) * 100003
            + np.floor(y / BLOCK).astype(np.int64))


def fit(y, X, groups):
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return m


def contrast(m, name):
    b = float(m.params[name])
    se = float(m.bse[name])
    return b, b - 1.96 * se, b + 1.96 * se


def main():
    rows = []
    for code in ZONES:
        df = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        df = df[df["keep_frac"]].copy()
        raw = df["N_P_CN"].astype(float).replace(MISSING, np.nan)
        df["p_planted"] = np.clip((raw - 2.0) / 31.0, 0.0, 1.0)
        df.loc[~np.isfinite(raw), "p_planted"] = np.nan
        df["_blk"] = blocks(df)

        for var, name in VARS.items():
            d = df[[var, "age_level", "dem", "slope", "aspect",
                    "p_planted", "_blk"]].dropna()
            d = d[np.isfinite(d["dem"]) & np.isfinite(d["slope"]) & np.isfinite(d["aspect"])]
            if len(d) < 200:
                print(f"{code} {name}: only {len(d)} rows, skipped", flush=True)
                continue
            d["stage"] = pd.Categorical(
                [STAGE[int(v)] for v in d["age_level"]],
                categories=["Mature", "Young", "HalfMature", "NearMature", "Overmature"])
            d["aspect_rad"] = np.deg2rad(d["aspect"])

            y = d[var].values.astype(float)
            f1 = "stage"
            f2 = ("stage + bs(dem, df=5, include_intercept=False)"
                  " + bs(slope, df=5, include_intercept=False)"
                  " + np.sin(aspect_rad) + np.cos(aspect_rad)")
            f3 = f2 + " + p_planted"
            X1 = patsy.dmatrix(f1, d, return_type="dataframe")
            X2 = patsy.dmatrix(f2, d, return_type="dataframe")
            X3 = patsy.dmatrix(f3, d, return_type="dataframe")
            g = d["_blk"].values
            m1, m2, m3 = fit(y, X1, g), fit(y, X2, g), fit(y, X3, g)

            for lvl in (1, 2, 3, 5):
                col = f"stage[T.{STAGE[lvl]}]"
                if col not in X1.columns:
                    continue
                b1, lo1, hi1 = contrast(m1, col)
                b2, lo2, hi2 = contrast(m2, col)
                b3, lo3, hi3 = contrast(m3, col)
                att = (b1 - b3) / b1 if abs(b1) > 1e-9 else np.nan
                retained = bool(att <= ATTEN_MAX and np.sign(b1) == np.sign(b3)
                                and (lo3 > 0 or hi3 < 0))
                rows.append(dict(
                    zone=code, var=name, stage=STAGE[lvl], reference="Mature",
                    n=len(d), n_blocks=int(d["_blk"].nunique()),
                    b_stage=b1, lo_stage=lo1, hi_stage=hi1,
                    b_terrain=b2, lo_terrain=lo2, hi_terrain=hi2,
                    b_full=b3, lo_full=lo3, hi_full=hi3,
                    attenuation=att, retained=retained))
                print(f"{code} {name:4s} {STAGE[lvl]:11s} "
                      f"stage={b1:+6.2f}[{lo1:+6.2f},{hi1:+6.2f}]  "
                      f"full={b3:+6.2f}[{lo3:+6.2f},{hi3:+6.2f}]  "
                      f"att={att:+.2f}  {'KEEP' if retained else 'lose'}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "terrain_origin_adjustment.csv"), index=False)
    print("\nrows:", len(out), "->",
          os.path.join(OUT, "terrain_origin_adjustment.csv"))
    keep = out[out.retained]
    print("retained contrasts: %d" % len(keep))
    print(keep[["zone", "var", "stage", "b_full", "lo_full", "hi_full",
                "attenuation"]].to_string(index=False, float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()
