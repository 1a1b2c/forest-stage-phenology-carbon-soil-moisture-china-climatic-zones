# -*- coding: utf-8 -*-
"""S04 — stage contrasts estimated inside 50 km blocks (revision plan B3).

The reviewer's objection (R2-2, R2-5) is that stage groups are different pixels
sampled from different climates, so a raw group-mean difference confounds stage
with environment.  We therefore:

  1. split the study area into 50 km blocks on the MODIS sinusoidal grid;
  2. inside each block compute the stage median of every phenological metric;
  3. take the block-level difference (stage - reference) and report its median
     across blocks, together with a Hodges-Lehmann shift;
  4. bootstrap blocks (B = 1000) for the 95 % interval.

Only blocks in which both stages have >= MIN_N points enter a contrast.

Outputs: out/contrasts/<rule>_stage_contrasts.csv, <rule>_stage_n.csv
Usage:   python s04_stage_contrasts.py [primary|strict]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

RULE = sys.argv[1] if len(sys.argv) > 1 else "primary"
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
PREP = os.environ.get("S04_PREP", os.path.join(REV_ROOT, "out", "prep"))
OUT = os.environ.get("S04_OUT", os.path.join(REV_ROOT, "out", "contrasts"))
os.makedirs(OUT, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
VARS = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
BLOCK = 50000.0
MIN_N = 5          # points per stage per block
B = 1000
SEED = 20261020


def hl_shift(a, b, cap=400):
    """Hodges-Lehmann shift = median of all pairwise differences b - a."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) > cap:
        a = np.random.RandomState(0).choice(a, cap, replace=False)
    if len(b) > cap:
        b = np.random.RandomState(1).choice(b, cap, replace=False)
    d = (b[:, None] - a[None, :]).ravel()
    return float(np.median(d))


def boot_ci(vals, rng, B=B):
    if len(vals) < 3:
        return np.nan, np.nan
    idx = rng.randint(0, len(vals), size=(B, len(vals)))
    med = np.median(vals[idx], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def main():
    rng = np.random.RandomState(SEED)
    recs, nrecs = [], []
    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        df = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        df = df[df[KEEP]].copy()
        _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
        df["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                      + np.floor(y / BLOCK).astype(np.int64))
        for lvl, g in df.groupby("age_level"):
            nrecs.append(dict(zone=code, stage=STAGE[int(lvl)], age_level=int(lvl), n=len(g),
                              grey=len(g) < 100))
        for var, name in VARS.items():
            d = df[["age_level", "_blk", var]].dropna()
            if not len(d):
                continue
            grp = {lvl: g for lvl, g in d.groupby("age_level")}
            counts = d.groupby(["_blk", "age_level"]).size().unstack(fill_value=0)
            for ref in (1, 4):
                if ref not in grp:
                    continue
                for lvl in sorted(grp):
                    if lvl == ref or lvl not in counts.columns or ref not in counts.columns:
                        continue
                    ok_blk = counts.index[(counts[ref] >= MIN_N) & (counts[lvl] >= MIN_N)]
                    if len(ok_blk) < 3:
                        continue
                    med = (d[d._blk.isin(ok_blk)]
                           .groupby(["_blk", "age_level"])[var].median().unstack())
                    vals = (med[lvl] - med[ref]).dropna().values.astype(float)
                    if len(vals) < 3:
                        continue
                    a, b = grp[ref], grp[lvl]
                    lo, hi = boot_ci(vals, rng)
                    hl = []
                    for blk in ok_blk:
                        za = a.loc[a._blk == blk, var].values
                        zb = b.loc[b._blk == blk, var].values
                        if len(za) and len(zb):
                            hl.append(hl_shift(za, zb))
                    hl_all = float(np.median(hl)) if hl else np.nan
                    recs.append(dict(
                        zone=code, var=name, reference=STAGE[ref], stage=STAGE[int(lvl)],
                        n_ref=len(a), n_stage=len(b), n_blocks=len(vals),
                        diff_median=float(np.median(vals)), ci_lo=lo, ci_hi=hi,
                        hl_shift=hl_all,
                        n_ref_grey=len(a) < 100, n_stage_grey=len(b) < 100))
                    print(f"{code} {name:4s} {STAGE[int(lvl)]:11s} vs {STAGE[ref]:11s} "
                          f"blocks={len(vals):4d} d={recs[-1]['diff_median']:+6.2f} "
                          f"[{lo:+.2f},{hi:+.2f}] HL={hl_all:+.2f}")
                    pd.DataFrame(recs).to_csv(
                        os.path.join(OUT, f"{RULE}_stage_contrasts.csv"), index=False)
    pd.DataFrame(nrecs).to_csv(os.path.join(OUT, f"{RULE}_stage_n.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main()
