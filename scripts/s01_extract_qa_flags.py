# -*- coding: utf-8 -*-
"""S01 — re-extract MCD12Q2 Collection 6.1 quality flags for every analysis pixel.

Blocker B1 of the revision plan: the main analysis must be restricted to
Greenup and Dormancy cycles whose QA_Detailed is 0 or 1.  The existing
113-column CSVs carry no QA column, so the flags are re-extracted here from
the 20 A2020 HDF tiles and joined back on the sinusoidal grid.

Why a 5x5 window and not a single pixel: the phenology columns handed to the
statistics are not nearest-pixel samples.  They contain 6-decimal values and
the per-point scatter against the single 463 m pixel is 4.9 d, falling to
1.7 d against a 5x5 (~2.3 km) neighbourhood mean.  That is the signature of a
bilinear resampling onto the 0.027 deg analysis grid, so a 3 km cell has no
single parent pixel.  We therefore report:
    qa_*_pix     QA of the pixel containing the grid point (simple, but optimistic)
    qa_*_max5    worst QA within the 5x5 support (conservative)
    qa_*_frac1_5 share of valid 5x5 pixels with QA <= 1 (primary rule: >= 0.5)

**2026-10-20 correction (LOG S23).**  The first version of this script applied
the Greenup bit-field to *both* the Greenup and the Dormancy slot
(``qa1_raw % 4`` twice), so the pre-committed rule "Greenup QA <= 1 **and**
Dormancy QA <= 1" was never actually tested.  ``QA_Detailed`` is a 14-bit
field, 7 phenophases x 2 bits, LSB first:
    bits 0-1 Greenup | 2-3 MidGreenup | 4-5 Maturity | 6-7 Peak
    bits 8-9 Senescence | 10-11 MidGreendown | 12-13 Dormancy
so Dormancy QA is ``(raw >> 12) & 3``.  Both fields are now read separately.
The cycle actually retained for each point (the one whose Greenup reproduces
the CSV column) now supplies the QA and the EVI2 amplitude; previously cycle 1
was used unconditionally, which is wrong for the 88 points whose CSV dates come
from cycle 2.

``EVI_Amplitude`` (units NBAR-EVI2, scale_factor 1e-4, valid 0-10000) is
extracted as well, because R1-1 / R2-4 need the amplitude distribution by
zone x stage (Table S1c) to test the canopy-bias mechanism.

Outputs: revision/out/qa/qa_<zone>.csv and qa_summary.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (snapshot_csv, DORMANCY_EPOCH, FILL, GREENUP_EPOCH,
                    REV_ROOT, ZONES, ZONE_CODE, pixel_index, read_layer,
                    tile_index)

OUT = os.path.join(REV_ROOT, "out", "qa")
os.makedirs(OUT, exist_ok=True)
WIN = 5
AMP_SCALE = 1e-4          # EVI_Amplitude scale_factor, verified from SDS metadata
DORMANCY_SHIFT = 12       # QA_Detailed bits 12-13


def split_qa(raw):
    """14-bit QA_Detailed -> (greenup QA, dormancy QA) 0..3, NaN where fill."""
    valid = raw != FILL
    r = np.where(valid, raw, 0).astype(np.int32)
    g = np.where(valid, np.bitwise_and(r, 3), np.nan)
    d = np.where(valid, np.bitwise_and(np.right_shift(r, DORMANCY_SHIFT), 3), np.nan)
    return g.astype(np.float32), d.astype(np.float32)


def window_stats(qa):
    """qa: float32 array with NaN for fill. Returns (max, frac_le1)."""
    valid = ~np.isnan(qa)
    good = valid & (qa <= 1)
    frac = ndimage.uniform_filter(good.astype(np.float32), size=WIN,
                                  mode="constant", cval=0.0)
    cnt = ndimage.uniform_filter(valid.astype(np.float32), size=WIN,
                                 mode="constant", cval=0.0)
    frac = np.where(cnt > 0, frac / np.maximum(cnt, 1e-6), np.nan)
    filled = np.where(valid, qa, -1.0)
    mx = ndimage.maximum_filter(filled, size=WIN, mode="constant", cval=-1.0)
    mx = np.where(mx < 0, np.nan, mx)
    return mx, frac


def mean5(a):
    """NaN-aware 5x5 mean of a float32 array."""
    valid = ~np.isnan(a)
    s = ndimage.uniform_filter(np.where(valid, a, 0.0).astype(np.float32),
                               size=WIN, mode="constant", cval=0.0)
    c = ndimage.uniform_filter(valid.astype(np.float32), size=WIN,
                               mode="constant", cval=0.0)
    return np.where(c > 0, s / np.maximum(c, 1e-6), np.nan)


def main():
    frames = []
    for z in ZONES:
        d = pd.read_csv(snapshot_csv(z),
                        usecols=["FID", "lon", "lat", "greenup", "dormancy",
                                 "growing", "age_level"])
        d["zone"] = z
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    hv, x, y, h, v = tile_index(df["lon"].values, df["lat"].values)
    row, col = pixel_index(hv, x, y, h, v)
    df["tile"], df["row"], df["col"] = hv, row, col
    print(f"points={len(df)} tiles={df.tile.nunique()}")

    pieces = []
    for hv_, g in df.groupby("tile"):
        try:
            qa1_raw = read_layer(hv_, "QA_Detailed", 1, fill_to_nan=False)
            qa2_raw = read_layer(hv_, "QA_Detailed", 2, fill_to_nan=False)
            qa_ov = read_layer(hv_, "QA_Overall", 1)
        except Exception as e:  # tile genuinely absent
            print("  skip", hv_, e)
            continue
        qg1, qd1 = split_qa(qa1_raw)
        qg2, qd2 = split_qa(qa2_raw)
        g1 = read_layer(hv_, "Greenup", 1)
        g2 = read_layer(hv_, "Greenup", 2)
        d1 = read_layer(hv_, "Dormancy", 1)
        d2 = read_layer(hv_, "Dormancy", 2)
        a1 = read_layer(hv_, "EVI_Amplitude", 1) * AMP_SCALE
        a2 = read_layer(hv_, "EVI_Amplitude", 2) * AMP_SCALE
        nc = read_layer(hv_, "NumCycles", 1, fill_to_nan=False)

        r = np.clip(g["row"].values, 0, 2399)
        c = np.clip(g["col"].values, 0, 2399)

        # Which cycle reproduced the CSV dates?  Greenup decides (it is the
        # primary column); Dormancy is used only as a cross-check.
        res_g1 = np.abs(g1[r, c] - GREENUP_EPOCH - g["greenup"].values)
        res_g2 = np.abs(g2[r, c] - GREENUP_EPOCH - g["greenup"].values)
        res_d1 = np.abs(d1[r, c] - DORMANCY_EPOCH - g["dormancy"].values)
        res_d2 = np.abs(d2[r, c] - DORMANCY_EPOCH - g["dormancy"].values)
        use2 = np.where(np.isfinite(res_g2),
                        np.where(np.isfinite(res_g1), res_g2 < res_g1, True),
                        False).astype(bool)

        out = pd.DataFrame({
            "zone": g["zone"].values, "FID": g["FID"].values,
            "lon": g["lon"].values, "lat": g["lat"].values,
            "tile": hv_, "row": r, "col": c,
            "greenup": g["greenup"].values, "dormancy": g["dormancy"].values,
            "growing": g["growing"].values, "age_level": g["age_level"].values,
            "num_cycles": nc[r, c],
            "cyc_used": np.where(use2, 2, 1),
        })

        for cycle, qg, qd, amp in ((1, qg1, qd1, a1), (2, qg2, qd2, a2)):
            if cycle == 2 and not use2.any():
                continue  # no point in this tile uses cycle 2
            for tag, qa in (("g", qg), ("d", qd)):
                mx, frac = window_stats(qa)
                out[f"qa_{tag}{cycle}_pix"] = qa[r, c]
                out[f"qa_{tag}{cycle}_max5"] = mx[r, c]
                out[f"qa_{tag}{cycle}_frac1_5"] = frac[r, c]
            out[f"amp{cycle}_pix"] = amp[r, c]
            out[f"amp{cycle}_mean5"] = mean5(amp)[r, c]

        def sel(c1, c2):
            a = out[c1].values
            if c2 in out:
                a = np.where(use2, out[c2].values, a)
            return a

        out["qa_g_pix"] = sel("qa_g1_pix", "qa_g2_pix")
        out["qa_g_max5"] = sel("qa_g1_max5", "qa_g2_max5")
        out["qa_g_frac1_5"] = sel("qa_g1_frac1_5", "qa_g2_frac1_5")
        out["qa_d_pix"] = sel("qa_d1_pix", "qa_d2_pix")
        out["qa_d_max5"] = sel("qa_d1_max5", "qa_d2_max5")
        out["qa_d_frac1_5"] = sel("qa_d1_frac1_5", "qa_d2_frac1_5")
        out["amp_pix"] = sel("amp1_pix", "amp2_pix")
        out["amp_mean5"] = sel("amp1_mean5", "amp2_mean5")

        out["qa_g_raw"] = np.where(use2, qa2_raw[r, c], qa1_raw[r, c])
        out["qa_overall_pix"] = qa_ov[r, c]
        out["res_g1"] = res_g1
        out["res_g2"] = res_g2
        out["res_d1"] = res_d1
        out["res_d2"] = res_d2
        out["mode0_missing"] = np.isnan(g1[r, c])
        out["mode1_missing"] = np.isnan(g2[r, c])
        pieces.append(out)

        okd = np.isfinite(res_d1) & np.isfinite(res_d2)
        agree = int(np.sum(okd & ((res_d2 < res_d1) == use2)))
        print(f"  {hv_} n={len(out)} cyc2_used={int(use2.sum())} "
              f"dormancy_cycle_agrees={agree}/{int(okd.sum())}")

    res = pd.concat(pieces, ignore_index=True)
    res = res.drop(columns=[c for c in res.columns
                            if c.endswith(("1_pix", "2_pix", "1_max5", "2_max5",
                                           "1_frac1_5", "2_frac1_5",
                                           "1_mean5", "2_mean5"))
                            and c.startswith(("qa_", "amp"))])
    for z in ZONES:
        sel_z = res[res.zone == z].drop(columns="zone")
        sel_z.to_csv(os.path.join(OUT, f"qa_{ZONE_CODE[z]}.csv"), index=False)
        print(ZONE_CODE[z], len(sel_z))

    # ------- coverage summary under the candidate rules -------
    res["rule_pix"] = (res.qa_g_pix <= 1) & (res.qa_d_pix <= 1)
    res["rule_max5"] = (res.qa_g_max5 <= 1) & (res.qa_d_max5 <= 1)
    res["rule_frac"] = (res.qa_g_frac1_5 >= 0.5) & (res.qa_d_frac1_5 >= 0.5)
    summ = (res.groupby(["zone", "age_level"])
              .agg(n_all=("FID", "size"), n_pix=("rule_pix", "sum"),
                   n_max5=("rule_max5", "sum"), n_frac=("rule_frac", "sum"))
              .reset_index())
    for c in ["n_pix", "n_max5", "n_frac"]:
        summ[c + "_pct"] = (100 * summ[c] / summ.n_all).round(1)
    summ.to_csv(os.path.join(OUT, "qa_summary.csv"), index=False)
    show = summ.copy()
    show["zone"] = show["zone"].map(ZONE_CODE)
    print(show.to_string(index=False))

    ok = res[res.res_g1.notna()]
    print("\nmode test: |G1-epoch-CSV| median=%.2f  |G2-epoch-CSV| median=%.2f"
          % (ok.res_g1.median(), ok.res_g2.median()))
    print("pixels with mode0 fill:", int(res.mode0_missing.sum()), "/", len(res))
    print("pixels using cycle 2:", int((res.cyc_used == 2).sum()))


if __name__ == "__main__":
    main()
