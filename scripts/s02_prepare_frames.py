# -*- coding: utf-8 -*-
"""S02 — build the analysis-ready frames with the B1 quality filter attached.

Rules (pre-committed in the revision plan, appendix G.1 B1):
  primary   keep_frac : both Greenup and Dormancy cycles pass when >= 50 % of the
                        valid 5x5 MODIS support has QA_Detailed <= 1
  strict    keep_max5 : every valid pixel in the 5x5 support has QA_Detailed <= 1
  Neither rule back-fills with QA == 2.  Points with no valid support (QA NaN)
  are dropped from both rules - their cycle cannot be quality-checked.

Sentinels -9999 / -999.9 become NaN here, as in the original scripts.

Output: revision/out/prep/<ZONE_CODE>.pkl (full 110 columns + qa_* + flags)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, ZONES, ZONE_CODE, snapshot_csv

QA_DIR = os.path.join(REV_ROOT, "out", "qa")
OUT = os.path.join(REV_ROOT, "out", "prep")
os.makedirs(OUT, exist_ok=True)

QA_COLS = ["FID", "qa_g_pix", "qa_g_max5", "qa_g_frac1_5",
           "qa_d_pix", "qa_d_max5", "qa_d_frac1_5",
           "qa_g_raw", "qa_overall_pix", "num_cycles",
           # added 2026-10-20 (LOG S23): EVI2 amplitude of the retained cycle
           # and which cycle that was, for Table S1c
           "amp_pix", "amp_mean5", "cyc_used"]


def main():
    rows = []
    for z in ZONES:
        code = ZONE_CODE[z]
        d = pd.read_csv(snapshot_csv(z), low_memory=False)
        q = pd.read_csv(os.path.join(QA_DIR, f"qa_{code}.csv"), usecols=QA_COLS)
        assert q.FID.is_unique, code
        m = d.merge(q, on="FID", how="left", validate="one_to_one")
        m.replace([-9999, -999.9], np.nan, inplace=True)
        m["keep_frac"] = (m.qa_g_frac1_5 >= 0.5) & (m.qa_d_frac1_5 >= 0.5)
        m["keep_max5"] = (m.qa_g_max5 <= 1) & (m.qa_d_max5 <= 1)
        m["zone"] = code
        m.to_pickle(os.path.join(OUT, f"{code}.pkl"))
        rows.append(dict(zone=code, n_all=len(m),
                         n_frac=int(m.keep_frac.sum()), n_max5=int(m.keep_max5.sum()),
                         qa_missing=int(m.qa_g_pix.isna().sum())))
        print(code, rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "prep_counts.csv"), index=False)


if __name__ == "__main__":
    main()
