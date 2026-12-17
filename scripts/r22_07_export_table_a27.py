# -*- coding: utf-8 -*-
"""R2-2 D6 —— 导出归档表 A27：逐区分阶段对比的调整保留率。

口径与 r22_06_synthesis.py 完全一致，不另立新标准：

    material  = att_valid（未调整 |Δ| ≥ 2 d 且 CI 不含 0）
    Gate 2    = stable（衰减 ≤30%、不翻转、调整后 CI 不含 0）
    Gate 3    = D_gate3 的 stable（两条边界带均不翻转 + 扰动 5–95% 区间不含 0）
    双重保留  = Gate 2 且 Gate 3

行：6 区 × 3 metric（18）+ 6 区小计（Metric = All）+ 全表 1 行 = 25 行。

输出
----
out/r2_2/TableA27_stage_contrast_adjustment.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REV_ROOT, "out", "r2_2")
ARCH = OUT
TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
ZONES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
COLS = ["Zone", "Metric", "n material contrasts", "n retained at Gate 2",
        "n retained at both gates", "Retention (%)",
        "Origin-valid pixels", "rho(stage, planted fraction)"]


def main():
    a = pd.read_csv(os.path.join(OUT, "A_joint_primary.csv"))
    g3 = pd.read_csv(os.path.join(OUT, "D_gate3_primary.csv"))
    k3 = g3.set_index(["zone", "target", "age_level"])["stable"]

    a["g3"] = [k3.get((r.zone, r.target, r.age_level), np.nan)
               for r in a.itertuples()]
    a["g3"] = a["g3"].astype(float)
    a["retained"] = (a.att_valid & a.stable).astype(int)
    a["both"] = (a.att_valid & a.stable & (a.g3 == 1)).astype(int)

    rows = []
    for z in ZONES:
        d = a[a.zone == z]
        for t in ["growing", "greenup", "dormancy"]:
            s = d[d.target == t]
            mat = int(s.att_valid.sum())
            if mat == 0:
                continue
            rows.append({
                "Zone": z, "Metric": TAG[t],
                "n material contrasts": mat,
                "n retained at Gate 2": int(s.retained.sum()),
                "n retained at both gates": int(s.both.sum()),
                "Retention (%)": round(100 * s.retained.sum() / mat, 1),
                "Origin-valid pixels": int(s.n.iloc[0]),
                "rho(stage, planted fraction)": round(float(s.rho_stage_planted.iloc[0]), 3),
            })
        mat = int(d.att_valid.sum())
        rows.append({
            "Zone": z, "Metric": "All",
            "n material contrasts": mat,
            "n retained at Gate 2": int(d.retained.sum()),
            "n retained at both gates": int(d.both.sum()),
            "Retention (%)": round(100 * d.retained.sum() / mat, 1),
            "Origin-valid pixels": "",
            "rho(stage, planted fraction)": round(float(d.rho_stage_planted.iloc[0]), 3),
        })

    mat = int(a.att_valid.sum())
    rows.append({
        "Zone": "All zones", "Metric": "All",
        "n material contrasts": mat,
        "n retained at Gate 2": int(a.retained.sum()),
        "n retained at both gates": int(a.both.sum()),
        "Retention (%)": round(100 * a.retained.sum() / mat, 1),
        "Origin-valid pixels": "",
        "rho(stage, planted fraction)": "",
    })

    t = pd.DataFrame(rows)[COLS]
    path = os.path.join(ARCH, "TableA27_stage_contrast_adjustment.csv")
    t.to_csv(path, index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    print(f"\nwrote {path}  ({len(t)} rows)")


if __name__ == "__main__":
    main()
