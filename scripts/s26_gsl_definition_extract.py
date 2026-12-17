# -*- coding: utf-8 -*-
"""S26 — 提取 50 % / 90 % 振幅定义下的物候日期（Table S1d 的输入）。

R2-4 D2 的问题是：GSL 完全取决于"MCD12Q2 在振幅的哪个百分比上切点"。
主分析用的是 Greenup / Dormancy（15 % 振幅）。MCD12Q2 在同一 HDF 里还给了
另外两个切点，可以直接读出来，不需要重做时间序列：

| 定义 | SOS 相位 | EOS 相位 | QA_Detailed 位域 |
|---|---|---|---|
| GSL15（主分析） | Greenup | Dormancy | 0–1 / 12–13 |
| GSL50 | MidGreenup | MidGreendown | 2–3 / 10–11 |
| GSL90 | Maturity | Senescence | 4–5 / 8–9 |

日期换算：所有相位层都是"距 1970-01-01 的天数"，与 s01 用的两个 epoch
（Greenup 18341、Dormancy 18527）一致，统一换成 DOY：
    DOY = raw − 18261     （greenup: raw−18341+80；dormancy: raw−18527+266）
GSL = DOY(EOS 相位) − DOY(SOS 相位)，与 CSV 的 `growing` 同口径。

QA 规则与 s02 完全一致：**该定义两个相位的 5×5 支持里各需 ≥50 % 的有效像元
QA ≤ 1**（`frac1_5 ≥ 0.5`）。三套定义因此是各自门控后的样本，
不是"同一批点换算法"——这点必须写进表注。

输出：`out/qa/gsl_def_<CODE>.csv`
      列 FID, doy_gre/dor (GSL15), doy_mgu/mgd (GSL50), doy_mat/sen (GSL90),
         qa_*/fr_* 同前缀, keep15/keep50/keep90
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FILL, REV_ROOT, read_layer

QA_DIR = os.path.join(REV_ROOT, "out", "qa")
WIN = 5
DOY_OFFSET = 18261          # 距 1970-01-01 的天数 -> DOY（见 docstring）

# 短名 -> (层级名, QA 右移位数)
PHASE = {
    "gre": ("Greenup", 0),
    "mgu": ("MidGreenup", 2),
    "mat": ("Maturity", 4),
    "sen": ("Senescence", 8),
    "mgd": ("MidGreendown", 10),
    "dor": ("Dormancy", 12),
}
DEFS = {"15": ("gre", "dor"), "50": ("mgu", "mgd"), "90": ("mat", "sen")}


def phase_qa(raw, shift):
    valid = raw != FILL
    r = np.where(valid, raw, 0).astype(np.int32)
    q = np.where(valid, np.bitwise_and(np.right_shift(r, shift), 3), np.nan)
    return q.astype(np.float32)


def frac1_5(qa):
    """5x5 支持里 QA<=1 的有效像元占比（与 s01.window_stats 同一实现）。"""
    valid = ~np.isnan(qa)
    good = valid & (qa <= 1)
    f = ndimage.uniform_filter(good.astype(np.float32), size=WIN,
                               mode="constant", cval=0.0)
    c = ndimage.uniform_filter(valid.astype(np.float32), size=WIN,
                               mode="constant", cval=0.0)
    return np.where(c > 0, f / np.maximum(c, 1e-6), np.nan)


def main():
    for code in ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]:
        d = pd.read_csv(os.path.join(QA_DIR, f"qa_{code}.csv"),
                        usecols=["FID", "tile", "row", "col", "cyc_used"])
        pieces = []
        for hv, g in d.groupby("tile"):
            try:
                date1 = {k: read_layer(hv, ln, 1) for k, (ln, _) in PHASE.items()}
                date2 = {k: read_layer(hv, ln, 2) for k, (ln, _) in PHASE.items()}
                qa1 = read_layer(hv, "QA_Detailed", 1, fill_to_nan=False)
                qa2 = read_layer(hv, "QA_Detailed", 2, fill_to_nan=False)
            except Exception as e:
                print("  skip", hv, e, flush=True)
                continue
            r = np.clip(g["row"].values, 0, 2399)
            c = np.clip(g["col"].values, 0, 2399)
            use2 = (g["cyc_used"].values == 2)

            out = {"FID": g.FID.values}
            for k, (ln, shift) in PHASE.items():
                raw = np.where(use2, date2[k][r, c], date1[k][r, c])
                out[f"doy_{k}"] = np.where(np.isfinite(raw),
                                           raw - DOY_OFFSET, np.nan)
                qq1, qq2 = phase_qa(qa1, shift), phase_qa(qa2, shift)
                out[f"qa_{k}"] = np.where(use2, qq2[r, c], qq1[r, c])
                f1, f2 = frac1_5(qq1), frac1_5(qq2)
                out[f"fr_{k}"] = np.where(use2, f2[r, c], f1[r, c])
            o = pd.DataFrame(out)
            for tag, (a, b) in DEFS.items():
                o[f"gsl_{tag}"] = o[f"doy_{b}"] - o[f"doy_{a}"]
                o[f"keep{tag}"] = ((o[f"fr_{a}"] >= 0.5) &
                                   (o[f"fr_{b}"] >= 0.5) &
                                   o[f"gsl_{tag}"].notna())
            pieces.append(o)
            print(f"  {hv} n={len(g)} cyc2={int(use2.sum())}", flush=True)
        t = pd.concat(pieces, ignore_index=True)
        t.to_csv(os.path.join(QA_DIR, f"gsl_def_{code}.csv"), index=False)
        print(code, len(t),
              {k: int(t[f"keep{k}"].sum()) for k in DEFS}, flush=True)


if __name__ == "__main__":
    main()
