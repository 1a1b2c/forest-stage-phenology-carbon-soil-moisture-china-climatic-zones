# -*- coding: utf-8 -*-
"""S29 — Table S2b：−9999 缺测与随机森林样本损失（R2-9）。

列：zone × predictor 的 −9999 格数；每区"="任一预测因子缺失"的行数、比例；
以及 RF 实际可用 n（= QA 主口径保留 ∩ 12 个预测因子都有效 ∩ 目标变量有效）。

为什么必须回到原始 CSV
----------------------
`s02_prepare_frames.py` 已经把 −9999 / −999.9 换成 NaN，pkl 里数不出"原来是 −9999
的有多少"。所以逐变量的缺失计数读 `DATA_SNAPSHOT` 的原始 CSV；
"删除后 n"则在 pkl 上算（那里已经是 QA 门控后的样本）。

口径
----
* **n_raw**：CSV 原始行数（未做任何筛选）。
* **n_qa**：通过 `keep_frac` 的行数。
* **n_rf**：在 n_qa 上再要求 12 个预测因子与目标变量全部非缺——
  与 s03 / s18 的 `dropna(subset=preds+[tgt])` 完全一致。
* **n_rf_gsl** 给 GSL 目标，另外两个目标（SOS/EOS）的缺失只来自物候列，
  不来自环境变量，所以只报 GSL 一列 + 三者并集。

输出：out/tables/TableS2b_missing_and_rf_n.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, ZONES, ZONE_CODE, snapshot_csv

OUT = os.path.join(REV_ROOT, "out", "tables")
PREP = os.path.join(REV_ROOT, "out", "prep")
os.makedirs(OUT, exist_ok=True)

PRED = ["pre_mean", "Tem_mean", "CO2_mean", "SSR", "VPD", "SC_PDSI", "EDDI",
        "aspect", "dem", "slope", "lon", "lat"]
TARGETS = ["growing", "greenup", "dormancy"]
SENT = (-9999, -999.9)


def main():
    var_rows, zone_rows = [], []
    for z in ZONES:
        code = ZONE_CODE[z]
        raw = pd.read_csv(snapshot_csv(z), low_memory=False)
        n_raw = len(raw)
        miss = {}
        for c in PRED:
            if c not in raw.columns:
                miss[c] = np.nan
                continue
            miss[c] = int(raw[c].isin(SENT).sum())
            var_rows.append(dict(zone=code, variable=c, n_raw=n_raw,
                                 n_sentinel=miss[c],
                                 pct=round(100 * miss[c] / n_raw, 2)))
        any_miss = np.zeros(n_raw, dtype=bool)
        for c in PRED:
            if c in raw.columns:
                any_miss |= raw[c].isin(SENT).values
        n_any = int(any_miss.sum())

        p = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        n_qa = int(p.keep_frac.sum())
        q = p[p.keep_frac]
        ok_pred = q[PRED].notna().all(axis=1)
        n_rf = {t: int((ok_pred & q[t].notna()).sum()) for t in TARGETS}
        zone_rows.append(dict(
            zone=code, n_raw=n_raw, n_sentinel_any=n_any,
            pct_sentinel_any=round(100 * n_any / n_raw, 2),
            n_qa=n_qa, n_qa_pct=round(100 * n_qa / n_raw, 2),
            n_rf_gsl=n_rf["growing"], n_rf_sos=n_rf["greenup"],
            n_rf_eos=n_rf["dormancy"],
            n_dropped_pred=int(n_qa - int(ok_pred.sum())),
            pct_dropped_pred=round(100 * (n_qa - int(ok_pred.sum())) / n_qa, 2),
            n_rf_all=min(n_rf.values())))
        print(f"{code}: raw={n_raw} sentinel_any={n_any} qa={n_qa} "
              f"rf_gsl={n_rf['growing']} dropped_pred={zone_rows[-1]['n_dropped_pred']}",
              flush=True)

    pd.DataFrame(var_rows).to_csv(
        os.path.join(OUT, "TableS2b_missing_by_variable.csv"), index=False)
    t = pd.DataFrame(zone_rows)
    t.to_csv(os.path.join(OUT, "TableS2b_missing_and_rf_n.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n=== 变量级 −9999 最多的 10 个 ===")
    v = pd.DataFrame(var_rows)
    print(v.sort_values("n_sentinel", ascending=False).head(10)
          .to_string(index=False))
    print("\n=== 区级 ===")
    print(t.to_string(index=False))
    print("\n总 n_raw =", int(t.n_raw.sum()), " 总 n_qa =", int(t.n_qa.sum()),
          " 总 n_rf_gsl =", int(t.n_rf_gsl.sum()))


if __name__ == "__main__":
    main()
