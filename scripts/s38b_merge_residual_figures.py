# -*- coding: utf-8 -*-
"""S38b — 合并 s38 的分片输出并出 Fig. S24 / Fig. S25。

s38 现在支持按区分片（`S38_ZONES` / `S38_OUT`），每完成一个区就把
`m0m3_metrics_<ZONE>.csv`、`importance_m0m3_<ZONE>.csv`、
`oof_residuals_primary_<ZONE>.npz` 落到 `out/rf_primary/s38_parts/<ZONE>/`。
本脚本把六个分片拼成 s38 原本的合并文件，然后调用 **s38 自己的**
`build_outputs()` 出图，保证分片路径与单进程路径产出一致（不复制图件代码）。

用法：
    python s38b_merge_residual_figures.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s38_residual_models as s38
from common import REV_ROOT

PARTS = os.path.join(REV_ROOT, "out", "rf_primary", "s38_parts")
OUT = os.path.join(REV_ROOT, "out", "rf_primary")
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
RULE = s38.RULE


def main():
    met, imp, oof = [], [], {}
    for code in CODES:
        d = os.path.join(PARTS, code)
        fm = os.path.join(d, f"m0m3_metrics_{code}.csv")
        fi = os.path.join(d, f"importance_m0m3_{code}.csv")
        fo = os.path.join(d, f"oof_residuals_{RULE}_{code}.npz")
        if not (os.path.exists(fm) and os.path.exists(fi) and os.path.exists(fo)):
            print(f"  [缺分片] {code}: "
                  f"metrics={os.path.exists(fm)} imp={os.path.exists(fi)} "
                  f"oof={os.path.exists(fo)}")
            continue
        met.append(pd.read_csv(fm))
        imp.append(pd.read_csv(fi))
        with np.load(fo) as z:
            for k in z.files:
                oof[k] = z[k]
        print(f"  {code}: metrics {len(met[-1])} 行, importance {len(imp[-1])} 行")

    if not met:
        raise SystemExit("没有可合并的分片")
    # 缺区必须硬失败：Fig. S24 的 Moran correlogram 是按区拼的，
    # 少一个区不会报错，只会静默少一条曲线
    if len(met) != len(CODES):
        raise SystemExit(f"分片不全：只有 {len(met)}/{len(CODES)} 区，"
                         f"补齐后重跑（不要用局部合并出图）")

    met = pd.concat(met, ignore_index=True)
    imp = pd.concat(imp, ignore_index=True)
    got = [c for c in CODES if c in set(met.zone)]

    met.to_csv(os.path.join(OUT, "m0m3_metrics.csv"), index=False)
    imp.to_csv(os.path.join(OUT, "importance_m0m3.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"oof_residuals_{RULE}.npz"), **oof)
    print(f"\n合并 {len(got)}/6 区：{got}  (metrics {len(met)} 行)")

    s38.build_outputs(met.to_dict("records"), imp, oof, got)


if __name__ == "__main__":
    main()
