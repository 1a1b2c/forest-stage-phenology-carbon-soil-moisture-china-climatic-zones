# -*- coding: utf-8 -*-
"""S48 — GMM vs GAM 分布拟合一致性检查（对应旧 Supplementary Table 3，现编为 Table S1i）。

拟合函数原样复用最初的 GMM–GAM 对比脚本（函数定义存于同目录
`legacy_gam_gmm.py`），口径与该检查首次提交时一致；输入为数据快照中的
亚热带像素表（`snapshot_csv("亚热带")`），与主分析链同源。

输出：out/scale/table_S1i_gmm_gam.csv（逐 age_level × 指标）、
      out/scale/table_S1i_gmm_gam_summary.csv（按指标的差异汇总）
运行：需 pygam
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, snapshot_csv  # noqa: E402
from legacy_gam_gmm import fit_gam, fit_gmm  # noqa: E402

CSV = snapshot_csv("亚热带")
OUT = os.path.join(REV_ROOT, "out", "scale")
os.makedirs(OUT, exist_ok=True)
STAGES = ["growing", "greenup", "dormancy"]  # GSL, SOS 偏移, EOS 偏移


def main():

    data = pd.read_csv(CSV, encoding="utf-8-sig")
    rows = []
    for age_level, grp in data.groupby("age_level"):
        for stage in STAGES:
            x = grp[stage].dropna().values
            if x.size < 10:
                continue
            try:
                gm, gw, gs, gaic = fit_gam(x)
                if gm is None:
                    continue
                mm, mw, ms, maic, mbic, _, _ = fit_gmm(x)
            except Exception as e:  # 与源脚本一致：失败即跳过并记录
                print(f"  {age_level}/{stage} 失败: {e}")
                continue
            rows.append(dict(zone="STZ", age_level=int(age_level), metric=stage, n=int(x.size),
                             GAM_weighted_mean=gw, GMM_weighted_mean=mw,
                             mean_diff=abs(gw - mw), mean_diff_pct=abs(gw - mw) / mw * 100,
                             GAM_weighted_sd=gs, GMM_weighted_sd=ms,
                             sd_diff=abs(gs - ms), sd_diff_pct=abs(gs - ms) / ms * 100,
                             GAM_n_components=len(gm), GMM_n_components=len(mm),
                             GAM_AIC=gaic, GMM_AIC=maic, GMM_BIC=mbic))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "table_S1i_gmm_gam.csv"), index=False)

    summ = []
    for metric in STAGES:
        d = df[df.metric == metric]
        summ.append(dict(metric=metric, n_levels=len(d),
                         mean_diff_avg=d.mean_diff.mean(), mean_diff_max=d.mean_diff.max(),
                         mean_diff_pct_avg=d.mean_diff_pct.mean(),
                         sd_diff_avg=d.sd_diff.mean(), sd_diff_max=d.sd_diff.max(),
                         sd_diff_pct_avg=d.sd_diff_pct.mean()))
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, "table_S1i_gmm_gam_summary.csv"), index=False)
    print(s.to_string(index=False))
    print("\nrows:", len(df))


if __name__ == "__main__":
    main()
