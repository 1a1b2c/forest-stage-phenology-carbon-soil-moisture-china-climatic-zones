# -*- coding: utf-8 -*-
"""S18b — 把 s18 的分区结果合并回 `out/rf_primary/r38_*.csv`（Table S4d）。

为什么需要这一步
----------------
`s18_resampling_test.py` 整轮约 1 小时，会超出单次后台运行时限被杀。
它的 `met` / `imps` / `cmp_rows` 三个列表每次运行都从空开始、逐区整文件覆盖写，
所以**不能**用 `S18_ZONES=WTZ,STZ` 续跑——那样会把已有区冲掉。
做法是：每区单独跑进 `out/rf_primary/s18_parts/<区>/`，最后由本脚本合并。

合并规则：按 (zone, stage, target, rule, variant[, predictor]) 去重，
同一键若出现在多个分片里取最后一次写入的值（`keep="last"`），并打印重复计数，
便于发现"某个区被跑了两次"。

用法
----
    python s18b_merge_resampling_parts.py
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S18_RULE", "primary")
OUT = os.path.join(REV_ROOT, "out", f"rf_{RULE}")
PARTS = os.path.join(OUT, "s18_parts")

FILES = {
    "r38_sensitivity_metrics.csv": ["zone", "stage", "target", "rule", "variant"],
    "r38_sensitivity_importance.csv": ["zone", "stage", "target", "rule",
                                       "variant", "predictor"],
    "r38_top5_compare.csv": ["zone", "stage", "target", "rule", "variant"],
}


def main():
    dirs = sorted(d for d in glob.glob(os.path.join(PARTS, "*")) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"没有分片目录: {PARTS}")
    print("分片目录:", [os.path.basename(d) for d in dirs])
    for fname, keys in FILES.items():
        frames = []
        for d in dirs:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                t = pd.read_csv(p)
                t["_part"] = os.path.basename(d)
                frames.append(t)
        if not frames:
            print(f"  {fname}: 无数据，跳过")
            continue
        a = pd.concat(frames, ignore_index=True)
        n0 = len(a)
        a = a.drop_duplicates(subset=keys, keep="last")
        a = a.sort_values(keys).drop(columns=["_part"])
        a.to_csv(os.path.join(OUT, fname), index=False)
        zones = sorted(a.zone.unique())
        print(f"  {fname}: {n0} 行 -> {len(a)} 行；区 = {zones}")
        if n0 != len(a):
            print(f"    ⚠ 去掉 {n0 - len(a)} 行重复键（同一区被跑过两次）")
    print("\n完成：三个 CSV 已写回", OUT)


if __name__ == "__main__":
    main()
