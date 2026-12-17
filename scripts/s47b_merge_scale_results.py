# -*- coding: utf-8 -*-
"""S47b — 合并六区尺度检验的分批产物到 `out/scale`。

s47 在单进程里跑完六区会超过后台时限，故按区拆成多批、各写各的目录；
本脚本把各批的 A/B/C/D 表、summary 与混淆矩阵按 zone 顺序拼回一套，
供 s49b 生成 Table S10。只做拼接与排序，不重算任何统计量。
"""
import json
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
DEST = os.path.join(OUT, "scale")

# 批目录按 zone 覆盖：CTZ 在 scale_b1，WTZ 在 scale_b2，MTZ 在 scale_b1b，
# STZ/TZ 在 scale_b2b，PZ 在 scale_b1c
BATCHES = ["scale_b1", "scale_b2", "scale_b1b", "scale_b2b", "scale_b1c"]
ZORDER = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]

TABLES = ["scale_A_resolution_means.csv", "scale_B_stage_assignment.csv",
          "scale_C_within_pixel.csv", "scale_D_stage_contrasts.csv"]


def main():
    os.makedirs(DEST, exist_ok=True)
    seen = {}

    for name in TABLES:
        parts = []
        for b in BATCHES:
            p = os.path.join(OUT, b, name)
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            d = d[~d["zone"].duplicated(keep="last")] if name in (
                "scale_B_stage_assignment.csv",
                "scale_C_within_pixel.csv") else d
            for z in d["zone"].unique():
                seen.setdefault(z, set()).add(b)
            parts.append(d)
        allp = pd.concat(parts, ignore_index=True)
        allp["_z"] = allp["zone"].map({z: i for i, z in enumerate(ZORDER)})
        sort_cols = ["_z"]
        for c in ("var", "stage", "contrast"):
            if c in allp:
                sort_cols.append(c)
        allp = allp.sort_values(sort_cols).drop(columns="_z")
        allp.to_csv(os.path.join(DEST, name), index=False)
        print(f"{name}: {len(allp)} rows, zones "
              f"{sorted(allp['zone'].unique(), key=ZORDER.index)}")

    summ = []
    for b in BATCHES:
        p = os.path.join(OUT, b, "scale_summary.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                summ += json.load(f)
    # 同一 zone 若在多个批里出现（重跑），保留最后一个
    byz = {r["code"]: r for r in summ}
    summ = [byz[z] for z in ZORDER if z in byz]
    with open(os.path.join(DEST, "scale_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    print("summary zones:", [r["code"] for r in summ])

    for b in BATCHES:
        for f in sorted(os.listdir(os.path.join(OUT, b))) if os.path.isdir(
                os.path.join(OUT, b)) else []:
            if f.startswith("confusion_"):
                shutil.copy2(os.path.join(OUT, b, f),
                             os.path.join(DEST, f))

    missing = [z for z in ZORDER if z not in byz]
    print("MISSING:", missing if missing else "none")


if __name__ == "__main__":
    main()
