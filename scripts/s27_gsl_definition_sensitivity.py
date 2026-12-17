# -*- coding: utf-8 -*-
"""S27 — Table S1d：三套振幅定义（15 % / 50 % / 90 %）下的 stage 对比。

做法与 s04 完全一致（50 km 块内取 stage 中位数、块间中位数差、块 bootstrap
B = 1000 给 95 % 区间），只是把变量换成 `gsl_15 / gsl_50 / gsl_90`。

两套样本，分开报
----------------
* **own**：每个定义只用它自己的 QA 门控（与 s02 同一规则：两个相位的
  5×5 支持各需 ≥50 % 的像元 QA ≤ 1）。这是"产品原生口径"。
* **common**：三个定义都通过门控、且通过主分析 `keep_frac` 的**同一批点**。
  这一套把"样本组成变化"从"阈值变化"里剥出来——若三套定义在 common 样本上
  仍然同号，说明差异来自切点而不是样本。

判定（方案 R2-4 C）
-------------------
* 三套定义 Δ 的**符号是否一致**；
* |Δ| 与产品 RMSD 10.7 d 对照：<10.7 记 within_uncertainty，
  10.7–15 记 borderline，>15 才作实质解释。

输出：out/contrasts/gsl_def_contrasts.csv
      out/contrasts/gsl_def_stage_means.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

QA_DIR = os.path.join(REV_ROOT, "out", "qa")
PREP = os.path.join(REV_ROOT, "out", "prep")
OUT = os.path.join(REV_ROOT, "out", "contrasts")
os.makedirs(OUT, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
DEFS = ["15", "50", "90"]
BLOCK = 50000.0
MIN_N = 5
B = 1000
SEED = 20261020
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]


def boot_ci(vals, rng, b=B):
    if len(vals) < 3:
        return np.nan, np.nan
    idx = rng.randint(0, len(vals), size=(b, len(vals)))
    med = np.median(vals[idx], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def verdict(v):
    a = abs(v)
    return ("within_uncertainty" if a < 10.7 else
            "borderline" if a <= 15 else "interpretable")


def main():
    rng = np.random.RandomState(SEED)
    recs, means = [], []
    for code in CODES:
        p = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        p = p[["FID", "lat", "lon", "age_level", "keep_frac"]]
        g = pd.read_csv(os.path.join(QA_DIR, f"gsl_def_{code}.csv"))
        m = p.merge(g, on="FID", how="inner", validate="one_to_one")
        m["common"] = (m.keep_frac & m.keep15 & m.keep50 & m.keep90)
        _, x, y, _, _ = tile_index(m["lon"].values, m["lat"].values)
        m["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                     + np.floor(y / BLOCK).astype(np.int64))
        print(f"{code}: n={len(m)} common={int(m.common.sum())}", flush=True)

        for sample in ("own", "common"):
            for tag in DEFS:
                col = f"gsl_{tag}"
                sel = m[m.common] if sample == "common" else m[m[f"keep{tag}"]]
                sel = sel[["age_level", "_blk", col]].dropna()
                if not len(sel):
                    continue
                for lvl, gg in sel.groupby("age_level"):
                    means.append(dict(zone=code, sample=sample, definition=tag,
                                      stage=STAGE[int(lvl)], n=len(gg),
                                      mean_gsl=float(gg[col].mean()),
                                      median_gsl=float(gg[col].median())))
                counts = sel.groupby(["_blk", "age_level"]).size().unstack(fill_value=0)
                for ref in (4, 1):
                    for lvl in sorted(sel.age_level.unique()):
                        if lvl == ref:
                            continue
                        if ref not in counts.columns or lvl not in counts.columns:
                            continue
                        ok = counts.index[(counts[ref] >= MIN_N) &
                                          (counts[lvl] >= MIN_N)]
                        if len(ok) < 3:
                            continue
                        med = (sel[sel._blk.isin(ok)]
                               .groupby(["_blk", "age_level"])[col]
                               .median().unstack())
                        vals = (med[lvl] - med[ref]).dropna().values.astype(float)
                        if len(vals) < 3:
                            continue
                        lo, hi = boot_ci(vals, rng)
                        d = float(np.median(vals))
                        recs.append(dict(
                            zone=code, sample=sample, definition=tag,
                            reference=STAGE[ref], stage=STAGE[int(lvl)],
                            n_ref=int((sel.age_level == ref).sum()),
                            n_stage=int((sel.age_level == lvl).sum()),
                            n_blocks=len(vals), diff_median=d,
                            ci_lo=lo, ci_hi=hi,
                            significant=bool(lo > 0 or hi < 0),
                            uncertainty=verdict(d)))
    c = pd.DataFrame(recs)
    c.to_csv(os.path.join(OUT, "gsl_def_contrasts.csv"), index=False)
    pd.DataFrame(means).to_csv(os.path.join(OUT, "gsl_def_stage_means.csv"),
                               index=False)

    pd.set_option("display.width", 220)
    print("\n=== overmature − mature 的 GSL 在三种定义下 ===")
    w = c[(c.reference == "Mature") & (c.stage == "Overmature")]
    piv = w.pivot_table(index=["sample", "zone"], columns="definition",
                        values=["diff_median", "ci_lo", "ci_hi"])
    print(piv.round(2).to_string())

    print("\n=== 符号一致性 ===")
    for sample in ("own", "common"):
        s = w[w["sample"] == sample]
        if not len(s):
            continue
        p2 = s.pivot_table(index="zone", columns="definition", values="diff_median")
        if set(DEFS) <= set(p2.columns):
            same = (np.sign(p2["15"]) == np.sign(p2["50"])) & \
                   (np.sign(p2["15"]) == np.sign(p2["90"]))
            print(f"{sample}: 三定义同号 {int(same.sum())}/{len(p2)}"
                  f"；不同号的区 {list(p2.index[~same])}")

    print("\n=== 全部对比（overmature−mature / 其余）按定义看显著性与不确定性 ===")
    print(c.groupby(["sample", "definition", "uncertainty"]).size()
          .unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
