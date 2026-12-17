# -*- coding: utf-8 -*-
"""S36 — Table S4b：overmature 定义（龄级阈值）的稳健性 B / C 两项检验（R3-2）。

方案 §R3-2 给了三项检验（A/B/C）。本地数据能支持的是 B、C 两项：

  * **B（分位重划分）**——按 Table S1 的**区内面积占比**取 age 的分位数切点，
    重新划分五个阶段。切点由占比决定，不是人为阈值；若结论依赖阈值，
    这一套应当给出不同的 stage 排序。
  * **C（阈值 ±20 %）**——把 Table S1 的四个切点分别乘以 0.8 / 1.2，
    其余流程不变。

  * **A（林型内重复）**——**不做**。本地 MCD12Q1 导出只覆盖 9–38 % 的分析点，
    且 52°N 以北全为 0（见 s25 docstring / LOG R2-2）。在这样的子集上做
    "林型内重复"，得到的差异只是导出范围的函数，不能作为稳健性证据。
    Table S4b 必须如实写明这一项缺失及原因，而不是拿部分覆盖冒充全量。

方法：与 s04 完全相同的 50 km 块内 stage 中位数差 + 块 bootstrap（B = 1000）。
`age` 是 3 km 像元的**平均林龄**，不是 30 m 原值；B/C 两套重划分都作用在这个
平均林龄上，所以它们检验的是"分类边界"的敏感性，不是"30 m→3 km 聚合"的敏感性。

输出：
  out/contrasts/s4b_stage_contrasts.csv   variant × zone × var × contrast
  out/tables/TableS4b_robustness.csv      与 base 的对照摘要（正文表）
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index

PREP = os.path.join(REV_ROOT, "out", "prep")
CON = os.path.join(REV_ROOT, "out", "contrasts")
TAB = os.path.join(REV_ROOT, "out", "tables")
os.makedirs(CON, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
VARS = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
CODES = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
BLOCK = 50000.0
MIN_N = 5
B = 1000
SEED = 20261020

# Table S1：区内四个切点（young/half、half/near、near/mature、mature/over）
CUT = {
    "CTZ": [26, 51, 81, 121],
    "MTZ": [21, 46, 71, 101],
    "WTZ": [16, 36, 56, 86],
    "STZ": [11, 26, 46, 71],
    "TZ":  [6, 16, 31, 51],
    "PZ":  [21, 41, 71, 101],
}
# Table S1：区内各 stage 的面积占比（%），用于 B 的分位切点。
# 2026-10-22（LOG S60）：原来在这里硬编码的一组数经核对是 3 km 分析样本（质检前）
# 的像元占比，不是面积占比（STZ 行与实际数据差 4.6 pp）。现改读 s53 在 30 m 林龄
# 图上算出的、按 cos(lat) 加权的面积占比，与 Table S1 现印的数字同源。
SHARE_CSV = os.path.join(TAB, "TableS1_30m_stage_share.csv")


def area_pct():
    if not os.path.exists(SHARE_CSV):
        raise SystemExit("缺少 %s：先运行 s53_30m_stage_share.py" % SHARE_CSV)
    d = pd.read_csv(SHARE_CSV).set_index("zone")
    cols = [f"pct_area_{s}" for s in ("Young", "HalfMature", "NearMature",
                                      "Mature", "Overmature")]
    out = {z: [float(d.loc[z, c]) for c in cols] for z in CUT}
    for z, v in out.items():
        assert abs(sum(v) - 100.0) < 1e-6, (z, v)
    return out


AREA_PCT = area_pct()


def classify(age, cuts):
    a = np.asarray(age, dtype=float)
    lvl = np.ones_like(a, dtype=np.int64)
    for c in cuts:
        lvl += (a >= c).astype(np.int64)
    return lvl


def boot_ci(vals, rng, b=B):
    if len(vals) < 3:
        return np.nan, np.nan
    idx = rng.randint(0, len(vals), size=(b, len(vals)))
    med = np.median(vals[idx], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def run(df, code, variant, rng):
    """与 s04 相同：块内 stage 中位数差 + 块 bootstrap。"""
    _, x, y, _, _ = tile_index(df["lon"].values, df["lat"].values)
    df = df.copy()
    df["_blk"] = (np.floor(x / BLOCK).astype(np.int64) * 100003
                  + np.floor(y / BLOCK).astype(np.int64))
    recs = []
    for var, name in VARS.items():
        d = df[["age_level", "_blk", var]].dropna()
        if not len(d):
            continue
        counts = d.groupby(["_blk", "age_level"]).size().unstack(fill_value=0)
        for ref in (1, 4):
            if ref not in counts.columns:
                continue
            for lvl in sorted(d.age_level.unique()):
                if lvl == ref or lvl not in counts.columns:
                    continue
                ok = counts.index[(counts[ref] >= MIN_N) & (counts[lvl] >= MIN_N)]
                if len(ok) < 3:
                    continue
                med = (d[d._blk.isin(ok)]
                       .groupby(["_blk", "age_level"])[var].median().unstack())
                vals = (med[lvl] - med[ref]).dropna().values.astype(float)
                if len(vals) < 3:
                    continue
                lo, hi = boot_ci(vals, rng)
                recs.append(dict(
                    variant=variant, zone=code, var=name,
                    reference=STAGE[ref], stage=STAGE[lvl],
                    n_ref=int((df.age_level == ref).sum()),
                    n_stage=int((df.age_level == lvl).sum()),
                    n_blocks=len(vals), diff_median=float(np.median(vals)),
                    ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0)))
    return recs


def main():
    rng = np.random.RandomState(SEED)
    out = []
    for code in CODES:
        p = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
        p = p[p.keep_frac].copy()
        base = p.copy()
        base["age_level"] = p["age_level"].astype(int)
        out += run(base, code, "base", rng)

        # ---- C：阈值 × 0.8 / 1.2 ----
        for tag, f in (("C_x0.8", 0.8), ("C_x1.2", 1.2)):
            q = p.copy()
            q["age_level"] = classify(q["age"], [c * f for c in CUT[code]])
            out += run(q, code, tag, rng)

        # ---- B：按面积占比的分位切点 ----
        cum = np.cumsum(AREA_PCT[code])[:-1] / 100.0
        cuts = [float(p["age"].quantile(c)) for c in cum]
        q = p.copy()
        q["age_level"] = classify(q["age"], cuts)
        out += run(q, code, "B_quantile", rng)
        print(f"{code}: base cut={CUT[code]}  B cut="
              f"{[round(c, 1) for c in cuts]}  "
              f"B 各 stage n={np.bincount(q.age_level, minlength=6)[1:].tolist()}",
              flush=True)

    r = pd.DataFrame(out)
    r.to_csv(os.path.join(CON, "s4b_stage_contrasts.csv"), index=False)

    # ---- 与 base 对照 ----
    key = ["zone", "var", "reference", "stage"]
    b = r[r.variant == "base"].set_index(key)
    rows = []
    for v in ("C_x0.8", "C_x1.2", "B_quantile"):
        a = r[r.variant == v].set_index(key)
        j = b.join(a, how="outer", lsuffix="_base", rsuffix="_alt")
        for k, row in j.iterrows():
            if not np.isfinite(row.get("diff_median_base", np.nan)) or \
               not np.isfinite(row.get("diff_median_alt", np.nan)):
                continue
            rows.append(dict(
                variant=v, zone=k[0], var=k[1], reference=k[2], stage=k[3],
                base_diff=row.diff_median_base, base_sig=row.significant_base,
                alt_diff=row.diff_median_alt, alt_sig=row.significant_alt,
                sign_same=bool(np.sign(row.diff_median_base) ==
                               np.sign(row.diff_median_alt)),
                sig_same=bool(row.significant_base == row.significant_alt),
                delta=row.diff_median_alt - row.diff_median_base))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "TableS4b_robustness.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== 与 base 的一致性 ===")
    print(t.groupby("variant")[["sign_same", "sig_same"]]
          .mean().round(3).to_string())
    print("\n=== overmature − mature 的 GSL（正文关键对比）===")
    w = t[(t.reference == "Mature") & (t.stage == "Overmature") & (t["var"] == "GSL")]
    print(w[["variant", "zone", "base_diff", "alt_diff", "delta",
             "sign_same", "sig_same"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\n=== 各项检验的一致性 ===")
    for v, g in t.groupby("variant"):
        print(f"{v}: 符号一致 {int(g.sign_same.sum())}/{len(g)} "
              f"({100*g.sign_same.mean():.1f}%)；显著性判定一致 "
              f"{int(g.sig_same.sum())}/{len(g)} ({100*g.sig_same.mean():.1f}%)；"
              f"|Δ| 中位 {g.delta.abs().median():.2f} d，最大 {g.delta.abs().max():.2f} d")


if __name__ == "__main__":
    main()
