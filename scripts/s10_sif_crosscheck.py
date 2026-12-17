# -*- coding: utf-8 -*-
"""S10 — SIF 独立卫星交叉检验（R1-1 / R2-4 §E / R3-7 V1），输出 Table S1e。

审稿人要求用"独立数据源"检验 MCD12Q2 物候，而不是自我验证。本脚本用
8 天合成 SIF（DOY 60–292，CSV 列 `SIF_60`–`SIF_292`）独立提取物候，与
MCD12Q2 的 greenup/dormancy/growing 逐像元比较。

**两个必须先说清楚的数据问题（都不改数值，只做剔除/重命名）**

1. `SIF_220` 在**六个区全部**存在尺度错误：其区中位数为相邻 DOY 的 8.1–12.3 倍
   （如 STZ 38228 vs 邻居 4191）。把该列除以 10 后与邻居的相关性从 ~0.4 升到
   0.71–0.83（STZ），说明是整列乘了约 10 的量纲错误。但比值并非常数
   （CTZ 12.3、PZ 8.1），**不能**假定一个统一缩放因子去"修好"它——那等于
   凭空造数据。处理：**整列剔除**，该 DOY 在序列中留空。
2. STZ 的 CSV 列名写作 `SIF_796`，且恰好排在 `SIF_188` 与 `SIF_204` 之间——
   8 天序列里这个位置只能是 DOY 196。佐证：该列中位数 4282，正好夹在
   SIF_188（4087）与 SIF_204（4251）之间；与各 DOY 的相关性呈以 188–204 为
   顶点的单峰（188:0.70、204:0.63、180:0.63、212:0.65，向两端单调衰减）。
   处理：**视为 DOY 196**，并在敏感性分析中再跑一遍"彻底剔除该列"。

**阈值是尺度不变的**：SOS = 序列最小值 + 0.15 × 振幅 的首次达到，EOS = 末次
达到。因此 SIF 的绝对单位（本数据约为 10²–10⁴ 量级）不影响结果，只要各 DOY
之间尺度一致——这正是剔除 SIF_220 的原因。

输出
----
out/sif/TableS1e_<rule>.csv        逐 zone × stage 的 SIF vs MCD12Q2 对照
out/sif/TableS1e_sens_<rule>.csv   剔除 DOY196 后的敏感性结果
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S10_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "sif")
os.makedirs(OUT, exist_ok=True)

CODES = os.environ.get("S10_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
BAD_DOY = 220          # 整列尺度错误，六区一致
TYPO_DOY = 796         # STZ 独有，实为 DOY 196
FRAC_THR = 0.15        # 振幅阈值（方案给定）
MIN_PTS = 20           # 每像元至少多少个有效 DOY


def sif_matrix(d, drop_typo=False):
    """返回 (DOY 数组, 值矩阵)。按 DOY 排序，剔除 220（及可选的 796）。"""
    num = {}
    for c in d.columns:
        if not c.startswith("SIF_") or c == "SIF_mean":
            continue
        k = int(c.split("_")[1])
        if k == TYPO_DOY:
            k = 196                      # 重命名依据见模块 docstring
        num[k] = c
    typo_present = TYPO_DOY in [int(c.split("_")[1]) for c in d.columns
                                if c.startswith("SIF_") and c != "SIF_mean"]
    doys = sorted(k for k in num if k != BAD_DOY)
    if drop_typo:
        doys = [k for k in doys if not (k == 196 and typo_present)]
    mat = np.column_stack([d[num[k]].values.astype(float) for k in doys])
    return np.array(doys, dtype=float), mat


def sif_phenology(doys, mat):
    """逐像元 SIF 物候。返回 dict of arrays（NaN 表示不可用）。"""
    n, m = mat.shape
    ok = np.isfinite(mat)
    nvalid = ok.sum(axis=1)
    vmin = np.where(ok, mat, np.inf).min(axis=1)
    vmax = np.where(ok, mat, -np.inf).max(axis=1)
    amp = vmax - vmin
    base = np.nanmedian(np.where(ok, mat, np.nan), axis=1)

    thr = vmin + FRAC_THR * amp
    above = ok & (mat >= thr[:, None])
    has = above.any(axis=1)
    sos_i = np.where(has, above.argmax(axis=1), -1)
    # 末次达到：从右往左找第一个 True
    eos_i = np.where(has, m - 1 - above[:, ::-1].argmax(axis=1), -1)

    good = (nvalid >= MIN_PTS) & (amp > 0) & has
    sos = np.full(n, np.nan)
    eos = np.full(n, np.nan)
    pk = np.full(n, np.nan)
    sos[good] = doys[sos_i[good]]
    eos[good] = doys[eos_i[good]]
    peak_i = np.where(ok, mat, -np.inf).argmax(axis=1)
    pk[good] = doys[peak_i[good]]
    return dict(SOS_sif=sos, EOS_sif=eos, GSL_sif=eos - sos,
                peak_sif=pk, amp_sif=amp,
                amp_ratio=amp / np.where(base > 0, base, np.nan),
                sif_ok=good, n_pts=nvalid,
                # 阈值在窗口首/末 DOY 即被跨过 → 该像元的 SOS/EOS 不可分辨，
                # 只是窗口端点，不能当作物候日期用
                sos_at_start=good & (sos <= doys[0]),
                eos_at_end=good & (eos >= doys[-1]))


def corr_bias(a, b):
    """逐像元 r / bias / MAE（只在两者都有效处）。"""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan, int(m.sum())
    x, y = a[m], b[m]
    if x.std() == 0 or y.std() == 0:
        r = np.nan
    else:
        r = float(np.corrcoef(x, y)[0, 1])
    d = x - y
    return r, float(np.median(d)), float(np.mean(np.abs(d))), int(m.sum())


def main():
    rows, sens_rows = [], []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        # 重排索引，使 g.index 直接就是 d 中的位置（过滤后原标签不再稠密，
        # 用 searchsorted 对齐会因为索引无序而出错）
        d = d[d[KEEP]].reset_index(drop=True)
        doys, mat = sif_matrix(d)
        ph = sif_phenology(doys, mat)

        sos_mcd = d["greenup"].values.astype(float) + 80.0
        eos_mcd = d["dormancy"].values.astype(float) + 266.0
        gsl_mcd = d["growing"].values.astype(float)
        mid_mcd = 0.5 * (sos_mcd + eos_mcd)

        # MCD 的 EOS 超出 SIF 窗口（>292）时无法比较，单列比例
        cens = np.isfinite(eos_mcd) & (eos_mcd > doys[-1])
        print(f"\n{code}: n={len(d)} DOY={int(doys[0])}-{int(doys[-1])} "
              f"({len(doys)} 点) SIF 可用={ph['sif_ok'].sum()} "
              f"MCD EOS 超窗={100*cens.mean():.1f}%", flush=True)

        for lv, g in d.groupby("age_level"):
            pos = g.index.values          # reset_index 后即位置
            row = dict(zone=code, stage=STAGE.get(int(lv), lv), age_level=int(lv),
                       n=len(g), n_sif_ok=int(ph["sif_ok"][pos].sum()),
                       pct_eos_beyond_window=float(100 * cens[pos].mean()))
            for tag, a, b in (("SOS", ph["SOS_sif"], sos_mcd),
                              ("EOS", ph["EOS_sif"], eos_mcd),
                              ("GSL", ph["GSL_sif"], gsl_mcd),
                              ("peak", ph["peak_sif"], mid_mcd)):
                r, bias, mae, nn = corr_bias(a[pos], b[pos])
                row[f"{tag}_sif_med"] = float(np.nanmedian(a[pos])) if nn else np.nan
                row[f"{tag}_mcd_med"] = float(np.nanmedian(b[pos]))
                row[f"r_{tag}"] = r
                row[f"bias_{tag}"] = bias
                row[f"MAE_{tag}"] = mae
                row[f"n_{tag}"] = nn
            row["amp_ratio_med"] = float(np.nanmedian(ph["amp_ratio"][pos]))
            row["pct_sos_unresolved"] = float(
                100 * ph["sos_at_start"][pos].mean())
            row["pct_eos_unresolved"] = float(
                100 * ph["eos_at_end"][pos].mean())
            row["grey"] = bool(len(g) < 100 or row["n_sif_ok"] < 100)
            # 只有当 SIF 的两端都真正被解析出来（不是卡在窗口端点）、且
            # MCD 的 EOS 也落在窗口内时，日期比较才有意义。达不到这个条件的
            # 行，r/bias/MAE 一律不可引用——尤其 STZ 的 GSL_sif ≈ 292 − SOS_sif，
            # 它与 MCD GSL 的高秩相关是窗口端点的算术结果，不是物候一致性。
            row["sos_comparable"] = bool(row["pct_sos_unresolved"] < 10.0)
            row["eos_comparable"] = bool(row["pct_eos_beyond_window"] < 10.0
                                         and row["pct_eos_unresolved"] < 10.0)
            row["date_comparable"] = bool(row["sos_comparable"]
                                          and row["eos_comparable"])
            rows.append(row)

        # ---- stage 排序是否一致：SIF 的中位 SOS / GSL 对 MCD 的 Spearman ----
        sub = pd.DataFrame([r for r in rows if r["zone"] == code and not r["grey"]])
        if len(sub) >= 3:
            from scipy.stats import spearmanr
            for tag in ("SOS", "GSL"):
                rho = spearmanr(sub[f"{tag}_sif_med"], sub[f"{tag}_mcd_med"]).correlation
                print(f"   stage 排序 {tag}: Spearman ρ = {rho:+.2f} (n={len(sub)} stage)")

        # ---- 敏感性：连 DOY 196 一起剔除 ----
        doys2, mat2 = sif_matrix(d, drop_typo=True)
        ph2 = sif_phenology(doys2, mat2)
        for lv, g in d.groupby("age_level"):
            pos = g.index.values
            sens_rows.append(dict(
                zone=code, stage=STAGE.get(int(lv), lv), age_level=int(lv),
                SOS_sif_med=float(np.nanmedian(ph2["SOS_sif"][pos])),
                EOS_sif_med=float(np.nanmedian(ph2["EOS_sif"][pos])),
                GSL_sif_med=float(np.nanmedian(ph2["GSL_sif"][pos])),
                peak_sif_med=float(np.nanmedian(ph2["peak_sif"][pos]))))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"TableS1e_{RULE}.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT, f"TableS1e_sens_{RULE}.csv"),
                                   index=False)

    print("\n== 物候中位数（SIF vs MCD12Q2）==")
    cols = ["zone", "stage", "n", "SOS_sif_med", "SOS_mcd_med", "r_SOS",
            "GSL_sif_med", "GSL_mcd_med", "r_GSL", "peak_sif_med", "r_peak",
            "amp_ratio_med"]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
