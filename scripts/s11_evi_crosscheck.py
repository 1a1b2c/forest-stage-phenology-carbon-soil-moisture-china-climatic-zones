# -*- coding: utf-8 -*-
"""S11 —— MOD13A3 EVI 第二交叉检验（W3 / R1-1 / R2-4），输出 Table S1g。

为什么要补这一条
----------------
S10 的 SIF 交叉检验有一个绕不过去的缺陷：SIF 只有 DOY 60–292 的 8 天合成，
而 MCD12Q2 的 EOS（dormancy+266）在 WTZ/STZ/TZ/PZ 有 89–99 % 的像元落在窗口外，
STZ/TZ 的两端都解析不出来（详见 LOG 的 S10 节）。**MOD13A3 是全年 12 个月**，
不存在窗口截断，因此它是唯一能在常绿区真正检验 EOS 的独立产品。

代价是时间分辨率：月合成（30 天）对上 MCD12Q2 的日尺度日期。所以：
* 日期一致性（r/bias/MAE）只能当**粗一致性**看，MAE 的天花板本身就约 30 天；
* 真正有信息量的是**振幅比**（amp/中位数）与**峰值月**——这两项不受分辨率惩罚。

做法
----
月 DOY 取 2020 年（闰年）各月中点：15,46,75,106,136,167,197,228,259,289,320,350。
阈值与 S10 完全一致（尺度不变）：SOS = 序列最小值 + 0.15×振幅 的首次达到，
EOS = 末次达到。EVI 保留原值：3 km float32 版**仍是 ×10⁴ 定标值**
（实测 7 月中位数 4233–5680，不是 0–1 的真值），负值不裁。阈值法与振幅比
都是尺度不变的，故不影响结论；但报绝对 EVI 时必须除以 10⁴。

用法
----
    # 1) 先导出坐标（afm_rev 环境）
    python s11_evi_crosscheck.py --export
    # 2) 采样（base 环境）
    python s11a_sample_modis_evi.py
    # 3) 出表（afm_rev 环境）
    python s11_evi_crosscheck.py

输出
----
out/evi/TableS1g_<rule>.csv   逐 zone × stage 的 EVI vs MCD12Q2 对照
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

RULE = os.environ.get("S11_RULE", "primary")
KEEP = {"primary": "keep_frac", "strict": "keep_max5"}[RULE]
OUT = os.path.join(REV_ROOT, "out", "evi")
os.makedirs(OUT, exist_ok=True)

CODES = os.environ.get("S11_ZONES", "CTZ,MTZ,WTZ,STZ,TZ,PZ").split(",")
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
FRAC_THR = 0.15
# 2020 为闰年：各月起始累计日 + 15
DOY_MON = np.array([15, 46, 75, 106, 136, 167, 197, 228, 259, 289, 320, 350], float)


def export_coords():
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d[["FID", "lon", "lat"]].to_csv(
            os.path.join(OUT, f"{code}_coords.csv"), index=False)
        print(f"{code}: 导出 {len(d)} 个坐标")


def evi_phenology(mat):
    """逐像元 EVI 物候；mat 为 (n, 12)。"""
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
    eos_i = np.where(has, m - 1 - above[:, ::-1].argmax(axis=1), -1)

    good = (nvalid >= 6) & (amp > 0) & has
    sos = np.full(n, np.nan); eos = np.full(n, np.nan); pk = np.full(n, np.nan)
    sos[good] = DOY_MON[sos_i[good]]
    eos[good] = DOY_MON[eos_i[good]]
    peak_i = np.where(ok, mat, -np.inf).argmax(axis=1)
    pk[good] = DOY_MON[peak_i[good]]
    return dict(SOS_evi=sos, EOS_evi=eos, GSL_evi=eos - sos, peak_evi=pk,
                amp_ratio=amp / np.where(base > 0, base, np.nan),
                ok=good,
                sos_at_start=good & (sos <= DOY_MON[0]),
                eos_at_end=good & (eos >= DOY_MON[-1]))


def corr_bias(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan, int(m.sum())
    x, y = a[m], b[m]
    r = (float(np.corrcoef(x, y)[0, 1])
         if x.std() > 0 and y.std() > 0 else np.nan)
    d = x - y
    return r, float(np.median(d)), float(np.mean(np.abs(d))), int(m.sum())


def main():
    rows = []
    for code in CODES:
        d = pd.read_pickle(os.path.join(REV_ROOT, "out", "prep", f"{code}.pkl"))
        d = d[d[KEEP]].reset_index(drop=True)
        e = pd.read_csv(os.path.join(OUT, f"{code}_evi.csv"))
        d = d.merge(e, on="FID", how="left", validate="one_to_one")
        mat = d[[f"EVI_{m:02d}" for m in range(1, 13)]].values.astype(float)
        ph = evi_phenology(mat)

        sos_mcd = d["greenup"].values.astype(float) + 80.0
        eos_mcd = d["dormancy"].values.astype(float) + 266.0
        gsl_mcd = d["growing"].values.astype(float)
        mid_mcd = 0.5 * (sos_mcd + eos_mcd)

        print(f"\n{code}: n={len(d)} EVI 可用={ph['ok'].sum()} "
              f"SOS 卡首月={100*ph['sos_at_start'].mean():.1f}% "
              f"EOS 卡末月={100*ph['eos_at_end'].mean():.1f}%", flush=True)

        for lv, g in d.groupby("age_level"):
            pos = g.index.values
            row = dict(zone=code, stage=STAGE.get(int(lv), lv), age_level=int(lv),
                       n=len(g), n_evi_ok=int(ph["ok"][pos].sum()))
            for tag, a, b in (("SOS", ph["SOS_evi"], sos_mcd),
                              ("EOS", ph["EOS_evi"], eos_mcd),
                              ("GSL", ph["GSL_evi"], gsl_mcd),
                              ("peak", ph["peak_evi"], mid_mcd)):
                r, bias, mae, nn = corr_bias(a[pos], b[pos])
                row[f"{tag}_evi_med"] = float(np.nanmedian(a[pos]))
                row[f"{tag}_mcd_med"] = float(np.nanmedian(b[pos]))
                row[f"r_{tag}"] = r
                row[f"bias_{tag}"] = bias
                row[f"MAE_{tag}"] = mae
                row[f"n_{tag}"] = nn
            row["amp_ratio_med"] = float(np.nanmedian(ph["amp_ratio"][pos]))
            row["pct_sos_unresolved"] = float(100 * ph["sos_at_start"][pos].mean())
            row["pct_eos_unresolved"] = float(100 * ph["eos_at_end"][pos].mean())

            # EOS 只在**真正解析出来**的像元上比较：卡在 12 月（末月）的像元
            # 阈值从未落下，其 EOS 不是日期而是窗口端点。SIF 在 STZ 有 99.7 %
            # 卡端点、完全没法比；EVI 只有约一半，所以这一列是 MOD13A3 相对
            # SIF 唯一真正的增量。
            res = np.isfinite(ph["EOS_evi"][pos]) & (ph["EOS_evi"][pos] < DOY_MON[-1])
            r2, b2, m2, n2 = corr_bias(ph["EOS_evi"][pos][res], eos_mcd[pos][res])
            row["pct_EOS_resolved"] = float(100 * res.mean())
            row["n_EOS_resolved"] = n2
            row["r_EOS_resolved"] = r2
            row["bias_EOS_resolved"] = b2
            row["MAE_EOS_resolved"] = m2
            row["grey"] = bool(len(g) < 100 or row["n_evi_ok"] < 100)
            row["date_comparable"] = bool(row["pct_sos_unresolved"] < 10.0
                                          and row["pct_eos_unresolved"] < 10.0)
            rows.append(row)

        sub = pd.DataFrame([r for r in rows if r["zone"] == code and not r["grey"]])
        if len(sub) >= 3:
            from scipy.stats import spearmanr
            for tag in ("SOS", "EOS", "GSL"):
                rho = spearmanr(sub[f"{tag}_evi_med"],
                                sub[f"{tag}_mcd_med"]).correlation
                print(f"   stage 排序 {tag}: Spearman ρ = {rho:+.2f} (n={len(sub)})")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, f"TableS1g_{RULE}.csv"), index=False)
    print("\n== 物候中位数（EVI vs MCD12Q2）==")
    cols = ["zone", "stage", "n", "SOS_evi_med", "SOS_mcd_med", "r_SOS",
            "EOS_evi_med", "EOS_mcd_med", "r_EOS",
            "GSL_evi_med", "GSL_mcd_med", "r_GSL", "amp_ratio_med"]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    if "--export" in sys.argv:
        export_coords()
    else:
        main()
