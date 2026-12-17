# -*- coding: utf-8 -*-
"""S47 — R2-10：六区 30 m → 500 m → 3 km 聚合检验（阶段划分 / 像元内异质性 / 物候对比）。

回应 R2-10 的五项要求：
  1. 尺度检验不能只在三个亚热带窗口 → 本次覆盖六区全域（不抽窗口）。
  2. 不能只报均值差异 → 增加阶段划分一致性、像元内异质性、阶段对比。
  3. stage assignment：3 km 平均年龄所属阶段 vs 该像元内 30 m 像元的多数票阶段。
  4. within-pixel heterogeneity：每个 3 km 像元内 30 m 年龄的 SD / IQR。
  5. 聚合规则：“30 m 先块平均，再按分区阈值分级”（正文负责表述）。

口径：
  * 500 m 网格 = 30 m 的 17×17 块平均（17 × 0.0002695° ≈ 0.00458°，约 509 m）；
  * 3 km 网格  = 30 m 的 100×100 块平均（100 × 0.0002695° ≈ 0.02695°，赤道处 3.0 km）；
  * 阶段阈值取 `数据3.0` 各分区 CSV 中 age × age_level 的实测分界（与 Table S1 一致）：
    CTZ 26/51/81/121、MTZ 21/46/71/101、WTZ 16/36/56/86、STZ 11/26/46/71、
    TZ 6/16/31/51、PZ 21/41/71/101；
  * 物候换算：SOS = greenup + 80、EOS = dormancy + 266；GSL 直接取 growing_season 层
    （CSV 侧已验证 GSL = dormancy − greenup + 186，SD 3e-4 d）；
  * 块内有效像元 < 50% 记为无效；age 65535 与 age<1、物候 -32768 记为无效。

输出（out/scale/）：
  scale_A_resolution_means.csv   各阶段 500 m vs 3 km 的均值 / SD / 差值
  scale_B_stage_assignment.csv   一致率、Cohen's κ、各阶段面积占比
  scale_C_within_pixel.csv       像元内 age SD / IQR 的中位数与 90 分位、跨界比例
  scale_D_stage_contrasts.csv    过熟−成熟、成熟−幼龄 的 ΔGSL/ΔSOS/ΔEOS（两分辨率 + 配对 bootstrap CI）
  scale_summary.json             汇总

运行：需有 rasterio 的 Python 环境（主分析环境不含 rasterio）
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, CLIP_DIR  # noqa: E402

DATA = CLIP_DIR
OUT = os.environ.get("SCALE_OUT") or os.path.join(REV_ROOT, "out", "scale")
os.makedirs(OUT, exist_ok=True)
TAG = os.environ.get("SCALE_TAG", "")

ZONES = [
    ("CTZ", "寒温带", "hwd"),
    ("MTZ", "中温带", "zwd"),
    ("WTZ", "暖温带", "nwd"),
    ("STZ", "中亚热带", "zyrd"),
    ("TZ", "热带", "rd"),
    ("PZ", "青藏高原区", "qzgy"),
]
STAGE = {1: "Young", 2: "HalfMature", 3: "NearMature", 4: "Mature", 5: "Overmature"}
THRESH = {
    "CTZ": [26.0, 51.0, 81.0, 121.0],
    "MTZ": [21.0, 46.0, 71.0, 101.0],
    "WTZ": [16.0, 36.0, 56.0, 86.0],
    "STZ": [11.0, 26.0, 46.0, 71.0],
    "TZ": [6.0, 16.0, 31.0, 51.0],
    "PZ": [21.0, 41.0, 71.0, 101.0],
}
AGE_NODATA = 65535
PHEN_NODATA = -32768
F5 = 17
F3 = 100
BAND = 1700          # 1700 = 17 × 100，两种块都在 band 内对齐
MIN_VALID = 0.5
BOOT = 1000
SEED = 20261021
NBINS = 320


def classify(mean_age, thr):
    out = np.zeros(mean_age.shape, dtype=np.uint8)
    valid = np.isfinite(mean_age) & (mean_age >= 1)
    edges = [1.0] + list(thr) + [np.inf]
    for k in range(5):
        out[valid & (mean_age >= edges[k]) & (mean_age < edges[k + 1])] = k + 1
    return out


def reduce_block(a, valid, f, want_hist=False, thr=None):
    """(h,w) -> (h//f, w//f) 的块均值与块统计；h、w 须为 f 的整数倍。"""
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    a = a[:h, :w]
    valid = valid[:h, :w]
    nby, nbx = h // f, w // f
    af = np.where(valid, a.astype(np.float32), 0.0)
    vf = valid.astype(np.float32)
    s = af.reshape(nby, f, nbx, f).sum(axis=(1, 3), dtype=np.float64)
    s2 = (af * af).reshape(nby, f, nbx, f).sum(axis=(1, 3), dtype=np.float64)
    n = vf.reshape(nby, f, nbx, f).sum(axis=(1, 3), dtype=np.float64)
    enough = n >= f * f * MIN_VALID
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(enough, s / n, np.nan)
        var = np.where(enough, s2 / n - (s / n) ** 2, np.nan)
    out = dict(n=n.astype(np.int32), mean=mean.astype(np.float32),
               sd=np.sqrt(np.maximum(var, 0)).astype(np.float32))
    del af, s2
    if want_hist:
        # 30 m 阶段谱 → 多数票 + 各类别数
        lvl = classify(a.astype(np.float32), thr)
        lvl = np.where(valid, lvl, 0)
        counts = np.zeros((5, nby, nbx), np.int32)
        for k in range(1, 6):
            counts[k - 1] = (lvl == k).reshape(nby, f, nbx, f).sum(axis=(1, 3))
        tot = counts.sum(axis=0)
        out["maj"] = (np.argmax(counts, axis=0).astype(np.uint8) + 1) * (tot > 0)
        out["nstage"] = (counts > 0).sum(axis=0).astype(np.uint8)
        # 1 年分箱的分位数
        colblk = np.repeat(np.arange(nbx), f)
        q25 = np.full((nby, nbx), np.nan, np.float32)
        q75 = np.full((nby, nbx), np.nan, np.float32)
        for i in range(nby):
            sl = slice(i * f, (i + 1) * f)
            b = np.clip(np.floor(a[sl, :] / 1.0), 0, NBINS - 1).astype(np.int32)
            idx = b + colblk[None, :] * NBINS
            cnt = np.bincount(idx[valid[sl, :]], minlength=nbx * NBINS).reshape(nbx, NBINS)
            cs = np.cumsum(cnt, axis=1)
            total = cs[:, -1].astype(np.float64)
            ok = total >= f * f * MIN_VALID
            for qq, store in ((0.25, q25), (0.75, q75)):
                tgt = total * qq
                pos = np.argmax(cs >= tgt[:, None], axis=1).astype(np.float32)
                store[i] = np.where(ok, (pos + 0.5), np.nan)
        out["iqr"] = q75 - q25
    return out


def bootstrap_delta(x5h, x5l, x3h, x3l, B=BOOT, seed=SEED):
    """两种分辨率的阶段差 Δ = (3km 高−低) − (500m 高−低)，bootstrap 95% CI（按重复配对）。"""
    rng = np.random.default_rng(seed)
    d5 = x5h.mean() - x5l.mean()
    d3 = x3h.mean() - x3l.mean()
    bs = np.empty(B)
    for b in range(B):
        bs[b] = ((rng.choice(x3h, x3h.size).mean() - rng.choice(x3l, x3l.size).mean())
                 - (rng.choice(x5h, x5h.size).mean() - rng.choice(x5l, x5l.size).mean()))
    return d5, d3, float(d3 - d5), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def run_zone(code, folder, suf):
    t0 = time.time()
    base = os.path.join(DATA, folder)
    age_p = os.path.join(base, f"China_Forest_Age_{suf}_intersection.tif")
    phen_p = {
        "GSL": os.path.join(base, f"growing_season_{suf}.tif"),
        "SOS": os.path.join(base, f"greenup_chunfen_{suf}.tif"),
        "EOS": os.path.join(base, f"dormancy_qiufen_{suf}.tif"),
    }
    thr = THRESH[code]

    with rasterio.open(age_p) as src:
        H, W = src.height, src.width
        tr = src.transform
    nby3, nbx3 = H // F3, W // F3
    nby5, nbx5 = H // F5, W // F5

    acc3 = {k: np.full((nby3, nbx3), np.nan, np.float64) for k in
            ("age_mean", "age_sd", "iqr", "GSL", "SOS", "EOS")}
    acc3["n"] = np.zeros((nby3, nbx3), np.int32)
    acc3["maj"] = np.zeros((nby3, nbx3), np.uint8)
    acc3["nstage"] = np.zeros((nby3, nbx3), np.uint8)
    acc5 = {k: np.full((nby5, nbx5), np.nan, np.float64) for k in
            ("age_mean", "GSL", "SOS", "EOS")}
    acc5["n"] = np.zeros((nby5, nbx5), np.int32)

    nband = (H // BAND) * BAND

    def fill_age(a, r0):
        valid = (a != AGE_NODATA) & (a >= 1)
        for gi in range(BAND // F3):
            sl = slice(gi * F3, (gi + 1) * F3)
            st = reduce_block(a[sl], valid[sl], F3, want_hist=True, thr=thr)
            i = r0 // F3 + gi
            for k in ("mean", "sd", "iqr", "maj", "nstage", "n"):
                tgt = {"mean": "age_mean", "sd": "age_sd"}.get(k, k)
                acc3[tgt][i] = st[k]
        for gi in range(BAND // F5):
            sl = slice(gi * F5, (gi + 1) * F5)
            st = reduce_block(a[sl], valid[sl], F5)
            i = r0 // F5 + gi
            acc5["age_mean"][i] = st["mean"]
            acc5["n"][i] = st["n"]

    def fill_phen(a, r0, var):
        valid = a != PHEN_NODATA
        af = a.astype(np.float32)
        if var == "SOS":
            af = af + 80.0
        elif var == "EOS":
            af = af + 266.0
        for gi in range(BAND // F3):
            sl = slice(gi * F3, (gi + 1) * F3)
            st = reduce_block(af[sl], valid[sl], F3)
            acc3[var][r0 // F3 + gi] = st["mean"]
        for gi in range(BAND // F5):
            sl = slice(gi * F5, (gi + 1) * F5)
            st = reduce_block(af[sl], valid[sl], F5)
            acc5[var][r0 // F5 + gi] = st["mean"]

    with rasterio.open(age_p) as src:
        for r0 in range(0, nband, BAND):
            a = src.read(1, window=rasterio.windows.Window(0, r0, W, BAND))
            fill_age(a, r0)
            del a
            print(f"  [{code}] age {r0}/{nband}  {time.time() - t0:.0f}s", flush=True)

    for var, path in phen_p.items():
        with rasterio.open(path) as src:
            for r0 in range(0, nband, BAND):
                a = src.read(1, window=rasterio.windows.Window(0, r0, W, BAND))
                fill_phen(a, r0, var)
                del a
        print(f"  [{code}] {var} done  {time.time() - t0:.0f}s", flush=True)

    return finish_zone(code, acc3, acc5, thr, time.time() - t0)


def finish_zone(code, acc3, acc5, thr, secs):
    st3 = classify(acc3["age_mean"], thr)
    st3[acc3["n"] < F3 * F3 * MIN_VALID] = 0
    st5 = classify(acc5["age_mean"], thr)
    st5[acc5["n"] < F5 * F5 * MIN_VALID] = 0

    ok = (st3 > 0) & (acc3["maj"] > 0)
    agree = float((st3[ok] == acc3["maj"][ok]).mean())
    aa = st3[ok].astype(int) - 1
    bb = acc3["maj"][ok].astype(int) - 1
    cm = np.zeros((5, 5), np.int64)
    np.add.at(cm, (aa, bb), 1)
    # 必须转 float64：Windows 上 np.int_ 是 int32，n>46341 时 cm.sum()**2 会溢出，
    # 把 pe 算成负数，κ 会大于 1（STZ n=189486 首跑即出 κ=1.724）
    cmf = cm.astype(np.float64)
    tot = cmf.sum()
    po = float(np.trace(cmf) / tot)
    pe = float((cmf.sum(1) * cmf.sum(0)).sum() / tot ** 2)
    kappa = float((po - pe) / (1 - pe))
    pd.DataFrame(cm, index=[STAGE[k] for k in range(1, 6)],
                 columns=[STAGE[k] for k in range(1, 6)]).to_csv(
        os.path.join(OUT, f"confusion_{code}{TAG}.csv"))

    frac = {}
    for nm, s in (("30m_majority", acc3["maj"]), ("3km_mean", st3), ("500m_mean", st5)):
        tot = int((s > 0).sum())
        frac[nm] = {STAGE[k]: float((s == k).sum() / tot) for k in range(1, 6)}

    good3 = acc3["n"] >= F3 * F3 * MIN_VALID
    sd_ok = acc3["age_sd"][good3]
    iqr_ok = acc3["iqr"][good3 & np.isfinite(acc3["iqr"])]
    het = dict(sd_median=float(np.nanmedian(sd_ok)), sd_p90=float(np.nanpercentile(sd_ok, 90)),
               iqr_median=float(np.nanmedian(iqr_ok)), iqr_p90=float(np.nanpercentile(iqr_ok, 90)),
               straddle_frac=float((acc3["nstage"][good3] >= 2).mean()),
               n3=int(good3.sum()))

    rowsA, rowsD = [], []
    for var in ("GSL", "SOS", "EOS"):
        for k in range(1, 6):
            x5 = acc5[var][(st5 == k) & np.isfinite(acc5[var])]
            x3 = acc3[var][(st3 == k) & np.isfinite(acc3[var])]
            if x5.size and x3.size:
                rowsA.append(dict(zone=code, var=var, stage=STAGE[k],
                                  n_500m=int(x5.size), n_3km=int(x3.size),
                                  mean_500m=float(x5.mean()), mean_3km=float(x3.mean()),
                                  sd_500m=float(x5.std()), sd_3km=float(x3.std()),
                                  mean_diff=float(x3.mean() - x5.mean())))
        for hi, lo in ((5, 4), (4, 1)):
            x5h = acc5[var][(st5 == hi) & np.isfinite(acc5[var])]
            x5l = acc5[var][(st5 == lo) & np.isfinite(acc5[var])]
            x3h = acc3[var][(st3 == hi) & np.isfinite(acc3[var])]
            x3l = acc3[var][(st3 == lo) & np.isfinite(acc3[var])]
            if min(x5h.size, x5l.size, x3h.size, x3l.size) < 3:
                continue
            d5, d3, dd, lo_ci, hi_ci = bootstrap_delta(x5h, x5l, x3h, x3l)
            rowsD.append(dict(zone=code, var=var, contrast=f"{STAGE[hi]}-{STAGE[lo]}",
                              n_500m=int(min(x5h.size, x5l.size)),
                              n_3km=int(min(x3h.size, x3l.size)),
                              d_500m=d5, d_3km=d3, delta=dd,
                              delta_lo=lo_ci, delta_hi=hi_ci,
                              ci_excludes_zero=bool(lo_ci > 0 or hi_ci < 0)))
    return dict(code=code, agree=agree, kappa=kappa, frac=frac, het=het,
                rowsA=rowsA, rowsD=rowsD, secs=secs, n_common=int(ok.sum()))


def main():
    only_boot = os.environ.get("SCALE_ZONES", "")
    zones = [z for z in ZONES if z[0] in only_boot.split(",")] if only_boot else ZONES
    summ, allA, allD, rowsB, rowsC = [], [], [], [], []
    for code, folder, suf in zones:
        print(f"\n=== {code} ({folder}) ===", flush=True)
        r = run_zone(code, folder, suf)
        allA += r["rowsA"]
        allD += r["rowsD"]
        rowsB.append(dict(zone=code, n=int(r["n_common"]), agreement=r["agree"], kappa=r["kappa"],
                          **{f"frac_{k}_{s}": v for k, d in r["frac"].items() for s, v in d.items()}))
        rowsC.append(dict(zone=code, **r["het"]))
        summ.append({k: r[k] for k in ("code", "agree", "kappa", "secs", "n_common")})
        pd.DataFrame(allA).to_csv(os.path.join(OUT, "scale_A_resolution_means.csv"), index=False)
        pd.DataFrame(allD).to_csv(os.path.join(OUT, "scale_D_stage_contrasts.csv"), index=False)
        pd.DataFrame(rowsB).to_csv(os.path.join(OUT, "scale_B_stage_assignment.csv"), index=False)
        pd.DataFrame(rowsC).to_csv(os.path.join(OUT, "scale_C_within_pixel.csv"), index=False)
        with open(os.path.join(OUT, "scale_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, indent=1, ensure_ascii=False)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
