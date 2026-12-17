# -*- coding: utf-8 -*-
"""S51 — 按现行 QA 校正链重出补充图 Fig. S1 与 Fig. S2–S7。

为什么重出
----------
`s49_build_supplementary.py` 以 `supplementary information revised.docx`
（2025-10-23）为底稿，Fig. S1–S7 是从那份文档**原样继承**的：`FIG_REPLACE`
只覆盖 S8–S13，`FIG_INSERT` 只覆盖 S14–S27。这七张图早于 2026-10-20 的 QA
校正链（434,745 → 376,104 像元），与正文的 n 不一致。另外 S2–S7 的旧题注有两处
口径错误：

* 题注写 "Carbon–water relationships"，而正文（L107、L171）已明确区分
  **储量**（TC）与**通量**（WUE/GPP–ET），曲线画的是 TC–SSM；
* 题注写 "shortened/advanced (blue), normal (yellow), extended/delayed (red)"，
  与图内配色**正好相反**（旧图实测：shortened 红、normal 黄、extended 蓝）。

本脚本按现行口径重出这七张图，版面与旧图一致（S1 为 6 区 × 3 指标的 KDE 分年龄
曲线；S2–S7 为单区 5 stage × 3 指标的 TC–SSM 三类曲线）。

口径（与 Fig. 5、Fig. S8–S27 完全一致）
--------------------------------------
* 样本 `keep_frac`；TC = `SOC_tC/ha + AGBC + BGBC`；SSM > 0、TC > 0。
* 类别：zone × stage 内 μ ± 1σ（重算，不用 pkl/CSV 里 QA 之前的旧标签）。
* 共同水分范围 = 三类各自 [p2, p98] 的**交集**；LOWESS `frac=0.6`，grid 200。
* 块 bootstrap：50 km 块，B = 200，2.5–97.5 分位作带。
* 每组拟合上限 5000 点（按 50 km 块分层抽稀）。
* n < 100 → 灰点线，不解释。

RNG 复现
--------
S2–S7 的曲线必须与 `out/fig5/cat_hsp_primary.csv`（Table A17）里的 H/S/P 对得上，
否则同一份数据出现两套曲线。s07 的 `RandomState(20261020)` 是**跨区跨指标连续
消耗**的，§F 的 k 敏感性 pass 同样抽 `cap_sample`。因此本脚本按 s07 的**同一顺序**
重放（含 k 敏感性 pass），并在末尾逐行断言 H/S/P 与 CSV 完全一致。

输出
----
out/figS/curves_<zone>.npz                  逐条曲线：grid / y / boot
out/figS/s1_kde_stats.csv                    S1 每组 trimmed 范围与 kde 样本量
out/figures/FigS1_distributions.{png,pdf}
out/figures/FigS2_classes_CTZ.{png,pdf} … FigS7_classes_TZ.{png,pdf}
"""
import os
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT, tile_index
import s07_fig5_tc_ssm_categories as s07

PREP = os.path.join(REV_ROOT, "out", "prep")
FIG = os.path.join(REV_ROOT, "out", "figures")
FS = os.path.join(REV_ROOT, "out", "figS")
os.makedirs(FS, exist_ok=True)

# s07 的 rng 消耗顺序（必须一致才能复现 H/S/P）
S07_ORDER = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]
# 图件与表格的展示顺序：a=CTZ, b=PZ, c=MTZ, d=WTZ, e=STZ, f=TZ
FIG_ORDER = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]
SN = {c: 2 + i for i, c in enumerate(FIG_ORDER)}      # CTZ→S2 … TZ→S7
ZNAME = {"CTZ": "cold temperate zone", "PZ": "plateau zone",
         "MTZ": "mid-temperate zone", "WTZ": "warm-temperate zone",
         "STZ": "subtropical zone", "TZ": "tropical zone"}
# 2026-11-02：5 档与正文/SI 文本统一为 Overmature（图例原写 Over-mature）。
# 2/3 档仍用连字符，与用户定稿图（出图/figS1.jpg）一致，不改。
STAGE = {1: "Young", 2: "Half-mature", 3: "Near-mature",
         4: "Mature", 5: "Overmature"}
TARGETS = s07.TARGETS
# 行标签（纵向）：SOS/EOS 用相对春分/秋分的偏移量书写，基准日写进题注
ROW_LAB = {"GSL": "GSL (days)", "SOS": "SOS − 80 (days)",
           "EOS": "EOS − 266 (days)"}
CC = {1: "#d73027", 2: "#9e9e9e", 3: "#4575b4"}
# S1 的五档绿：浅 → 深 = Young → Overmature
GREENS = ["#c7e9c0", "#a1d99b", "#74c476", "#31a354", "#006d2c"]

KDE_CAP = 20000          # KDE 观测量上限（密度形状早已稳定）
KDE_GRID = 300
KDE_SEED = 20261020

# SI 版面为 A4 横向：11.69 × 8.27 in 页面、1 in 页边距 → 可用 9.69 × 6.27 in。
# 图按最终打印尺寸（8.4 in 宽）绘制，docx 里按原尺寸插入，字号即所见，不再缩放。
FIG_W, FIG_H = 8.4, 4.4
S1_W, S1_H = 8.4, 4.0

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})


# ---------------------------------------------------------------- 数据准备
def load_zone_pheno(code):
    """Fig. S1 用：只过 QA 主口径，不要求 TC/SSM 存在（物候分布的定义域）。"""
    d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
    return d[d[s07.KEEP]].copy()


def load_zone(code):
    """与 s07/s46 完全一致的样本构造。"""
    d = pd.read_pickle(os.path.join(PREP, f"{code}.pkl"))
    d = d[d[s07.KEEP]].copy()
    d["TC"] = d["SOC_tC/ha"] + d["AGBC"] + d["BGBC"]
    d = d[d["TC"].notna() & (d["soil_humid"] > 0) & (d["TC"] > 0)]
    _, x, y, _, _ = tile_index(d["lon"].values, d["lat"].values)
    d["_blk"] = (np.floor(x / s07.BLOCK).astype(np.int64) * 100003
                 + np.floor(y / s07.BLOCK).astype(np.int64))
    return d


def replay_s07(d, code, rng):
    """按 s07.main() 的同一顺序跑一遍，把曲线留下来。

    返回 {f"{tag}_{age_level}": dict(grid, lo, hi, n1..3, y1..3, boot1..3, hsp1..3)}。
    """
    rec = {}
    for tgt, tag in TARGETS:
        for lvl, g in d.groupby("age_level"):
            g = g[np.isfinite(g[tgt])].copy()
            if len(g) < 20:
                continue
            g["cat"] = s07.assign_cat(g[tgt].values, 1.0, "sigma")
            groups = [g[g.cat == c] for c in (1, 2, 3)]
            lo, hi = s07.common_range(groups)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            grid = np.linspace(lo, hi, s07.GRID)
            o = dict(grid=grid, lo=np.array(lo), hi=np.array(hi))
            for c, gc in zip((1, 2, 3), groups):
                if len(gc) == 0:
                    continue
                o[f"n{c}"] = np.array(len(gc))
                if len(gc) < 10 or gc["soil_humid"].nunique() < 10:
                    continue
                r, yc, bc = s07.analyse(gc, grid, lo, hi, rng)
                o[f"y{c}"] = yc
                o[f"boot{c}"] = bc if bc is not None else np.empty((0, s07.GRID))
                o[f"hsp{c}"] = np.array([r["H"], r["S"], r["P"]])
            rec[f"{tag}_{int(lvl)}"] = o
    return rec


def compute_curves():
    """重放 s07 全流程并落 npz；返回记录的 H/S/P 用于断言。

    RandomState 是跨区连续消耗的，所以中断后必须从上一区的 **RNG 状态**继续，
    不能从零重来。每跑完一个区就把状态存 `rng_<zone>.npy`，重跑时按序恢复、
    跳过已完成的区。
    """
    rng = np.random.RandomState(s07.SEED)
    ksens = []                      # s07 写入但这里不用，只为保持 rng 流一致
    rows, t_all = [], time.time()
    for code in S07_ORDER:
        npz_p = os.path.join(FS, f"curves_{code}.npz")
        rng_p = os.path.join(FS, f"rng_{code}.npy")
        csv_p = os.path.join(FS, f"hsp_{code}.csv")
        if all(os.path.exists(p) for p in (npz_p, rng_p, csv_p)):
            with open(rng_p, "rb") as f:
                rng.set_state(pickle.load(f))
            rows.extend(pd.read_csv(csv_p).to_dict("records"))
            print(f"{code}: cached, rng restored", flush=True)
            continue

        d = load_zone(code)
        print(f"\n{code}: n={len(d)}", flush=True)
        t0 = time.time()
        rec = replay_s07(d, code, rng)

        # ---- §F：k 敏感性 pass，s07 在这里也会抽 cap_sample，必须原样跑 ----
        for k in (0.5, 0.75, 1.0, 1.25, 1.5):
            for mode in ("sigma",):
                s07._ksens_pass(d, code, k, mode, ksens, rng)
        s07._ksens_pass(d, code, np.nan, "tertile", ksens, rng)

        flat = {}
        for key, o in rec.items():
            for k2, v in o.items():
                flat[f"{key}|{k2}"] = v
            for c in (1, 2, 3):
                if f"hsp{c}" in o:
                    rows.append(dict(zone=code, key=key, cat=c,
                                     H=o[f"hsp{c}"][0], S=o[f"hsp{c}"][1],
                                     P=o[f"hsp{c}"][2]))
        np.savez(npz_p, **flat)
        pd.DataFrame([r for r in rows if r["zone"] == code]).to_csv(csv_p, index=False)
        with open(rng_p, "wb") as f:
            pickle.dump(rng.get_state(), f)
        print(f"   {len(rec)} groups, {time.time()-t0:.0f}s", flush=True)

    check = pd.DataFrame(rows)
    check.to_csv(os.path.join(FS, "s07_replay_hsp.csv"), index=False)
    print(f"\nall curves done in {(time.time()-t_all)/60:.1f} min", flush=True)
    return check


def assert_matches_table(check):
    """断言重放结果与 cat_hsp_primary.csv 逐条一致（否则两套曲线会打架）。"""
    csv = pd.read_csv(os.path.join(REV_ROOT, "out", "fig5", "cat_hsp_primary.csv"))
    csv["key"] = csv["tag"] + "_" + csv["age_level"].astype(int).astype(str)
    csv["cat"] = csv["category"].map({"low": 1, "intermediate": 2, "high": 3})
    m = check.merge(csv[["zone", "key", "cat", "H", "S", "P"]],
                    on=["zone", "key", "cat"], suffixes=("", "_csv"))
    dmax = max(np.abs(m["H"] - m["H_csv"]).max(),
               np.abs(m["S"] - m["S_csv"]).max(),
               np.abs(m["P"] - m["P_csv"]).max())
    print(f"replay vs cat_hsp_primary.csv: {len(m)} rows, max|diff| = {dmax:.3e}")
    assert dmax < 1e-9, "重放结果与 cat_hsp_primary.csv 不一致，RNG 顺序对不上"
    print("OK: 曲线与 Table A17 同源")


# ---------------------------------------------------------------- Fig. S1
def kde_curve(v, grid):
    """1–99% 内的高斯核密度；范围外置 NaN。"""
    lo, hi = np.percentile(v, [1, 99])
    sub = v[(v >= lo) & (v <= hi)]
    if len(sub) < 20:
        return None, lo, hi
    if len(sub) > KDE_CAP:
        rs = np.random.RandomState(KDE_SEED)
        sub = rs.choice(sub, KDE_CAP, replace=False)
    k = gaussian_kde(sub)
    y = k(grid)
    y[(grid < lo) | (grid > hi)] = np.nan
    return y, lo, hi


def plot_s1():
    zones = FIG_ORDER
    fig, axes = plt.subplots(3, 6, figsize=(S1_W, S1_H))
    fig.subplots_adjust(left=0.072, right=0.995, top=0.912, bottom=0.150,
                        hspace=0.40, wspace=0.30)
    stats = []
    for j, code in enumerate(zones):
        d = load_zone_pheno(code)
        for i, (tgt, tag) in enumerate(TARGETS):
            ax = axes[i, j]
            grid_list, curves = [], []
            for lvl in range(1, 6):
                v = d.loc[d.age_level == lvl, tgt].values
                v = v[np.isfinite(v)]
                if len(v) < 20:
                    curves.append(None)
                    continue
                lo, hi = np.percentile(v, [1, 99])
                grid_list.append((lo, hi))
                curves.append((v, lo, hi))

            if not grid_list:
                ax.set_axis_off()
                continue
            g0 = min(a for a, _ in grid_list)
            g1 = max(b for _, b in grid_list)
            grid = np.linspace(g0, g1, KDE_GRID)
            ymax = 0.0
            for lvl, c in enumerate(curves, start=1):
                if c is None:
                    continue
                v, lo, hi = c
                y, _, _ = kde_curve(v, grid)
                if y is None:
                    continue
                ax.plot(grid, y, color=GREENS[lvl - 1], lw=1.1)
                ymax = max(ymax, np.nanmax(y))
                stats.append(dict(zone=code, metric=tag, stage=STAGE[lvl],
                                  n=len(v), trim_lo=lo, trim_hi=hi,
                                  n_kde=min(len(v), KDE_CAP)))

            ax.set_xlim(g0, g1)
            ax.set_ylim(0, ymax * 1.06 if ymax > 0 else 1)
            ax.tick_params(labelsize=5.8, length=2, pad=1.5)
            ax.text(0.02, 0.97, f"{'abcdef'[j]}{i+1}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=6.8, fontweight="bold")
            if i == 2:
                ax.set_xlabel("Days", fontsize=6.2, labelpad=1)
            if i == 0:
                ax.set_title(code, fontsize=7.5, fontweight="bold", pad=3)

    # 行说明放在左缘；SOS/EOS 用 DOY 偏移量书写，具体基准日放进题注
    row_lab = ["GSL (days)", "SOS − 80 (days)", "EOS − 266 (days)"]
    for i, lab in enumerate(row_lab):
        bb = axes[i, 0].get_position()
        fig.text(0.030, (bb.y0 + bb.y1) / 2, lab, rotation=90,
                 ha="center", va="center", fontsize=6.8)

    handles = [Patch(fc=GREENS[l - 1], ec="0.4", lw=0.4, label=STAGE[l])
               for l in range(1, 6)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004),
               ncol=5, frameon=False, fontsize=7, title="Forest stage",
               title_fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS1_distributions.{ext}"), dpi=300)
    plt.close(fig)
    pd.DataFrame(stats).to_csv(os.path.join(FS, "s1_kde_stats.csv"), index=False)
    print("saved FigS1_distributions.png/pdf")


# ---------------------------------------------------------------- Fig. S2–S7
def plot_zone_curves(code):
    z = np.load(os.path.join(FS, f"curves_{code}.npz"))
    get = lambda k: z[k] if k in z.files else None

    levels = [1, 2, 3, 4, 5]
    # SI 页是 A4 横向：可用 9.69 × 6.27 in。图按 8.4 in 实宽设计（正文按原尺寸插入），
    # 因此行 = 指标、列 = stage；整列无数据的 stage 压成窄条。
    col_has = {lvl: any(get(f"{tag}_{lvl}|grid") is not None
                        for _, tag in TARGETS) for lvl in levels}
    widths = [1.0 if col_has[lvl] else 0.26 for lvl in levels]

    fig, axes = plt.subplots(3, 5, figsize=(FIG_W, FIG_H),
                             gridspec_kw={"width_ratios": widths})
    fig.subplots_adjust(left=0.083, right=0.993, top=0.890, bottom=0.185,
                        hspace=0.26, wspace=0.22)
    fig.text(0.016, 0.52, "TC (Mg C ha$^{-1}$)", rotation=90,
             ha="center", va="center", fontsize=7.5)

    for r, (_, tag) in enumerate(TARGETS):
        # 同一指标跨五个 stage 共用 y 轴，便于横向比较
        ylo, yhi = np.inf, -np.inf
        for lvl in levels:
            key = f"{tag}_{lvl}"
            if get(f"{key}|grid") is None:
                continue
            for c in (1, 2, 3):
                y = get(f"{key}|y{c}")
                if y is None:
                    continue
                ylo = min(ylo, np.nanmin(y))
                yhi = max(yhi, np.nanmax(y))
                b = get(f"{key}|boot{c}")
                # n < 100 的类别只按其拟合线定 y 范围，否则极宽带会把可解释的曲线压扁
                if b is not None and len(b) and int(get(f"{key}|n{c}")) >= s07.MIN_N:
                    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
                    ylo = min(ylo, np.nanmin(lo))
                    yhi = max(yhi, np.nanmax(hi))

        for j, lvl in enumerate(levels):
            ax = axes[r, j]
            key = f"{tag}_{lvl}"
            grid = get(f"{key}|grid")
            if grid is None:
                if col_has[lvl]:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            fontsize=6, color="0.55", transform=ax.transAxes)
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_color("0.75")
                else:
                    ax.set_axis_off()
                continue
            for c in (1, 2, 3):
                y = get(f"{key}|y{c}")
                if y is None:
                    continue
                n = int(get(f"{key}|n{c}"))
                b = get(f"{key}|boot{c}")
                g = n < s07.MIN_N
                if b is not None and len(b):
                    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
                    # n < 100 的类别连置信带也转灰，避免小样本的宽带抢视线
                    ax.fill_between(grid, lo, hi, color="0.6" if g else CC[c],
                                    alpha=0.10 if g else 0.14, lw=0)
                ax.plot(grid, y, color="0.6" if g else CC[c],
                        ls=":" if g else "-", lw=1.0)
            if np.isfinite(ylo) and yhi > ylo:
                pad = 0.05 * (yhi - ylo)
                ax.set_ylim(ylo - pad, yhi + pad)
            ax.tick_params(labelsize=5.6, length=2, pad=1.5)
            if r == 2:      # 只在最底一排写横轴标题，省掉 15 个重复标签
                ax.set_xlabel("SSM (m$^3$ m$^{-3}$)", fontsize=6.2, labelpad=1)

        bb = axes[r, 0].get_position()
        fig.text(0.049, (bb.y0 + bb.y1) / 2, ROW_LAB[tag], rotation=90,
                 ha="center", va="center", fontsize=7.2)

    # 列标题 = forest stage；无数据的列直接标在表头
    for j, lvl in enumerate(levels):
        bb = axes[0, j].get_position()
        fig.text((bb.x0 + bb.x1) / 2, bb.y1 + 0.014,
                 STAGE[lvl] if col_has[lvl] else f"{STAGE[lvl]}\nno data",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                 color="black" if col_has[lvl] else "0.5",
                 linespacing=0.95)

    handles = [Line2D([], [], color=CC[1], lw=1.4, label="below μ−σ (shortened / advanced)"),
               Line2D([], [], color=CC[2], lw=1.4, label="within μ±σ (normal)"),
               Line2D([], [], color=CC[3], lw=1.4, label="above μ+σ (extended / delayed)"),
               Line2D([], [], color="0.6", ls=":", lw=1.1, label="n < 100 (not interpreted)")]
    # 图例不加标题：题注已说明三类阈值，加了会顶到底排的横轴标题
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.010),
               ncol=2, frameon=False, fontsize=6.8,
               columnspacing=2.2, handlelength=2.0)
    fig.suptitle(f"Fig. S{SN[code]}   {code} — {ZNAME[code]}",
                 fontsize=9, fontweight="bold", y=0.982)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"FigS{SN[code]}_classes_{code}.{ext}"),
                    dpi=300)
    plt.close(fig)
    print(f"saved FigS{SN[code]}_classes_{code}.png/pdf")


def main():
    check = compute_curves()
    assert_matches_table(check)
    plot_s1()
    for code in FIG_ORDER:
        plot_zone_curves(code)
    print("\nS1–S7 rebuilt ->", FIG)


if __name__ == "__main__":
    main()
