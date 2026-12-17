# -*- coding: utf-8 -*-
"""S62 — Fig. 5 按 `出图/new fig 5/0630新图/fig5_0630.jpg` 的版式重出。

版式来源（用户 2026-10-25 指定 `0630新图`）
------------------------------------------
    · 六个气候区排成 2 行 × 3 列（上 CTZ PZ MTZ，下 WTZ STZ TZ）
    · 每区一个灰色横幅写区名；横幅下是两行小图：
        上行 two panels：区名 a1 = 各 stage 的 TC 与 SSM，a2 = 各 stage 的 TC–SSM 曲线
        下行 three panels：a3/a4/a5 = GSL/SOS/EOS 三类别的 TC–SSM 曲线
    · 面板标号 a1…f5 写在面板内左上角
    · 下行三张上方的绿色字 = 该区第 3–5 列采用的林龄阶段
    · 曲线一律虚线 + 半透明带；柱图为绿色、SSM 为蓝线

只换数据（2026-10-25 用户两项决定）
----------------------------------
1. **第 1 列改为单根 TC 中位数柱**（用户口径）：不再堆 AGBC/BGBC/SOC 三段。
   正文 §3.4 报的是 TC 中位数，堆积三段的中位数之和不等于 TC 中位数，故不堆。
2. **第 3–5 列六区一律 Over-mature**（用户口径；新判据 = H 最大且 n ≥ 500 的非灰
   stage，六区结果相同），与 Fig. 5 图注一致。旧 0630 版 MTZ 是 near-mature。

2026-10-25 第三轮（用户当日追加三条）
------------------------------------
a. **全部字号 ×3**（FSCALE=3，基础 8.5 → 25.5 pt）。为配合字号，单区三张的画布
   改用 0630 原始 TIF 的物理尺寸（Panel3-5 21.4 × 5.67 in，300 dpi）——这样字/图
   比例与 `0630新图` 的参考图一致。**Panel1 与 Panel2 后来改为共用一个画布**
   10.90 × 8.95 in、保存时不做 tight 裁切，成品恒为 3270 × 2685 px（原先照两张
   参考 TIF 各用 10.84×8.89 / 10.78×8.77，tight 裁切后又各裁各的，成品
   11.12×8.06 与 9.65×7.79 差 13%）。axes 矩形**不写死**：由 `fit_rect()` 量出
   刻度值/轴名/旋转标签的实际外沿反算，使内容贴满画布、四边只留 `PAD_IN`
   （原先写死 0.750 × 0.785，只是把画布放大，白边跟着变宽）。
   Panel3-5 的高度 5.67 → 6.40 in。
   合图不能同步放大到 3 倍：按 3 倍画布时字与图的比例会和放大前完全相同（等于没放大），
   故只放大到 42 × 24.27 in，字相对更大。
b. **第 1 列不再区分 n < 100**：young 等小样本柱与其余柱同色同填充（去掉灰柱 + 斜线）。
   「样本不足只看不解释」的标记仍保留在第 2–5 列的灰曲线上。
c. **类别名改回 0630 的叫法**：GSL = Shortened / Normal / Extended，
   SOS 与 EOS = Advanced / Normal / Delayed。注意这会把原先按现图注写的
   short/normal/long GSL、early/normal/late SOS&EOS 换掉，**图注与正文 §3.5 的
   措辞需同步改**，否则图例与图注对不上。
d. **第 3–5 列三张共用一个 y 轴**（用户 2026-10-25 追加）：ylim 取三类曲线 + 95% 带的
   并集（`cat_yrange` → `pad_ylim`），只在最左那张写 y 轴名与刻度值，另两张
   `tick_params(labelleft=False)` 只留刻度线。**必须共用 ylim**，否则一根可见刻度
   配三套各自伸缩的纵轴，读数就是假的。合图里这三张只有 ~2.7 in 高、图例 21 pt
   有三行，故头部留白单区取 0.38、合图取 0.55，图例锚点与句柄长度单独收紧，
   否则第三行会压在曲线上、图例右端也会越出轴框。
   横向间距同样单列一套：单区 `tight_layout(w_pad=0.1)`；合图下行不再借用上行
   8 列网格的空列撑间距，改用 `subgridspec(1, 3, wspace=0.04)`，三张因此更宽。
   再紧的瓶颈是 x 刻度标签本身（相邻两张的 "0.40" 与 "0.24" 会并字）。

其余口径全部沿用现行 Fig. 5（s46 / s06 / s07）：
    TC = SOC + AGBC + BGBC；keep_frac；soil_humid > 0
    LOWESS span 0.6（3 次稳健迭代）；50 km 块 bootstrap B = 200；2.5–97.5 百分位
    组内共同 SSM 范围 = [p2, p98] 交集
    n < 100 的曲线画灰色点线、不解释

数据来源（不重算，直接读）
    out/prep/<zone>.pkl                       第 1 列的 TC / SSM 中位数
    out/fig5/fig5_hsp_primary.csv             选 stage、grey 标记
    out/fig5/fig5_curves_<zone>_primary.npz   第 2 列的 stage 曲线与 bootstrap
    out/fig5/fig5_cat_curves_<zone>_primary.npz  第 3–5 列的类别曲线与 bootstrap

输出（`out/figures/fig5_0630style/`）
    Fig5_0630style.png/.pdf                   六区合图
    <zone>_Panel1.png/.pdf
    <zone>_Panel2.png/.pdf
    <zone>_Over-mature_Panel3-5.png/.pdf      每区一张三联图
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

import s46_fig5_tc_ssm as m46

F5 = m46.F5
OUT = os.path.join(REV_ROOT, "out", "figures", "fig5_0630style")
os.makedirs(OUT, exist_ok=True)

STAGE = m46.STAGE
MIN_N = m46.MIN_N

# ---- 0630 版配色（照 batch_run_all.py） ----
C_BAR = "#a1cf6b"          # 旧版 AGBC 的绿，现作单根 TC 柱
C_SSM = "#0096c7"
STYLE2 = {1: ("#d9f0c5", (0, (5, 2, 5, 2))),
          2: ("#aad089", (0, (1, 2, 5, 2, 5, 2))),
          3: ("#7dbd5f", (0, (5, 2, 1, 2))),
          4: ("#4c9c32", (0, (1, 2, 5, 2, 1, 2))),
          5: ("#2b6d16", (0, (2, 1)))}
STYLE3 = {1: ("#db3069", (0, (5, 2))),
          2: ("#f5d547", (0, (5, 2, 1, 2))),
          3: ("#1446a0", (0, (2, 1)))}
C_STAGE_LAB = "#2b6d16"    # 绿色阶段名
C_GREY = "0.6"

# 2026-10-25 第三轮：类别名改回 0630 的叫法（Advanced/Shortened 与 Delayed/Extended）
# 用词照 0630 参考图例（`CTZ_overmature_Panel3-5.tif`）：Shortened / Extended GSL，
# Advanced / Delayed SOS 与 EOS。注意：现图注写的是 short/normal/long GSL 与
# early/normal/late SOS&EOS，改动后图注与正文 §3.5 需同步换词。
CATLAB = {"growing": ("Shortened GSL", "Normal GSL", "Extended GSL"),
          "greenup": ("Advanced SOS", "Normal SOS", "Delayed SOS"),
          "dormancy": ("Advanced EOS", "Normal EOS", "Delayed EOS")}
# 合图里单张只有 ~2.8 in 宽，全称会溢出轴框，故合图用短名（指标名已在面板语境里）
CATLAB_SHORT = {"growing": ("Shortened", "Normal", "Extended"),
                "greenup": ("Advanced", "Normal", "Delayed"),
                "dormancy": ("Advanced", "Normal", "Delayed")}
TAGS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]

# ---- 字号：全部 ×3（2026-10-25 用户口径） ----
FSCALE = 3.0
FS = 8.5 * FSCALE           # 25.5 基础字号
FS_S = FS - 1.5 * FSCALE    # 21.0 图例、右轴刻度
FS_XS = FS - 2.0 * FSCALE   # 19.5 柱图的 stage 名
FS_LET = FS + 3.0 * FSCALE  # 34.5 面板标号
FS_STG = FS + 3.5 * FSCALE  # 36.0 绿色阶段名
FS_ZONE = FS + 7.0 * FSCALE  # 46.5 区名横幅

# 画布：单区三张照 0630 原始 TIF 的物理尺寸（300 dpi 下的英寸数）
# 2026-10-25：Panel1 与 Panel2 改为**共用同一画布**（原来 10.84×8.89 / 10.78×8.77
# 是两张参考 TIF 各自的尺寸，导出后 tighter 裁切又各裁各的，成品 11.12×8.06 与
# 9.65×7.79 差了 13%）。现在两个都用 SZ_P12 + 显式 axes 矩形、**不做 tight 裁切**，
# 输出恒为 3270×2685 px（10.90×8.95 in），六个区、两张图完全一致。
SZ_P12 = (10.90, 8.95)
# Panel1 / Panel2 的 axes 矩形不写死，由 fit_rect() 按实际文字外沿反算：
# 内容紧贴画布四边（只留 PAD_IN），两张画布相同、绘图框各自填满自己的画布。
PAD_IN = 0.12
# Panel3-5 高度 5.67 → 6.40（用户：高增加一点）
SZ_P35 = (21.40, 6.40)
# 合图：18×10.4 的 2.56 倍。不跟字号一起放大到 3 倍——那样字/图比例不变，
# 等于没放大；2.56 倍是能装下 25.5 pt 与整词图例（"Shortened GSL"）的折中。
SZ_COMP = (46.0, 26.58)


def savefig(fig, path, **kw):
    """带重试的 savefig。

    2026-10-25：本机保存 PNG 时偶发 `OSError: [Errno 22] Invalid argument`
    （PIL 打开目标文件时被系统拒绝，同一路径单独重试即成功，PDF 不受影响），
    疑为杀毒/索引服务短暂占用。重试 5 次即可，不改任何图像参数。
    """
    for attempt in range(5):
        try:
            fig.savefig(path, **kw)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.8)


def style_axes(ax, fs=FS):
    ax.tick_params(axis="both", which="both", direction="in", length=3 * FSCALE,
                   width=0.8, labelsize=fs)
    for s in ax.spines.values():
        s.set_linewidth(0.9)


def panel_letter(ax, letter):
    ax.text(0.02, 0.97, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=FS_LET, fontweight="bold", zorder=10)


# ------------------------------------------------------------------ 面板 1
def set_ssm_axis(ax, lo, hi, target=10):
    """右轴（SSM）刻度只取两位小数的值。

    默认定位器按数据范围伸缩，CTZ 的范围只有 0.0123，会给出 0.214/0.216/… 三位
    小数。这里把步长限定在 0.01 的整数倍（0.01/0.02/0.05/0.1/…），刻度值必然
    是两位小数，再统一用 %.2f 写。
    CTZ 这类窄范围在 0.01 步长下框内只剩 0.22 一个值，此时把**显示范围**向外扩
    一格（0.21–0.23），保证至少 3 根刻度；数据与 ylim 的取数口径不变，只是视窗。
    """
    span = hi - lo
    step = next(s for s in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
                if s >= span / target)
    k0 = int(np.ceil(lo / step - 1e-9))
    k1 = int(np.floor(hi / step + 1e-9))
    while k1 - k0 + 1 < 3:
        k0, k1 = k0 - 1, k1 + 1
        lo, hi = min(lo, k0 * step), max(hi, k1 * step)
    t = np.round(np.arange(k0, k1 + 1) * step, 2)
    ax.set_ylim(lo, hi)
    ax.set_yticks(t)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def p1_stats(d):
    """Panel1 的取数（与 draw_p1 同一套过滤，公共轴范围也用这个算）。"""
    st = [l for l in sorted(d.age_level.unique()) if (d.age_level == l).sum() >= 5]
    med = np.array([d.loc[d.age_level == l, "TC"].median() for l in st])
    ssm = np.array([d.loc[d.age_level == l, "soil_humid"].median() for l in st])
    return st, med, ssm


def p1_common_limits(cache):
    """六个区 Panel1 左、右 y 轴的**公共**范围（2026-10-25 用户口径）。

    六张 Panel1 是并排读的，各自伸缩的轴没法跨区比高低，故左右轴都统一：
      · 左轴（TC）：0 起，上限取六区最高中位数 ×1.32 再上取整到 100（留图例位）。
      · 右轴（SSM）：六区（含各自 pad）的并集，再外扩到 0.05 的整格。
    """
    tc_top, ssm_lo, ssm_hi = -np.inf, np.inf, -np.inf
    for code in m46.CODES:
        _st, med, ssm = p1_stats(cache[code][0])
        pad = max(0.004, (ssm.max() - ssm.min()) * 0.45)
        tc_top = max(tc_top, med.max())
        ssm_lo, ssm_hi = min(ssm_lo, ssm.min() - pad), max(ssm_hi, ssm.max() + pad)
    return ((0.0, float(np.ceil(tc_top * 1.32 / 100.0) * 100)),
            (round(float(np.floor(ssm_lo / 0.05) * 0.05), 2),
             round(float(np.ceil(ssm_hi / 0.05) * 0.05), 2)))


def draw_p1(ax, d, code, right_label=True, rot=15, legend_x=0.03,
            ylim_l=None, ylim_r=None):
    """ylim_l / ylim_r 给定时（六区统一轴）不再按本区数据各自伸缩。"""
    st, med, ssm = p1_stats(d)
    xs = np.arange(len(st))

    # 2026-10-25：n < 100 的柱不再单独上色，与其余柱同色同填充（用户口径）
    ax.bar(xs, med, width=0.62, color=C_BAR, edgecolor="none")

    ax.set_ylabel("Median TC (Mg C ha$^{-1}$)", fontsize=FS)
    ax.set_ylim(*(ylim_l if ylim_l else (0, med.max() * 1.32)))
    ax.set_xlim(-0.6, len(st) - 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([STAGE[l].lower() for l in st], fontsize=FS_XS,
                       rotation=rot, ha="center", va="top")
    style_axes(ax)

    ax2 = ax.twinx()
    ax2.plot(xs, ssm, marker="o", ms=3.5 * FSCALE, lw=1.8 * 1.6, color=C_SSM)
    # 合图里 a1 的右轴名会与 a2 的左轴名打架，故合图传 right_label=False；
    # 单独导出的 Panel1 仍写全轴名。单位一律进图例，两种情形都读得懂。
    if right_label:
        ax2.set_ylabel("Median SSM (m$^3$ m$^{-3}$)", fontsize=FS, color=C_SSM)
    lo, hi = ssm.min(), ssm.max()
    pad = max(0.004, (hi - lo) * 0.45)
    # 刻度只取两位小数（见 set_ssm_axis）；给 ylim_r 时六区共用同一根轴
    set_ssm_axis(ax2, *(ylim_r if ylim_r else (lo - pad, hi + pad)))
    ax2.tick_params(axis="y", direction="in", length=3 * FSCALE, width=0.8,
                    labelsize=FS_S, colors=C_SSM, pad=2)
    ax2.spines["right"].set_linewidth(0.9)
    ax2.spines["top"].set_linewidth(0.9)

    hs = [Rectangle((0, 0), 0.1, 0.1, facecolor=C_BAR, edgecolor="none"),
          Line2D([], [], color=C_SSM, marker="o", ms=3.5 * FSCALE,
                 lw=1.8 * 1.6)]
    ax.legend(hs, ["TC (Mg C ha$^{-1}$)", "SSM (m$^3$ m$^{-3}$)"],
              loc="upper left", frameon=False,
              fontsize=FS_S, ncol=1, handlelength=1.2,
              labelspacing=0.25, borderaxespad=0.6,
              bbox_to_anchor=(legend_x, 1.0))


# ------------------------------------------------------------------ 面板 2
def draw_p2(ax, code, tab, ylabel=True, legend_y=1.0):
    # with 关闭 npz：NpzFile 不显式关闭会一直占着 zip 句柄，
    # 6 区 × 5 面板累计几十个句柄，PNG 落盘会偶发 OSError（见 savefig 注释）。
    with np.load(os.path.join(F5, f"fig5_curves_{code}_primary.npz")) as z:
        grid = z["grid"]
        levels = [l for l in sorted(tab.loc[tab.zone == code, "age_level"]
                                    .astype(int).unique()) if f"y_{l}" in z.files]
        curves = {l: (z[f"y_{l}"], z[f"boot_{l}"]) for l in levels}

    lo_all, hi_all = np.inf, -np.inf
    for l in levels:
        row = tab[(tab.zone == code) & (tab.age_level == l)].iloc[0]
        grey = bool(row.grey)
        col, dash = STYLE2[l]
        y, boot = curves[l]
        if boot is not None and len(boot):
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            ax.fill_between(grid, lo, hi, color=C_GREY if grey else col,
                            alpha=0.10 if grey else 0.15, lw=0)
            lo_all, hi_all = min(lo_all, lo.min()), max(hi_all, hi.max())
        ax.plot(grid, y, color=C_GREY if grey else col, lw=1.8 * 1.4,
                ls=(0, (1, 2)) if grey else dash,
                label=STAGE[l] + (" (n < 100)" if grey else ""))
        lo_all, hi_all = min(lo_all, y.min()), max(hi_all, y.max())

    # 顶部留白给图例：不压曲线、不加图例底框（照 0630 参考图的处理）
    rng = hi_all - lo_all
    ax.set_ylim(lo_all - 0.03 * rng, hi_all + 0.30 * rng)

    ax.set_xlabel("SSM (m$^3$ m$^{-3}$)", fontsize=FS)
    # 合图里同一区块的 a1 已写明 TC 轴名；a2 再写会与 a1 的右轴刻度挤在一起
    ax.set_ylabel("TC (Mg C ha$^{-1}$)" if ylabel else "", fontsize=FS)
    style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=FS_S, ncol=2,
              handlelength=2.4, columnspacing=0.9, borderaxespad=0.6,
              bbox_to_anchor=(0.0, legend_y))


# ------------------------------------------------------------------ 面板 3–5
def load_cat(code, tag):
    """读 s46 现存的类别曲线 npz（overmature）。"""
    with np.load(os.path.join(F5, f"fig5_cat_curves_{code}_primary.npz")) as z:
        o = {"grid": z[f"{tag}_grid"]}
        for c in (1, 2, 3):
            o[f"y{c}"] = z[f"{tag}_y{c}"]
            o[f"boot{c}"] = z[f"{tag}_boot{c}"]
            o[f"n{c}"] = int(z[f"{tag}_n{c}"])
    return o


def cat_yrange(o):
    """该类别曲线的值域（曲线 + 95% 带），供三张共用同一根 y 轴时求并集。"""
    lo, hi = np.inf, -np.inf
    for c in (1, 2, 3):
        boot = o[f"boot{c}"]
        if boot is not None and len(boot):
            l, h = np.percentile(boot, [2.5, 97.5], axis=0)
            lo, hi = min(lo, l.min()), max(hi, h.max())
        lo, hi = min(lo, o[f"y{c}"].min()), max(hi, o[f"y{c}"].max())
    return lo, hi


def pad_ylim(lo, hi, head=0.38, foot=0.10):
    """顶部留 head 倍值域给图例，底部留 foot 倍值域免得最低 y 刻度与第一个 x 刻度相叠。"""
    rng = hi - lo
    return lo - foot * rng, hi + head * rng


def draw_cat(ax, o, tag, ylabel, legend_x=0.04, legend_y=1.0, n_xticks=5,
             short_labels=False, ylim=None, handlelen=1.7):
    """ylim 给定时（三张共用一根 y 轴）不再按本面板数据各自伸缩。"""
    labs = CATLAB_SHORT[tag] if short_labels else CATLAB[tag]
    lo_all, hi_all = np.inf, -np.inf
    for c in (1, 2, 3):
        col, dash = STYLE3[c]
        grey = o[f"n{c}"] < MIN_N
        boot = o[f"boot{c}"]
        if boot is not None and len(boot):
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            ax.fill_between(o["grid"], lo, hi, color=C_GREY if grey else col,
                            alpha=0.10 if grey else 0.15, lw=0)
            lo_all, hi_all = min(lo_all, lo.min()), max(hi_all, hi.max())
        ax.plot(o["grid"], o[f"y{c}"], color=C_GREY if grey else col,
                lw=1.8 * 1.4, ls=(0, (1, 2)) if grey else dash,
                label=labs[c - 1] + (" (n < 100)" if grey else ""))
        lo_all, hi_all = min(lo_all, o[f"y{c}"].min()), max(hi_all, o[f"y{c}"].max())

    # 顶部留白给三行图例（0630 参考图同样如此：图例压在上方空白里，不遮曲线）；
    # 底部留一点，免得最低的 y 刻度正好卡在左下角、与第一个 x 刻度文字叠在一起
    if ylim is None:
        ax.set_ylim(*pad_ylim(lo_all, hi_all))
    else:
        ax.set_ylim(*ylim)

    ax.set_xlabel("SSM (m$^3$ m$^{-3}$)", fontsize=FS)
    if ylabel:
        ax.set_ylabel("TC (Mg C ha$^{-1}$)", fontsize=FS)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(n_xticks))
    style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=FS_S, ncol=1,
              handlelength=handlelen, labelspacing=0.15, borderaxespad=0.2,
              bbox_to_anchor=(legend_x, legend_y))


# ------------------------------------------------------------------ 画布填充
def _content_margins(fig, rect):
    """axes 矩形到内容外沿的距离（左, 右, 下, 上；英寸）。

    `fig.get_tightbbox()` 的返回值就是**英寸**制，且包含刻度值、轴名、旋转过的
    刻度标签——不裁切保存时，这些文字的外沿才是画面上真正的边界。
    """
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    fw, fh = fig.get_size_inches()
    x0, y0 = rect[0] * fw, rect[1] * fh
    return (x0 - bb.x0, bb.x1 - (x0 + rect[2] * fw),
            y0 - bb.y0, bb.y1 - (y0 + rect[3] * fh))


def fit_rect(draw, cache, tab, pad=PAD_IN, iters=4, start=(0.2, 0.2, 0.6, 0.6)):
    """反算 axes 矩形，使内容填满 SZ_P12、四边只留 pad 英寸。

    字是绝对字号，画布放大后字不跟着变大——"填充"只能靠放大绘图框。
    直接解方程不行：刻度定位器会随框的大小改刻度个数，边距跟着变，故用不动点
    迭代（量边距 → 重算矩形 → 再量），4 轮收敛到 0.01 in 以内。
    六个区取各边**最大值**，同一张面板六个区共用一套矩形；Panel1 与 Panel2
    各算一套（Panel1 右侧多一根 SSM 轴，边距本来不同），**画布尺寸两张相同**、
    绘图框各自填满自己的画布。
    """
    fw, fh = SZ_P12
    rect = list(start)
    for _ in range(iters):
        ml = mr = mb = mt = 0.0
        for code in m46.CODES:
            d, _lvl = cache[code]
            fig = plt.figure(figsize=SZ_P12)
            ax = fig.add_axes(rect)
            draw(ax, d, code, tab)
            m = _content_margins(fig, rect)
            plt.close(fig)
            ml, mr = max(ml, m[0]), max(mr, m[1])
            mb, mt = max(mb, m[2]), max(mt, m[3])
        rect = [(pad + ml) / fw, (pad + mb) / fh,
                (fw - 2 * pad - ml - mr) / fw, (fh - 2 * pad - mb - mt) / fh]
    return rect, (ml, mr, mb, mt)


# ------------------------------------------------------------------ 单区三联
def draw_zone_panels(code, d, tab, lvl, rect1=(0.2, 0.2, 0.6, 0.6),
                     rect2=(0.2, 0.2, 0.6, 0.6), lims=None):
    """每区三张单独文件：Panel1 / Panel2 / Panel3-5（300 dpi）。

    rect1 / rect2 由 main() 预先调 fit_rect() 算好（同一套用到六个区）；
    lims = (TC 轴范围, SSM 轴范围)，六区共用，见 p1_common_limits()。
    """
    # Panel1 / Panel2 同一画布、不裁切 → 两张成品像素尺寸必然相同
    fig = plt.figure(figsize=SZ_P12)
    ax = fig.add_axes(rect1)
    draw_p1(ax, d, code, ylim_l=(lims or (None, None))[0],
            ylim_r=(lims or (None, None))[1])
    savefig(fig, os.path.join(OUT, f"{code}_Panel1.png"), dpi=300, facecolor="white")
    savefig(fig, os.path.join(OUT, f"{code}_Panel1.pdf"), facecolor="white")
    plt.close(fig)

    fig = plt.figure(figsize=SZ_P12)
    ax = fig.add_axes(rect2)
    draw_p2(ax, code, tab)
    savefig(fig, os.path.join(OUT, f"{code}_Panel2.png"), dpi=300, facecolor="white")
    savefig(fig, os.path.join(OUT, f"{code}_Panel2.pdf"), facecolor="white")
    plt.close(fig)

    # 三张共用一个 y 轴：按三类曲线的并集定 ylim，只在最左写 y 轴名与刻度值
    objs = [load_cat(code, tag) for _, tag in TAGS]
    ys = [cat_yrange(o) for o in objs]
    ylim = pad_ylim(min(a for a, _ in ys), max(b for _, b in ys))
    fig, axes = plt.subplots(1, 3, figsize=SZ_P35)
    for j, ((tgt, tag), o) in enumerate(zip(TAGS, objs)):
        draw_cat(axes[j], o, tgt, ylabel=(j == 0), legend_x=0.04, ylim=ylim)
        if j:
            axes[j].tick_params(labelleft=False)
    # w_pad 是"多少倍字号"的间距；a4/a5 已无左侧刻度值，只需留一点点缝
    fig.tight_layout(w_pad=0.1)
    stem = f"{code}_{STAGE[lvl]}_Panel3-5"
    savefig(fig, os.path.join(OUT, stem + ".png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    savefig(fig, os.path.join(OUT, stem + ".pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 合图
def draw_composite(tab, cache, lims=None):
    fig = plt.figure(figsize=SZ_COMP)
    outer = fig.add_gridspec(2, 3, left=0.045, right=0.985, top=0.935,
                             bottom=0.05, wspace=0.22, hspace=0.30)

    for i, code in enumerate(m46.CODES):
        r, c = divmod(i, 3)
        d, lvl = cache[code]
        # 8 列：上行 a1 占 0–2、a2 占 5–7，中间空 2 列当排水沟，
        # 专门留给 a1 的右轴刻度与 a2 的左轴名；下行三张各占 2 列、间隔 1 列。
        inner = outer[r, c].subgridspec(2, 8, height_ratios=[1.45, 1.0],
                                        hspace=0.68, wspace=0.45)
        ax1 = fig.add_subplot(inner[0, 0:3])
        ax2 = fig.add_subplot(inner[0, 5:8])
        # 下行三张单独排一套 1×3：上行 8 列里的空列是给 a1 右轴与 a2 左轴名留的，
        # 下行没有这个问题，用更小的 wspace（2026-10-25 用户要求缩小间距）
        bot = inner[1, :].subgridspec(1, 3, wspace=0.04)
        ax3 = fig.add_subplot(bot[0, 0])
        ax4 = fig.add_subplot(bot[0, 1])
        ax5 = fig.add_subplot(bot[0, 2])

        # 合图里 a1 只有 4 in 宽，stage 名放不平 —— 竖排（单图 15°）；
        # 左右轴与单区 Panel1 用同一套公共范围，六区 a1 之间可直接比读数
        draw_p1(ax1, d, code, right_label=False, rot=90, legend_x=0.20,
                ylim_l=(lims or (None, None))[0],
                ylim_r=(lims or (None, None))[1])
        # 合图里 a2 的图例要躲开面板标号，故下移到 0.84（单图仍在最上）
        draw_p2(ax2, code, tab, legend_y=0.84)
        # 三张共用一个 y 轴（同单区联图）：ylim 取三类曲线并集，只在最左标刻度。
        # 头部留白加到 0.55：合图里这三张只有 ~2.7 in 高、图例 21 pt 有三行，
        # 0.38 会让第三行压在曲线上（d4/d5 尤其明显）。
        cats = [load_cat(code, tag) for _, tag in TAGS]
        ys = [cat_yrange(o) for o in cats]
        ylim = pad_ylim(min(a for a, _ in ys), max(b for _, b in ys), head=0.55)
        for j, (ax, (tgt, tag), o) in enumerate(zip((ax3, ax4, ax5), TAGS, cats)):
            draw_cat(ax, o, tgt, ylabel=(j == 0),
                     legend_x=0.26, legend_y=0.99, n_xticks=3,
                     short_labels=True, ylim=ylim, handlelen=0.9)
            if j:
                ax.tick_params(labelleft=False)

        for ax, lab in zip((ax1, ax2, ax3, ax4, ax5),
                           ["%s1" % "abcdef"[i], "%s2" % "abcdef"[i],
                            "%s3" % "abcdef"[i], "%s4" % "abcdef"[i],
                            "%s5" % "abcdef"[i]]):
            panel_letter(ax, lab)

        # 灰色区名横幅
        b1 = ax1.get_position()
        b2 = ax2.get_position()
        y_top = max(b1.y1, b2.y1) + 0.004
        fig.patches.append(Rectangle((b1.x0 - 0.012, y_top), b2.x1 - b1.x0 + 0.024,
                                     0.028, transform=fig.transFigure,
                                     facecolor="0.82", edgecolor="0.62",
                                     lw=0.6, zorder=0))
        fig.text((b1.x0 + b2.x1) / 2.0, y_top + 0.014, code,
                 ha="center", va="center", fontsize=FS_ZONE, zorder=1)

        # 绿色阶段名（下行三张之上）
        b3, b5 = ax3.get_position(), ax5.get_position()
        fig.text((b3.x0 + b5.x1) / 2.0, b3.y1 + 0.008, STAGE[lvl],
                 ha="center", va="bottom", fontsize=FS_STG,
                 color=C_STAGE_LAB)

    for ext in ("png", "pdf"):
        savefig(fig, os.path.join(OUT, f"Fig5_0630style.{ext}"), dpi=300 if ext == "png" else None,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": FS,
                         "axes.linewidth": 0.9, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    tab = pd.read_csv(os.path.join(F5, "fig5_hsp_primary.csv"))
    cache = {}
    for code in m46.CODES:
        d = m46.load_zone(code)
        lvl = m46.pick_stage(code, tab)
        cache[code] = (d, lvl)
        print(f"{code}: selected stage = {STAGE[lvl]}", flush=True)

    # 六区 Panel1 的左右 y 轴各用一套公共范围（同一根轴才能跨区比读数）
    lims = p1_common_limits(cache)
    print("Panel1 common ylim: TC %s  SSM %s" % (lims[0], lims[1]), flush=True)

    # Panel1 / Panel2 的 axes 矩形按实际文字外沿反算（见 fit_rect）：两张画布
    # 尺寸相同，各自的内容都填满画布
    rect1, m1 = fit_rect(lambda ax, d, code, t: draw_p1(ax, d, code, ylim_l=lims[0],
                                                        ylim_r=lims[1]), cache, tab)
    rect2, m2 = fit_rect(lambda ax, d, code, t: draw_p2(ax, code, t), cache, tab)
    for name, r, m in (("Panel1", rect1, m1), ("Panel2", rect2, m2)):
        print("%s rect=[%.3f, %.3f, %.3f, %.3f]  content=%.2f x %.2f in  margins L%.2f R%.2f B%.2f T%.2f"
              % (name, r[0], r[1], r[2], r[3], r[2] * SZ_P12[0], r[3] * SZ_P12[1],
                 m[0], m[1], m[2], m[3]), flush=True)

    draw_composite(tab, cache, lims)
    for code in m46.CODES:
        d, lvl = cache[code]
        draw_zone_panels(code, d, tab, lvl, rect1, rect2, lims)
        print("  panels written:", code, flush=True)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
