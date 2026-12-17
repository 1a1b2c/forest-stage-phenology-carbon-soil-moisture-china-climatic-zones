# -*- coding: utf-8 -*-
"""S61 — 按 2025-04 旧版气泡图格式重出 Fig. 4：每区 × 每指标一张 5×12 气泡网格。

**版式来源（用户 2026-10-25 指定）**
    `出图/热力图/热点图2/`
    源码 `中国气候区-林龄/林龄绘图/气泡图.py`
      · 每个 (zone, phenology) 一张图；行 = Age Group，列 = 12 个因子
      · 每格一个 1×1 浅灰空心方框（lightgray, lw 0.5）
      · 气泡面积 ∝ 占比：s = contribution × 4000
      · 气泡颜色 = 有符号强度（−1…+1），cmap 红—浅黄—蓝
        （#ca0020 → #fffecb → #0571b0）
      · aspect equal、刻度线长 0、无图例
      · 旧版四边 spine 隐藏、顶部写指标名（`' GSL '`）。
        2026-10-25 用户要求：指标名去掉、四边改成黑色外边框、
        在 Lon 左侧加一条虚线分隔气候（7 项）与地理（Lon、Lat）
      · 行序：旧代码是 `sorted(阶段名)` 的字母序（自上而下 Young、Over-mature、
        Near-mature、Mature、Half-mature），**不是年龄序**，中间两行是反的。
        2026-10-25 用户要求改为「最上是 Over-mature，然后依次向下越年轻」，
        故 `rows_of()` 改按阶段编码升序（1 Young … 5 Over-mature），
        自下而上 Young→Over-mature，**图上自上而下 Over-mature → Mature →
        Near-mature → Half-mature → Young**。与投稿版合图（manuscript_0720
        的 image3）的 Over-mature 置顶一致；2025-04 的 `-` 版单图是 Young 置顶。

**只换数据**
    旧：`机器学习回归2/<区>/feature_analysis_<区>2.csv` 里每格的
        `(contribution, intensity)`。
    新：直接复用 `s45.collect()`（与 Fig4_shap_bubbles 同源）：
        占比 = `out/shap/shap_table_primary.csv` 的 `ratio_<factor>`；
        颜色 = `out/shap/shap_*.npz` 的 `shap.mean(axis=0)`（天）。
        落在 ±1 之外的按 ±1 截断（与 s45 相同，38/1008 个）。

**按用户 2026-10-25 / 10-26 的两项决定**
    1. **84 个已拟合单元全部上色**（2026-10-26，LOG S91）：R²_spatial 只作可靠性
       标注，不再按 0.45 分实心/空心；6 个未拟合组合（CTZ、TZ 的 Young）无行也无圈。
    2. **不带轴标签**（对应 热点图2 的 `_` 版）：不写 "Phenology-Factor"、
       "Age Group" 与刻度名，只留网格、气泡和标题。

输出（`out/figures/fig4_oldstyle/`）
    Fig4old_{ZONE}_{GSL|SOS|EOS}.png/.pdf     18 张（300 dpi）
    Fig4old_legend.png/.pdf                   大小 + 色标图例（对应 热点图2/图例.png）
"""
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

import s45_fig4_shap as m45

OUT = os.path.join(REV_ROOT, "out", "figures", "fig4_oldstyle")
os.makedirs(OUT, exist_ok=True)

# ---- 旧代码的三个常量 ----
CMAP_OLD = LinearSegmentedColormap.from_list(
    "red_yellow_blue",
    [(0.0, "#ca0020"), (0.49, "#fffecb"), (0.51, "#fffecb"), (1.0, "#0571b0")])
VMAX = 1.0
S_PER_UNIT = 4000.0          # 旧代码 s = contribution * 4000
CELL_EDGE = "lightgray"
BUBBLE_EDGE = "gray"
# R² < 0.45 的单元：2026-10-25 由全空心改为**半空心**（浅灰填充 + 灰边）。
# 用中性灰而不是色标颜色，避免读成"有方向、只是淡"。
HOLLOW_FACE = "0.82"
HOLLOW_EDGE = "0.45"

METRICS = [("growing", "GSL"), ("greenup", "SOS"), ("dormancy", "EOS")]

RC = {"font.family": "Arial", "font.size": 10, "axes.linewidth": 0.6,
      "pdf.fonttype": 42, "ps.fonttype": 42}

# 气候（7 项）与地理（Lon、Lat）之间的分界：画在 Lon 左侧那条格线上
SPLIT_X = m45.PICK.index("lon") - 0.5          # = 6.5

# 外框线宽，以及正好容纳它的 pad：savefig 的 tight 框只算到坐标轴 path，
# 线宽有一半在 path 外，所以 pad 取 lw/2（英寸）时，画面边界恰好是线宽外沿，
# 既不留白、也不裁掉线宽。spine 的 capstyle 是 projecting，四角不会漏白。
FRAME_LW = 3.0
FRAME_PAD = FRAME_LW / 2.0 / 72.0


def rows_of(cells, zone):
    """该区要画的行，按**年龄**升序返回（i 从 0 起自下而上画）。

    2026-10-25 用户要求「最上是 Over-mature，然后依次向下越年轻」，故用阶段编码
    1 Young … 5 Over-mature 升序，而不是旧代码的 `sorted(阶段名)` 字母序
    （那个顺序是 H/M/N/O/Y，中间 Mature 与 Near-mature 是反的）。
    CTZ、TZ 没有 Young，自然从 Half-mature 起。
    """
    return sorted({lv for (z, lv, tg) in cells if z == zone})


def draw_panel(cells, zone, target, metric, with_labels=False, stem=None):
    """with_labels=True 仅供示例图：恢复旧源码里被注释掉的刻度名与轴名
    （`气泡图.py` 中 `ax.set_xticklabels(x_labels, rotation=90)`、
    `ax.set_ylabel('Age Group')` 等四行是注释状态）。正式 18 张仍是裸网格。
    """
    lvls = rows_of(cells, zone)
    nx, ny = len(m45.PICK), len(lvls)
    fig, ax = plt.subplots(figsize=(nx * 0.6 + 4, ny * 0.6 + 2))

    # 背景网格（旧代码：每格一个浅灰空心方框）
    for x in range(nx):
        for y in range(ny):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False,
                                   edgecolor=CELL_EDGE, linewidth=0.5))

    n_solid = n_hollow = 0
    for i, lv in enumerate(lvls):
        key = (zone, lv, target)
        if key not in cells:
            continue
        ratios, signed, _ = cells[key]
        for j, p in enumerate(m45.PICK):
            k = m45.PRED.index(p)
            s = ratios[k] * S_PER_UNIT
            # 2026-10-26（LOG S91）：84 个模型一律上色，R² 不再分档
            ax.scatter(j, i, s=s,
                       c=[float(np.clip(signed[k], -VMAX, VMAX))],
                       cmap=CMAP_OLD, vmin=-VMAX, vmax=VMAX,
                       edgecolors=BUBBLE_EDGE, linewidths=0.1, zorder=3)
            n_solid += 1

    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(nx))
    ax.set_yticks(range(ny))
    if with_labels:
        # 本机 Arial 没有 U+2082（₂），直接写 "CO₂" 会掉字；改用 mathtext 下标，
        # 并把 mathtext.default 设成 regular（在 demo() 里），字形仍是 Arial。
        xlab = [d.replace("₂", "$_2$") for d in m45.DISPLAY]
        ax.set_xticklabels(xlab, rotation=90, fontsize=9)
        ax.set_yticklabels([m45.STAGE_LAB[v] for v in lvls], fontsize=9)
        ax.tick_params(axis="both", which="both", length=2.5, width=0.6)
        ax.set_xlabel("Phenology-Factor", fontsize=11, labelpad=4)
        ax.set_ylabel("Age Group", fontsize=11, labelpad=6)
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis="both", which="both", length=0)

    # 外边框（2026-10-25）：旧版四边 spine 全隐藏，现打开做整张网格的框
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(FRAME_LW)

    # 气候 / 地理分界虚线：压在气泡下面（zorder 1.5，格框 1、空心泡 2、实心泡 3）
    ax.axvline(SPLIT_X, color="0.25", lw=0.8, ls=(0, (4, 3)), zorder=1.5)

    # 不再写指标名标题（2026-10-25 用户要求去掉）

    fig.tight_layout()
    if stem is None:
        stem = os.path.join(OUT, "Fig4old_%s_%s" % (zone, metric))
    # 白边不要，但外框必须完整可见：pad = lw/2，画面的四条边就是线宽外沿。
    # 带刻度名的示例图例外：tight 框要一起装下左侧刻度与轴名，此时外框不再是
    # 画面边界，留一点常规白边即可。
    pad = 0.05 if with_labels else FRAME_PAD
    fig.savefig(stem + ".png", dpi=300, facecolor="white",
                bbox_inches="tight", pad_inches=pad)
    fig.savefig(stem + ".pdf", facecolor="white",
                bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    return n_solid, 0   # S91：不再有空心圈，第二位保留以兼容调用处


def draw_legend():
    """对应 热点图2/图例.png：左列灰色尺寸样点，右侧 ±1 色标。

    2026-10-25 用户要求在图上写明两列各是什么。措辞照图注原文：
    大小 = mean absolute SHAP value expressed as a share of the total
    attribution within each metric × stage model（无量纲，12 项合计为 1）；
    颜色 = mean signed SHAP value in days。原图（热点图2/图例.png）两列都没有
    名称，读者只能从图注反推，这里补上。
    """
    plt.rcParams.update(RC)
    vals = [0.45, 0.30, 0.15, 0.05, 0.01]
    fig = plt.figure(figsize=(3.8, 5.6))

    fig.text(0.30, 0.985, "Mean |SHAP|\n(share of attribution)",
             ha="center", va="top", fontsize=9)
    fig.text(0.745, 0.985, "Mean signed SHAP\n(days)",
             ha="center", va="top", fontsize=9)

    axL = fig.add_axes([0.02, 0.02, 0.55, 0.84])
    axL.set_xlim(0, 1)
    axL.set_ylim(0, 1)
    axL.axis("off")
    for i, v in enumerate(vals):
        y = 0.90 - 0.18 * i
        axL.scatter([0.28], [y], s=v * S_PER_UNIT, c="0.72",
                    edgecolors="0.45", linewidths=0.4, clip_on=False)
        axL.text(0.56, y, "%.2f" % v, fontsize=10, va="center", ha="left")

    cax = fig.add_axes([0.67, 0.05, 0.14, 0.82])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=CMAP_OLD,
                                          norm=Normalize(-VMAX, VMAX))
    cb.set_ticks(np.arange(-1.0, 1.01, 0.25))
    cb.ax.set_yticklabels(["%.2f" % t for t in np.arange(-1.0, 1.01, 0.25)])
    cb.ax.tick_params(labelsize=10)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "Fig4old_legend." + ext),
                    dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def demo(zone="WTZ", metric="GSL"):
    """单张示例图：与正式面板同一份数据、同一套气泡/外框/虚线，
    只额外写出横纵刻度名与轴名（`Fig4old_<ZONE>_<METRIC>_labelled.*`）。
    不进入 main() 的 18 张循环，也不会覆盖正式文件。
    """
    plt.rcParams.update(RC)
    plt.rcParams["mathtext.default"] = "regular"   # CO$_2$ 的 "2" 仍用 Arial
    cells = m45.collect()
    tg = {m: t for t, m in METRICS}[metric]
    stem = os.path.join(OUT, "Fig4old_%s_%s_labelled" % (zone, metric))
    a, b = draw_panel(cells, zone, tg, metric, with_labels=True, stem=stem)
    print("%s %s  rows=%d  solid=%d hollow=%d"
          % (zone, metric, len(rows_of(cells, zone)), a, b))
    print("saved to", stem + ".png/.pdf")


def main():
    plt.rcParams.update(RC)
    cells = m45.collect()
    tot_solid = tot_hollow = 0
    print("%-4s %-4s rows  solid hollow" % ("zone", "metric"))
    for z in m45.ZONES:
        for tg, metric in METRICS:
            a, b = draw_panel(cells, z, tg, metric)
            tot_solid += a
            tot_hollow += b
            print("%-4s %-4s %4d %6d %6d" % (z, metric, len(rows_of(cells, z)), a, b))
    draw_legend()
    assert (tot_solid, tot_hollow) == (84 * 12, 0), (tot_solid, tot_hollow)
    print("\ntotal coloured = %d cells (%d 泡); 空心 = %d（S91 起取消）"
          % (tot_solid // 12, tot_solid, tot_hollow))
    print("not fitted (no row) = 6 cells: CTZ/TZ 的 Young")
    print("saved to", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo()
    else:
        main()
