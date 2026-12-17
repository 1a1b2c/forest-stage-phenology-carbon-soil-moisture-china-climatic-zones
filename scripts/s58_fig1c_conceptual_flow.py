# -*- coding: utf-8 -*-
"""S58 — Fig. 1c：TC–SSM 分析流程条（精简版）。

0716 稿的 Fig. 1 是三段技术路线图，末端写 "Carbon-Water dynamic coupling"，
被 R2-8 / R3 系列质疑把储量关联说成通量耦合。改版后 Fig. 1c 换成
STRATIFY → CLASSIFY → FIT → COMPARE 四步，末端明确写 "not a flux"。

本脚本只负责版式，不含任何数值计算。所有文字都能在正文找到出处（小节号按 1103 稿）：
  30 strata            → §3.1（90 个 zone × stage × metric 组合 = 30 × 3）
  6 climatic zones × 5 stages → §2.2
  μ ± 1 SD             → §2.7 式(3)–(5)；Fig. 5 图注 "< mean − 1 SD, mean ± 1 SD, > mean + 1 SD"
  shortened / advanced → §2.7 式(3)(5) 与 Fig. 1 图注
  extended / delayed   → §2.7 式(3)(5) 与 Fig. 1 图注
  TC = SOC + AGBC + BGBC、Mg C ha⁻¹ → §2.7 式(2)；摘要
  SSM 0–50 mm、m³ m⁻³  → 术语表；§2.7；Fig. 5 / Fig. S7 轴标签
  B = 200、50 km 块    → Fig. 5 图注
  height / slope / shape / peak position → §2.7 首段；§3.4 第二、三段
    height 取审稿人 R2-8 的原词，对应正文 §3.4 的 "the fitted level"
  peak position: interior SSM max → §2.7「peak position, the SSM level at which
    fitted TC is highest」；interior 这一限定来自 §3.4（曲率多数不可分辨，只有 PZ
    出现 interior maximum），即落在共同区间边缘的极大不报峰位
  classes in the highest-TC stage → §2.7「we compared curves among the
    shortened/advanced, normal and extended/delayed categories … Comparisons were
    made within the stage with the highest fitted TC that met the sample-size
    requirement for class comparison」；§3.4 六个区都落在 overmature。
    主语必须写 classes，否则该行会被读成「比阶段」。不写 per zone：分区已由
    第 1 列 6 climatic zones × 5 stages 给定，且六区同落 overmature
  共同区间              → §2.7「over the SSM range common to all three classes
    … the intersection of the three classes' 2nd–98th percentiles」；Fig. 5 图注

成品宽度 7.5 in（AFM 双栏满幅），300 dpi → PNG 2250 px。
SVG 用 svg.fonttype = "none"，文字在 Illustrator / Inkscape 里可直接编辑。

输出：out/figures/Fig1c_flow.{png,pdf,svg}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans",
                     "svg.fonttype": "none",
                     "savefig.dpi": 300})

W, H = 1600, 380
INCH = 7.5                       # 成品宽度；1 数据单位 = 7.5/1600 in = 0.3375 pt

HEAD = ["1  STRATIFY", "2  CLASSIFY", "3  FIT", "4  COMPARE"]
EDGE = ["#4C9C32", "#2E86AB", "#A88700", "#E76F51"]
FILL = ["#EAF4E4", "#E5F0F7", "#FFF6DA", "#FBE7E1"]

# 每列正文。(符号, 说明) 的行左右分栏对齐，其余按普通行左对齐
BODY = [
    ["6 climatic zones × 5 stages",
     "= 30 strata",
     "",
     "TC = SOC + AGBC + BGBC",
     "TC: Mg C ha⁻¹",
     "SSM: m³ m⁻³"],
    ["GSL, SOS, EOS per stratum",
     "split by μ ± 1 SD",
     "",
     ("< μ−σ", "shortened / advanced"),
     ("μ±σ", "normal"),
     ("> μ+σ", "extended / delayed")],
    ["TC–SSM LOWESS",
     "per category",
     "",
     "200 block-bootstrap resamples",
     "50 km blocks → 95% CI"],
    ["height · slope · shape",
     "peak position: interior SSM max",
     "",
     "classes in the highest-TC stage",
     "over common SSM range"],
]

X0, BW, GAP = 22, 372, 30
HY, HH = 14, 46
BY, BH = 74, 178
LINE = 27


def main():
    fig = plt.figure(figsize=(INCH, INCH * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    xs = [X0 + i * (BW + GAP) for i in range(4)]

    for i, (x, head, edge, fill) in enumerate(zip(xs, HEAD, EDGE, FILL)):
        ax.add_patch(FancyBboxPatch((x, H - HY - HH), BW, HH,
                                    boxstyle="round,pad=0,rounding_size=8",
                                    fc=edge, ec=edge, lw=0))
        ax.text(x + BW / 2, H - HY - HH / 2, head, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

        ax.add_patch(FancyBboxPatch((x, H - BY - BH), BW, BH,
                                    boxstyle="round,pad=0,rounding_size=8",
                                    fc=fill, ec=edge, lw=0.9))
        y = H - BY - 26
        for item in BODY[i]:
            if isinstance(item, tuple):
                ax.text(x + 92, y, item[0], fontsize=6.8, color="#2B2B2B", ha="right")
                ax.text(x + 112, y, item[1], fontsize=6.8, color="#2B2B2B")
            elif item:
                ax.text(x + 16, y, item, fontsize=6.8, color="#2B2B2B")
            y -= LINE

        if i < 3:
            ax.add_patch(FancyArrowPatch((x + BW + 4, H - HY - HH / 2),
                                         (xs[i + 1] - 5, H - HY - HH / 2),
                                         arrowstyle="-|>,head_width=2.6,head_length=5",
                                         lw=2.0, color="#555555",
                                         shrinkA=0, shrinkB=0))

    # 末端结论框：两行，避免把整句压到框外
    oy = 46
    ax.add_patch(FancyBboxPatch((xs[3], oy), BW, 58,
                                boxstyle="round,pad=0,rounding_size=8",
                                fc=EDGE[3], ec=EDGE[3], lw=0))
    ax.text(xs[3] + BW / 2, oy + 42, "TC–SSM association",
            ha="center", va="center", fontsize=8.6, fontweight="bold",
            color="white")
    ax.text(xs[3] + BW / 2, oy + 19, "(not a flux)",
            ha="center", va="center", fontsize=7.4, color="white")
    ax.add_patch(FancyArrowPatch((xs[3] + BW / 2, H - BY - BH - 2),
                                 (xs[3] + BW / 2, oy + 62),
                                 arrowstyle="-|>,head_width=2.6,head_length=5",
                                 lw=2.0, color="#555555", shrinkA=0, shrinkB=0))

    ax.text(X0, 12,
            "TC, total carbon storage; SSM, surface soil moisture (0–50 mm); "
            "LOWESS, locally weighted scatterplot smoothing; CI, confidence interval.",
            fontsize=5.6, color="#666666", va="bottom")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, "Fig1c_flow.%s" % ext),
                    facecolor="white")
    print("saved Fig1c_flow.{png,pdf,svg}")


if __name__ == "__main__":
    main()
