# -*- coding: utf-8 -*-
"""S56 — 把正文 Fig. 2–5 的每个子面板单独导出一份 PNG + PDF。

为什么这样做
------------
不复制、不重算：本脚本 import `s60_fig3_zone_stage` / `s45_fig4_shap` /
`s46_fig5_tc_ssm` / `s52_fig2_height_curves`，直接调用它们 `main()` 里用的**同一个**绘图函数
（`panel_zoom`、`panel_stage`、`draw_zone`、`draw_p1`、`draw_p2`、`draw_cat`、
`draw_cell`）。所以每张子图与合图同源同参数，只是画布大小不同。

重构后三个合图仍逐字节可复现（2026-10-23 实测）：
    Fig2_panels_current.png  md5 36d75c7e…（重构前后相同）
    Fig4_shap_bubbles.png    md5 77ffe888…（同上）
    Fig5_tc_ssm.png          md5 e073d1bc…（同上）
Fig3 的 `s60` 未改动（其面板函数本来就是独立的）。

输出（`out/figures/panels/`）
---------------------------
    Fig2_a_map.png                      Fig. 2 面板 a —— **位图裁切，不可重算**
    Fig2_b1_CTZ_GSL.png/.pdf … g3       18 张（b–g × GSL/SOS/EOS）
    Fig3_a_zone-GSL … Fig3_i_TZ         9 张
    Fig4_a_CTZ … Fig4_f_TZ              6 张
    Fig5_a1_CTZ_TC-SSM-by-stage … f5    30 张（6 区 × 5 列）

关于 `Fig2_a_map.png`
--------------------
Fig. 2 面板 a（六区地图 + 各区 stage 面积占比）没有任何脚本重算过，现存唯一
来源是投稿包 `manuscript_0720.docx` 里 `word/media/image1.jpeg` 的位图。本脚本
按固定像素框 (44, 90, 2364, 1822) 裁出该面板，**不描摹、不改数值**。裁切框用
面板 a 的黑色外框定位（上框 y=94–97，下框 y=1814–1817），图片尺寸断言为
2418 × 2793，若投稿包换了图会直接报错而不是静默裁错。
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

# ---- 每个模块 import 时都会设置自己的 rcParams；逐个快照，画图前还原 ----
import s60_fig3_zone_stage as m43      # S60：Fig. 3 版式照两张旧图（原 s43 已被取代）
RC3 = dict(plt.rcParams)
import s45_fig4_shap as m45
RC4 = dict(plt.rcParams)
import s46_fig5_tc_ssm as m46
RC5 = dict(plt.rcParams)
import s52_fig2_height_curves as m52
RC2 = dict(plt.rcParams)

OUT = os.path.join(REV_ROOT, "out")
FIG = os.path.join(OUT, "figures")
PANELS = os.path.join(FIG, "panels")
os.makedirs(PANELS, exist_ok=True)

# Fig. 4 三组因子的下括号（与 s45.main() 的 GROUPS 一致）
GROUPS = [(0, 6, "Climate (7)"),
          (7, 8, "Geo-position (2)"),
          (9, 11, "Terrain (3)")]

FIG2_DOCX = os.path.join(REV_ROOT, os.pardir, os.pardir, "manuscript_0720.docx")
FIG2_MEDIA = "word/media/image1.jpeg"
FIG2_CROP = (44, 90, 2364, 1822)     # left, upper, right, lower（含面板外框）
FIG2_RAW_SHAPE = (2418, 2793)        # (width, height)

METRIC_TAG = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}


def save(fig, stem):
    path_png = os.path.join(PANELS, stem + ".png")
    path_pdf = os.path.join(PANELS, stem + ".pdf")
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)
    return path_png


# ------------------------------------------------------------------ Fig. 2
def export_fig2a():
    """面板 a：从投稿包的 Fig. 2 位图里裁出地图 + 占比柱（不可重算）。"""
    from PIL import Image
    with zipfile.ZipFile(FIG2_DOCX) as z:
        raw = z.read(FIG2_MEDIA)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    assert im.size == FIG2_RAW_SHAPE, (
        "manuscript_0720.docx 的 Fig. 2 位图尺寸变了：%s（预期 %s）"
        % (im.size, FIG2_RAW_SHAPE))
    crop = im.crop(FIG2_CROP)
    out = os.path.join(PANELS, "Fig2_a_map.png")
    crop.save(out, dpi=(600, 600))
    print("  Fig2_a_map.png  %s px  (裁自 %s)" % (crop.size, FIG2_MEDIA))
    return out


def export_fig2():
    plt.rcParams.update(RC2)
    paths = [export_fig2a()]
    for zone, letter in zip([z for z, _ in m52.ZONES], m52.LETTERS):
        p = pd.read_pickle(os.path.join(m52.PREP, zone + ".pkl"))
        p = p.loc[p.keep_frac]
        for i, (col, mlabel) in enumerate(m52.METRICS):
            fig, ax = plt.subplots(figsize=(2.25, 1.75))
            m52.draw_cell(ax, p, zone, i, letter, col, mlabel, rows_out=None)
            ax.set_title("%s · %s" % (zone, METRIC_TAG[col]), fontsize=6.4, pad=3)
            if ax.get_yticks().size:
                ax.set_ylabel(mlabel, fontsize=5.6, labelpad=1)
            stem = "Fig2_%s%d_%s_%s" % (letter, i + 1, zone, METRIC_TAG[col])
            paths.append(save(fig, stem))
        del p
    return paths


# ------------------------------------------------------------------ Fig. 3
def export_fig3():
    plt.rcParams.update(RC3)
    # RC3 是 matplotlib 默认值：s60 的 Arial 只在 main() 里设，import 时并未生效，
    # 不显式指定的话单图会落到 DejaVu Sans。字体与 PDF 嵌入方式跟合图对齐。
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    data = m43.load()
    paths = []
    # 单图导出不画面板标号（a–c）与图例：标号和图例只在合图 Fig3_phenology 里出现
    for key, ylab, stem in (
            ("GSL", "GSL", "Fig3_a_zone-GSL"),
            ("greenup", "SOS - Vernal Equinox", "Fig3_b_zone-SOS"),
            ("dormancy", "EOS - Autumnal Equinox", "Fig3_c_zone-EOS")):
        fig, ax = plt.subplots(figsize=(3.3, 2.5))
        m43.panel_zoom(ax, data, key)
        ax.set_ylabel(ylab)
        paths.append(save(fig, stem))

    # d–i：tag 传空串 → panel_stage 不写 "d  CTZ"；也不再另加区名标题
    for i, z in enumerate(m43.ORDER):
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        m43.panel_stage(ax, data[z], z, "")
        paths.append(save(fig, "Fig3_%s_%s" % ("defghi"[i], z)))
    return paths


# ------------------------------------------------------------------ Fig. 4
def _fig4_legends(fig):
    cax = fig.add_axes([0.16, 0.145, 0.32, 0.017])
    sm = plt.cm.ScalarMappable(cmap=m45.CMAP,
                               norm=plt.Normalize(-m45.VMAX, m45.VMAX))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      format=matplotlib.ticker.FuncFormatter(lambda v, _: "%g" % v))
    cb.set_ticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cax.set_xlabel("Mean signed SHAP (days)", fontsize=7.5, labelpad=2)

    lax = fig.add_axes([0.52, 0.070, 0.20, 0.095])
    lax.set_xlim(0, 1); lax.set_ylim(0, 1); lax.axis("off")
    lax.text(0.5, 0.95, "Mean |SHAP| (impact ratio)", ha="center", va="top",
             fontsize=7)
    for i, v in enumerate([0.05, 0.10, 0.20, 0.40]):
        xx = 0.13 + i * 0.24
        lax.scatter(xx, 0.38, s=v * m45.S_PER_UNIT, c="0.75",
                    edgecolors="0.45", linewidths=0.25)
        lax.text(xx, 0.02, "%.2f" % v, ha="center", va="bottom", fontsize=6.3)

    # 2026-10-26（LOG S91）：与主图一致，取消 R² 实心/空心图例 ——
    # 84 个模型全部上色，图面不再编码 R²。


def export_fig4():
    plt.rcParams.update(RC4)
    from matplotlib.transforms import blended_transform_factory
    cells = m45.collect()
    rows_of = {}
    for z in m45.ZONES:
        rows_of[z] = sorted({k[1] for k in cells if k[0] == z}, reverse=True)

    xticks = [g * (12 + m45.GAP) + j + 0.5 for g in range(3) for j in range(12)]
    xmax = 3 * 12 + 2 * m45.GAP
    paths = []
    for bi, z in enumerate(m45.ZONES):
        lvls = rows_of[z]
        nr = len(lvls)
        fig = plt.figure(figsize=(11.2, 1.05 * nr + 2.0))
        ax = fig.add_axes([0.105, 0.50, 0.80, 0.38])
        m45.draw_zone(ax, z, cells, lvls)
        ax.set_xticks(xticks)
        ax.set_xticklabels(m45.DISPLAY * 3, rotation=45, ha="right", fontsize=6.6)
        ax.set_ylabel("%s: %s" % ("abcdef"[bi], z), fontsize=9.5,
                      fontweight="bold", labelpad=6)
        for gi, (_, name) in enumerate(m45.TARGETS):
            ax.text(gi * (12 + m45.GAP) + 6, nr + 0.16, name, ha="center",
                    va="bottom", fontsize=9.5, fontweight="bold")

        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for gi, (j0, j1, lab) in enumerate(GROUPS):
            for g in range(len(m45.TARGETS)):
                off = g * (12 + m45.GAP)
                ax.plot([off + j0 + 0.25, off + j1 + 0.75], [-0.42, -0.42],
                        transform=tr, color="0.35", lw=0.8, clip_on=False)
            # 三组标签错行：Geo-position 与 Terrain 的中心只差 2.5 列，
            # 同一行会重叠（合图里靠"只写在第一块下"避开，单图没有这个余地）
            ax.text((j0 + j1 + 1) / 2.0, -0.50 - 0.085 * gi, lab, transform=tr,
                    ha="center", va="top", fontsize=7, color="0.35")
        _fig4_legends(fig)
        paths.append(save(fig, "Fig4_%s_%s" % ("abcdef"[bi], z)))
    return paths


# ------------------------------------------------------------------ Fig. 5
COLS = [(1, "TC-SSM-by-stage", "TC and SSM by stage"),
        (2, "TC-SSM-curves", "TC–SSM by stage"),
        (3, "GSL-groups", "GSL groups"),
        (4, "SOS-groups", "SOS groups"),
        (5, "EOS-groups", "EOS groups")]


def export_fig5():
    plt.rcParams.update(RC5)
    tab = pd.read_csv(os.path.join(m46.F5, "fig5_hsp_primary.csv"))
    paths = []
    for r, code in enumerate(m46.CODES):
        letter = "abcdef"[r]
        d = m46.load_zone(code)
        lvl = m46.pick_stage(code, tab)
        res = m46.cat_curves(code, d, lvl, tab)

        for col, slug, title in COLS:
            fig, ax = plt.subplots(figsize=(3.0, 2.55))
            if col == 1:
                m46.draw_p1(ax, d, right_label=True)
            elif col == 2:
                m46.draw_p2(ax, code, tab)
            else:
                m46.draw_cat(ax, res[m46.TARGETS[col - 3][1]], 0)
            if col == 2:
                hs = [Line2D([], [], color=m46.CS[l], lw=1.4, label=m46.STAGE[l])
                      for l in range(1, 6)]
                ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                          fontsize=6, frameon=False, title="Forest stage",
                          title_fontsize=6, handlelength=1.5)
            elif col >= 3:
                tgt, tag = m46.TARGETS[col - 3]
                labs = m46.CATLAB[tgt]
                o = res[tag]
                hs = [Line2D([], [], color=m46.CC[c], lw=1.4, label=labs[c - 1])
                      for c in (1, 2, 3)]
                if any(o.get("n%d" % c, 0) < m46.MIN_N for c in (1, 2, 3)):
                    hs.append(Line2D([], [], color="0.6", ls=":", lw=1.1,
                                     label="n < 100 (not interpreted)"))
                ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                          fontsize=6, frameon=False, title="Class", title_fontsize=6,
                          handlelength=1.5)
            ax.set_title("%s%d  %s\n%s" % (letter, col, code, title),
                         fontsize=7.2, pad=4)
            paths.append(save(fig, "Fig5_%s%d_%s_%s" % (letter, col, code, slug)))
        print("  Fig5 row %s (%s) done, %d panels" % (letter, code, len(COLS)))
        del d, res
    return paths


def main():
    print("Fig. 2 …")
    p2 = export_fig2()
    print("Fig. 3 …")
    p3 = export_fig3()
    print("Fig. 4 …")
    p4 = export_fig4()
    print("Fig. 5 …")
    p5 = export_fig5()

    allp = p2 + p3 + p4 + p5
    print("\n%d 个文件写入 %s" % (len(allp), PANELS))
    print("  Fig.2 %d  Fig.3 %d  Fig.4 %d  Fig.5 %d"
          % (len(p2), len(p3), len(p4), len(p5)))

    with open(os.path.join(PANELS, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("# 正文 Fig. 2–5 子图清单\n\n")
        fh.write("由 `scripts/s56_export_main_panels.py` 生成；绘图函数与合图共用，"
                 "尺寸不同。\n\n")
        fh.write("- `Fig2_a_map.png`：从 `manuscript_0720.docx` 的 "
                 "`word/media/image1.jpeg` 裁切（位图，不可重算）。\n")
        fh.write("- 其余子图均为数据重绘（300 dpi PNG + 矢量 PDF）。\n\n")
        for p in allp:
            fh.write("- `%s`\n" % os.path.basename(p))


if __name__ == "__main__":
    main()
