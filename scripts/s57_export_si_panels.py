# -*- coding: utf-8 -*-
"""S57 — 把 SI Fig. S1–S27 的每个子面板单独导出一份 PNG + PDF。

做法
----
不改任何一个 SI 出图脚本。本脚本 import 它们，然后在进程内把
`matplotlib.figure.Figure.savefig` 换成钩子：

    1. 照原样调用真正的 savefig —— 合图逐字节不变；
    2. 首次保存前，遍历 figure 里的坐标系，用
       `ax.get_tightbbox(renderer)` 换算成英寸框，
       以 `bbox_inches=<该框>` 把**同一次渲染**裁出来。

所以每个子图与合图同源同渲染，只是裁切框不同；不重算数据、不改样式。

matplotlib 3.5.2 的 `Axes` 没有 `get_subplotspec`，所以行列位置由
`ax.get_position()` 的 x0/y0 聚类得到；`fig.colorbar` 造出来的色标轴
用钩子记录下来并从裁切列表中剔除。

命名
----
    <合图名>_<面板键>.png / .pdf

面板键优先取「列标题 + 行标题」：列标题来自第 0 行的 `ax.set_title`，
行标题来自第 0 列的 `ax.set_ylabel`，只有当一个页面里它们**确实逐列/逐行不同**
时才用——同名标题（如 Fig. S26 两个面板都写 PLATEAU ZONE）不算区分信息，
此时退回该轴自己的 ylabel / xlabel。

Fig. S1 与 Fig. S2–S7 的行列标题画在 `fig.text` 上（不在坐标轴里，裁切取不到），
因此用脚本里的常量显式给出（`SEM`），面板字母从 `ax.texts` 里的 "a1".."f3" 读回。

输出
----
    out/figures/panels_si/   约 270 个 PNG + 同名 PDF，外加 README.md
    out/figures/panels_si/_manifest.csv

边界
----
* 合图里的 `fig.suptitle` / `fig.text` 脚注 / `fig.legend` 属于整页信息，
  不随子面板重复。单看子图时请以题注为准。
* Fig. S23 三个面板 sharey，第 2、3 个面板单独裁出时左侧 y 刻度不显示
  （合图里本来就只有第 1 个显示），这是 sharey 的固有行为，未做改动。
* Fig. S24、S25 的数据来自 s38：这里直接吃已存的
  `out/rf_primary/{m0m3_metrics.csv, importance_m0m3.csv, oof_residuals_primary.npz}`，
  **不重跑 84 个随机森林**。
* Fig. S27 用 `S39_SKIP_B=1` 复用 `out/terrain/r315_commonsupport_primary.csv`，
  只重跑廉价的匹配段。

用法
----
    python scripts/s57_export_si_panels.py              # 全部 10 步
    S57_ONLY=2,4 python scripts/s57_export_si_panels.py # 只重跑指定步
"""
import importlib
import os
import re
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure as mfigure
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT

OUT = os.path.join(REV_ROOT, "out")
FIG = os.path.join(OUT, "figures")
# S57_OUT 可把这一批子图写到别的目录（S70 只导出 SI 现行 S1–S5 时用），
# 不设时行为与原来完全一致。
PANELS = os.environ.get("S57_OUT") or os.path.join(FIG, "panels_si")
os.makedirs(PANELS, exist_ok=True)

ORIG_SAVEFIG = mfigure.Figure.savefig
ORIG_COLORBAR = mfigure.Figure.colorbar
CB_AXES = set()     # 色标轴的 id，不当作子面板
LOG = []            # (合图主名, 面板文件名)
SEM = {}            # 合图主名 -> (行标签表, 列标签表)
KNOWN = []          # 全部合图主名（用于回扫清单）
FAILED = []


# ------------------------------------------------------------------ 工具
def _import(name):
    """在干净默认值上 import 一个出图模块。

    每个 SI 脚本在模块级 `plt.rcParams.update(...)` 里写自己的样式。若按顺序
    直接 import，后面的快照会叠上前面的设置，画出来的合图与单独运行该脚本
    时不一致（实测 s41/s42/s37/s38/s39 的 PNG 会变）。所以每次 import 前先
    回到 matplotlib 默认值，使快照等价于「新进程里只 import 这一个脚本」。
    """
    plt.rcParams.update(matplotlib.rcParamsDefault)
    return importlib.import_module(name)


def _grid(axes):
    """按轴位置聚类出行列：y0 相同 = 同一行（上=0），x0 相同 = 同一列。"""
    ys = sorted({round(a.get_position().y0, 4) for a in axes}, reverse=True)
    xs = sorted({round(a.get_position().x0, 4) for a in axes})
    pos = {}
    for a in axes:
        b = a.get_position()
        pos[a] = (ys.index(round(b.y0, 4)), xs.index(round(b.x0, 4)))
    return pos


# 个别整页标题太长，截断后反而看不懂，直接给短名
ALIAS = {
    "Residual spatial autocorrelation (M0)": "M0-residual-autocorrelation",
    "Variable-group contribution: M0 (solid) vs M1 (hatched)":
        "group-contribution-M0-vs-M1",
    "Spatial-CV R² across model variants": "spatial-CV-R2",
}


def _clean(s, maxlen=48):
    s = str(s or "").strip()
    s = ALIAS.get(s, s)
    s = re.sub(r"\s*\(n\s*=\s*[^)]*\)", "", s)
    s = s.replace("$^{-1}$", "-1").replace("$^{-2}$", "-2")
    s = re.sub(r"[^0-9A-Za-z+\-\.]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-._")
    return s[:maxlen].strip("-._")


def _letter(ax):
    for t in ax.texts:
        s = t.get_text().strip()
        if re.fullmatch(r"[a-z]\d{1,2}", s):
            return s
    return ""


def _axes_ok(ax):
    if id(ax) in CB_AXES:                   # 色标
        return False
    if not ax.axison and not ax.texts:      # 整列无数据的空白轴
        return False
    return True


def _labels(ax, rc, byrc):
    """返回 (列标签, 行标签)；只有整页上逐列/逐行确实不同才算标签。"""
    r, c = rc

    # 列标签：本轴有标题就用本轴的；没有就借本列第 0 行的标题。
    # 单列页（如 Fig. S12 只剩一个指标）也照样带上标题，否则面板只有 stage，
    # 看不出画的是哪个指标。同名标题（Fig. S26 两列都写 PLATEAU ZONE）会在
    # 后面的重名处理里补 ylabel 区分。
    col_lab = ax.get_title().strip()
    if not col_lab:
        a0 = byrc.get((0, c))
        col_lab = a0.get_title().strip() if a0 is not None else ""

    row_ylabs = [a.get_ylabel().strip() for (_, cc), a in byrc.items() if cc == 0]
    row_ylabs = [t for t in row_ylabs if t]
    row_lab = ""
    if len(set(row_ylabs)) > 1:
        a0 = byrc.get((r, 0), ax)
        row_lab = a0.get_ylabel().strip()

    # s41 的列标题只写在第 0 行；若该列第 0 格是 "not modelled"（提前 continue），
    # 标题根本没设，合图里那列本来也没有表头。此时用列号兜底，保证文件名能区分
    # 画的是哪个指标列（只在有行标签的网格里这么做，单行图仍走轴标题）。
    if not col_lab and row_lab and len({cc for (_, cc) in byrc}) > 1:
        col_lab = "col%d" % (c + 1)
        # 若同页其余列标题恰好写成 GSL/SOS/EOS 中的两个，缺的那个就是本列——
        # 从图自己的表头推出来，不是另编的
        titled = {a.get_title().strip() for (rr, _), a in byrc.items()
                  if rr == 0}
        titled.discard("")
        miss = [t for t in ("GSL", "SOS", "EOS") if t not in titled]
        if len(miss) == 1 and titled and titled <= {"GSL", "SOS", "EOS"}:
            col_lab = miss[0]

    if not (col_lab or row_lab):
        col_lab = (ax.get_title().strip() or ax.get_xlabel().strip()
                   or ax.get_ylabel().strip())
    return col_lab, row_lab


def _name(ax, rc, byrc, stem):
    sem = SEM.get(stem)
    if sem:
        rows, cols = sem
        r, c = rc
        parts = []
        lt = _letter(ax)
        if lt:
            parts.append(lt)
        if c < len(cols):
            parts.append(cols[c])
        if r < len(rows):
            parts.append(rows[r])
        return "_".join(p for p in (_clean(x) for x in parts) if p)

    col_lab, row_lab = _labels(ax, rc, byrc)
    parts = [_clean(col_lab), _clean(row_lab)]
    return "_".join(p for p in parts if p)


# ------------------------------------------------------------------ 导出
def _shared_label_specs(ax, pos, byrc):
    """同列/同行唯一的那条轴标题，若本轴没有就照样补一份。

    合图里共享横轴的页只在最底一行写 xlabel、只在最左一列写 ylabel，
    裁成单图后那些行/列就没有轴标题。这里只在「同列（同行）非空标题恰好
    只有一种」时才补——Fig. S22 第 2 行是森林图、标题另有一条，就不补，
    免得把森林图的横轴名安到分区曲线上。文字与字号都取自图里已有的标题。

    返回 [("x"|"y", 文字, 字号)]。
    """
    r, c = pos[ax]
    out = []
    if not ax.get_xlabel().strip():
        srcs = [(a.get_xlabel().strip(), a.xaxis.label.get_fontsize())
                for (_, cc), a in byrc.items() if cc == c and a.get_xlabel().strip()]
        if len({t for t, _ in srcs}) == 1 and srcs:
            out.append(("x", srcs[0][0], srcs[0][1]))
    if not ax.get_ylabel().strip():
        srcs = [(a.get_ylabel().strip(), a.yaxis.label.get_fontsize())
                for (rr, _), a in byrc.items() if rr == r and a.get_ylabel().strip()]
        if len({t for t, _ in srcs}) == 1 and srcs:
            out.append(("y", srcs[0][0], srcs[0][1]))
    return out


_SUP = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵",
        "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻", "+": "⁺"}


def _plain(text):
    """把 mathtext 上标换成 unicode 上标，只用于临时补画的轴标题。

    行距只剩 ~0.09 in，mathtext 的上下标把文字框撑到 13.4 px，放不进去；
    unicode 上标只有 9.0 px，视觉几乎一样。合图里的原标签不动。
    """
    def rep(m):
        return "".join(_SUP.get(c, c) for c in m.group(1))
    return re.sub(r"\$\^\{?([^{}$]*)\}?\$", rep, text)


def _draw_label(fig, ax, kind, text, fontsize, ren, limit_px=None):
    """把缺的轴标题画成 fig 级文字，返回该 artist（存完要 remove）。

    `ax.set_xlabel()` 在这个 matplotlib 版本里对已经画过的 figure 不会重新
    定位（label 停在页面底部，tightbbox 也不更新），所以不用它。

    `limit_px` 是相邻面板的边界（display px）：x 标题用下方面板的顶边、
    y 标题用左侧面板的右边。行距常常只够 0.23 in，8 pt 的标题放不下，
    这时按可用高度把字号缩到刚好放得下（最小 5 pt，再放不下就不画）。
    """
    W, H = fig.get_size_inches()
    ab = ax.get_window_extent(ren)
    dpi = fig.dpi
    pos = ax.get_position()
    text = _plain(text)
    if kind == "x":
        ticks = [t.get_window_extent(ren) for t in ax.get_xticklabels()
                 if t.get_visible() and t.get_text()]
        y_px = min(b.y0 for b in ticks) if ticks else ab.y0
        y_px -= 0.003 * dpi
        t = fig.text((pos.x0 + pos.x1) / 2.0, y_px / dpi / H, text,
                     ha="center", va="top", fontsize=fontsize)
        avail = None if limit_px is None else y_px - limit_px
        size = t.get_window_extent(ren).height
    else:
        ticks = [t.get_window_extent(ren) for t in ax.get_yticklabels()
                 if t.get_visible() and t.get_text()]
        x_px = min(b.x0 for b in ticks) if ticks else ab.x0
        x_px -= 0.003 * dpi
        t = fig.text(x_px / dpi / W, (pos.y0 + pos.y1) / 2.0, text,
                     rotation=90, ha="right", va="center", fontsize=fontsize)
        avail = None if limit_px is None else x_px - limit_px
        size = t.get_window_extent(ren).width
    if avail is not None:
        if avail <= 2.0:
            t.remove()
            return None
        # 文字框在 100 dpi 下按整像素量化，留 3 % 余量，实际裁掉不到 1 px
        if size > avail * 1.03:
            fs = max(5.0, fontsize * avail / size)
            t.set_fontsize(fs)
            e = t.get_window_extent(ren)
            now = e.height if kind == "x" else e.width
            if now > avail * 1.03:
                t.remove()
                return None
    return t


def _neighbour_limits(ax, axes, fig):
    """本轴正下方面板的顶边、正左方面板的右边（display px，没有则 None）。

    用来把补画的轴标题限制在本格内：行距常常只有 0.23 in，标题必须缩字号；
    裁切框也不许越到隔壁面板的像素上。
    """
    p = ax.get_position()
    W, H = fig.get_size_inches()
    W, H = W * fig.dpi, H * fig.dpi
    floor = left = None
    for b in axes:
        if b is ax:
            continue
        q = b.get_position()
        ox = min(p.x1, q.x1) - max(p.x0, q.x0)
        oy = min(p.y1, q.y1) - max(p.y0, q.y0)
        if ox > 0.5 * (p.x1 - p.x0) and q.y1 <= p.y0 + 1e-6:
            floor = q.y1 * H if floor is None else max(floor, q.y1 * H)
        if oy > 0.5 * (p.y1 - p.y0) and q.x1 <= p.x0 + 1e-6:
            left = q.x1 * W if left is None else max(left, q.x1 * W)
    return floor, left


def export_panels(fig, fname):
    stem = os.path.splitext(os.path.basename(str(fname)))[0]
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()

    axes = [a for a in fig.axes if _axes_ok(a)]
    if not axes:
        return
    pos = _grid(axes)
    byrc = {}
    for a in axes:
        byrc.setdefault(pos[a], a)
    axes.sort(key=lambda a: pos[a])

    keys = [_name(a, pos[a], byrc, stem) for a in axes]
    bases = [stem + "_" + k if k else "" for k in keys]
    cnt = {}
    for b in bases:
        cnt[b] = cnt.get(b, 0) + 1

    for k, (a, base) in enumerate(zip(axes, bases)):
        if not base:
            base = stem + "_r%dc%d" % pos[a]
        if cnt[base] > 1:       # 同页重名：用该轴自己的轴标题补区分
            extra = _clean(a.get_ylabel()) or _clean(a.get_xlabel())
            base = base + "_" + (extra or "p%d" % (k + 1))
        specs = _shared_label_specs(a, pos, byrc)
        arts = []
        try:
            if specs:
                fig.canvas.draw()
                ren = fig.canvas.get_renderer()
            bb = a.get_tightbbox(ren)
            if bb is None or bb.width <= 1.0 or bb.height <= 1.0:
                continue
            floor_px, left_px = _neighbour_limits(a, axes, fig)
            for kind, text, fs in specs:
                t = _draw_label(fig, a, kind, text, fs, ren,
                                floor_px if kind == "x" else left_px)
                if t is not None:
                    arts.append(t)
            bb = bb.transformed(inv)
            if arts:        # fig.text 不在轴的 tightbbox 里，取并集
                bb = Bbox.union([bb] + [t.get_window_extent(ren).transformed(inv)
                                        for t in arts])
            bb = bb.padded(0.03)
            # 不越界到相邻面板：补的标题可能把框顶出本格，宁可裁掉一点留白
            if left_px is not None:
                bb.x0 = max(bb.x0, left_px / fig.dpi + 0.0015)
            if floor_px is not None:
                bb.y0 = max(bb.y0, floor_px / fig.dpi + 0.0015)
            # Fig. S23 的整页图例顶端与旋转刻度标签的包围盒重叠 ~6 px，
            # 矩形裁切只能二选一：保留刻度标签（图例就露出标题上半行）。
            # 图例本身见合图。
            ORIG_SAVEFIG(fig, os.path.join(PANELS, base + ".png"),
                         dpi=300, bbox_inches=bb)
            ORIG_SAVEFIG(fig, os.path.join(PANELS, base + ".pdf"),
                         bbox_inches=bb)
            LOG.append((stem, base))
        finally:
            # 立刻删掉临时文字，保证随后保存的合图与原来逐字节一致
            for t in arts:
                t.remove()


def savefig_hook(self, fname, *args, **kwargs):
    if not getattr(self, "_si_panels_done", False):
        self._si_panels_done = True
        try:
            export_panels(self, fname)
        except Exception as exc:            # 单页失败不拖垮整批
            FAILED.append((str(fname), repr(exc)))
            print("  [面板导出失败] %s: %s" % (fname, exc), flush=True)
    return ORIG_SAVEFIG(self, fname, *args, **kwargs)


def colorbar_hook(self, *args, **kwargs):
    cb = ORIG_COLORBAR(self, *args, **kwargs)
    CB_AXES.add(id(cb.ax))
    return cb


# ------------------------------------------------------------------ 主流程
def run():
    # rcParams 每 import 一个模块就变一次，画图前逐段还原
    m51 = _import("s51_fig_s1_to_s7_rebuild"); RC51 = dict(plt.rcParams)
    m41 = _import("s41_fig_s8_s13_shap_beeswarm");       RC41 = dict(plt.rcParams)
    m42 = _import("s42_fig_s14_s19_shap_dependence");      RC42 = dict(plt.rcParams)
    m30 = _import("s30_fig_s20_correlation");     RC30 = dict(plt.rcParams)
    m37 = _import("s37_fig_s21_carbon_components"); RC37 = dict(plt.rcParams)
    m33 = _import("s33_fig_s22_ssm_ranges");          RC33 = dict(plt.rcParams)
    m34 = _import("s34_fig_s23_table_s9"); RC34 = dict(plt.rcParams)
    m38 = _import("s38_residual_models");  RC38 = dict(plt.rcParams)
    m32 = _import("s32_fig_s26_violin");   RC32 = dict(plt.rcParams)
    m39 = _import("s39_matched_origins"); RC39 = dict(plt.rcParams)

    # S1 / S2–S7 的行列标签在 fig.text 上，显式给出
    stages51 = [m51.STAGE[i] for i in range(1, 6)]
    SEM["FigS1_distributions"] = (["GSL", "SOS", "EOS"], list(m51.FIG_ORDER))
    for code in m51.FIG_ORDER:
        SEM["FigS%d_classes_%s" % (m51.SN[code], code)] = (
            ["GSL", "SOS", "EOS"], stages51)

    KNOWN[:] = (list(SEM)
                + ["FigS%d_beeswarm_%s" % (8 + i, z) for i, z in
                   enumerate(["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"])]
                + ["FigS%d_dependence_%s" % (14 + i, z) for i, z in
                   enumerate(["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"])]
                + ["FigS20_correlation_heatmap",
                   "FigS21_component_curves",
                   "FigS22_common_range_curves_peakCI",
                   "FigS23_threshold_sensitivity",
                   "FigS24_moran_correlogram",
                   "FigS25_model_contributions",
                   "FigS26_PZ_terrain_violin",
                   "FigS27_commonsupport_matching"])

    mfigure.Figure.savefig = savefig_hook
    mfigure.Figure.colorbar = colorbar_hook

    steps = [
        ("Fig. S1–S7   (distributions + per-zone classes)", RC51, m51.main),
        ("Fig. S8–S13  (SHAP beeswarm)",                    RC41, m41.main),
        ("Fig. S14–S19 (SHAP dependence)",                  RC42, m42.main),
        ("Fig. S20     (correlation heatmaps)",             RC30, m30.main),
        ("Fig. S21     (carbon components)",                RC37, m37.main),
        ("Fig. S22     (common-range curves + peak CI)",    RC33, m33.main),
        ("Fig. S23     (threshold sensitivity)",            RC34, m34.main),
        ("Fig. S24–S25 (Moran + model contributions)",      RC38, None),
        ("Fig. S26     (PZ terrain violin)",                RC32, m32.main),
        ("Fig. S27     (common support + matching)",        RC39, None),
    ]
    only = {int(x) for x in os.environ.get("S57_ONLY", "").split(",") if x.strip()}

    for n, (title, rc, fn) in enumerate(steps, start=1):
        if only and n not in only:
            continue
        print("\n== [%d/10] %s" % (n, title), flush=True)
        plt.rcParams.update(rc)
        if n == 1:
            fn()
        elif n == 8:
            rows = pd.read_csv(os.path.join(m38.OUT, "m0m3_metrics.csv")) \
                .to_dict("records")
            imp = pd.read_csv(os.path.join(m38.OUT, "importance_m0m3.csv"))
            with np.load(os.path.join(m38.OUT,
                                      "oof_residuals_%s.npz" % m38.RULE)) as z:
                oof = {k: z[k] for k in z.files}
            m38.build_outputs(rows, imp, oof, m38.CODES)
        elif n == 10:
            old = os.environ.get("S39_SKIP_B")
            os.environ["S39_SKIP_B"] = "1"
            try:
                m39.main()
            finally:
                if old is None:
                    os.environ.pop("S39_SKIP_B", None)
                else:
                    os.environ["S39_SKIP_B"] = old
        else:
            fn()
        plt.close("all")

    mfigure.Figure.savefig = ORIG_SAVEFIG
    mfigure.Figure.colorbar = ORIG_COLORBAR


_ORDER_S51 = ["CTZ", "PZ", "MTZ", "WTZ", "STZ", "TZ"]
_ORDER41 = ["CTZ", "MTZ", "WTZ", "STZ", "TZ", "PZ"]


def _all_stems():
    """全部合图主名。`run()` 已填 KNOWN 时以它为准（含 s51.SN 的实际编号）；
    只单独重写 README 时用这里的静态表，不必重跑任何出图。"""
    if KNOWN:
        return list(KNOWN)
    return (["FigS1_distributions"]
            + ["FigS%d_classes_%s" % (2 + i, z) for i, z in enumerate(_ORDER_S51)]
            + ["FigS%d_beeswarm_%s" % (8 + i, z) for i, z in enumerate(_ORDER41)]
            + ["FigS%d_dependence_%s" % (14 + i, z) for i, z in enumerate(_ORDER41)]
            + ["FigS20_correlation_heatmap", "FigS21_component_curves",
               "FigS22_common_range_curves_peakCI", "FigS23_threshold_sensitivity",
               "FigS24_moran_correlogram", "FigS25_model_contributions",
               "FigS26_PZ_terrain_violin", "FigS27_commonsupport_matching"])


def _stem_of(fname):
    best = ""
    for s in _all_stems():
        if fname.startswith(s + "_") and len(s) > len(best):
            best = s
    return best


def write_readme():
    pngs = sorted(f for f in os.listdir(PANELS) if f.endswith(".png"))
    pdfs = [f for f in os.listdir(PANELS) if f.endswith(".pdf")]
    per = {}
    for f in pngs:
        stem = _stem_of(f)
        per[stem] = per.get(stem, 0) + 1

    print("\n%d 张子图（PNG %d / PDF %d）在 %s"
          % (len(pngs), len(pngs), len(pdfs), PANELS))
    for stem in sorted(per):
        print("  %-46s %d" % (stem, per[stem]))
    orphan = [f for f in pngs if not _stem_of(f)]
    if orphan:
        print("\n未归到任何合图的文件（%d）：%s …" % (len(orphan), orphan[:5]))
    if FAILED:
        print("\n失败的合图：")
        for f, e in FAILED:
            print("  %s -> %s" % (f, e))

    pd.DataFrame(sorted(per.items()), columns=["composite", "n_panels"]) \
        .to_csv(os.path.join(PANELS, "_manifest.csv"), index=False)

    with open(os.path.join(PANELS, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("# SI 子图清单（按出图脚本的合图编号 S1–S27）\n\n")
        fh.write("由 `scripts/s57_export_si_panels.py` 生成。做法是重跑各 SI "
                 "出图脚本，在 `Figure.savefig` 上挂钩子，把每个坐标系按 "
                 "`get_tightbbox` 矢量裁出：数据与合图同源同渲染，合图本身"
                 "逐字节不变。\n\n")
        fh.write("## 与 SI 现行图号的对应\n\n")
        fh.write("本目录的文件名沿用**出图脚本**的合图编号 FigS1–FigS27；"
                 "`s49_build_supplementary.py` 在 SI 里把它们并成 11 个图号：\n\n")
        fh.write("| 文件前缀 | SI 图号 |\n|---|---|\n")
        fh.write("| `FigS1_distributions` | Fig. S1 |\n")
        for lo, hi, new in ((2, 7, 2), (8, 13, 3), (14, 19, 4)):
            fh.write("| `FigS%d`–`FigS%d` | **Fig. S%d (a)–(f)**，字母按"
                     "合图编号顺序 |\n" % (lo, hi, new))
        fh.write("| `FigS20`–`FigS25` | Fig. S5–S10 |\n")
        fh.write("| `FigS26` / `FigS27` | Fig. S11 (a) / (b) |\n\n")
        fh.write("## 命名\n\n")
        fh.write("`<合图名>_<面板键>.png/.pdf`。面板键 = 列标题 + 行标题，"
                 "仅当整页逐列/逐行确实不同时才采用；同名标题不作区分，"
                 "改用该轴自己的 ylabel/xlabel。\n")
        fh.write("Fig. S1 与 S2–S7 的行列标题画在 `fig.text` 上，"
                 "由脚本常量显式命名。\n\n")
        fh.write("## 共享轴标题\n\n")
        fh.write("合图里只在最底一行写 x 轴名、只在最左一列写 y 轴名。"
                 "裁成单图后，缺这一行的面板会按同列/同行**唯一**的那条标题"
                 "补画一份（Fig. S22 第 2 行是森林图、标题另有一条，故不补）。"
                 "补画的标题不进入合图：存完立即删除，合图 md5 不变。\n\n")
        fh.write("- 行距往往只有 ~0.09 in，mathtext 上标撑到 13 px 放不下，"
                 "补画时把 `$^{3}$` 一类换成 unicode 上标（`m³ m⁻³`），"
                 "文字框降到 9 px；合图里的原标签仍是 mathtext。\n")
        fh.write("- 可用空间还不够时按比例缩小字号（最小 5 pt）；"
                 "仍放不下就不补——该面板只看图与题注。\n\n")
        fh.write("## 不在子图里的内容\n\n")
        fh.write("- `fig.suptitle`、页脚说明 `fig.text`、`fig.legend` 是整页信息，"
                 "单看子图时以题注为准。\n")
        fh.write("- Fig. S23 三面板 sharey，第 2、3 个裁出后左侧无 y 刻度"
                 "（合图里也只有第 1 个显示）；整页图例顶端与旋转刻度标签的"
                 "包围盒重叠 ~6 px，裁切保留标签，因此图面下缘会露出图例标题"
                 "上半行，完整图例见合图。\n")
        fh.write("- Fig. S20 的色标是整页共用的一条，单独裁出的每个热图"
                 "不带色标；数值已在 |r| > 0.7 的格内标出。\n")
        fh.write("- Fig. S24 / S25 直接复用 `out/rf_primary/` 下已存的指标与"
                 "折外残差，未重跑随机森林。\n")
        fh.write("- Fig. S27 以 `S39_SKIP_B=1` 复用已有共同支撑表。\n\n")
        fh.write("## 清单（合图 → 子图数）\n\n")
        for stem in sorted(per):
            fh.write("- `%s` — %d\n" % (stem, per[stem]))
        fh.write("\n逐个文件：\n\n")
        for f in pngs:
            fh.write("- `%s`\n" % f)


def main():
    run()
    write_readme()


if __name__ == "__main__":
    main()
