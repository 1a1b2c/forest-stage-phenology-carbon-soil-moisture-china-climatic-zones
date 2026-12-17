# -*- coding: utf-8 -*-
"""S54 — mature→overmature 组别绝对 |SHAP| 差的配对 50 km 块 bootstrap 区间。

为什么不用 §4.3 原来的像元等权均值
----------------------------------
原写法把 500 个解释像元的 |SHAP| 按像元等权平均。块 bootstrap 重抽样时，
一个块被抽中 k 次就贡献 k 倍像元，像元权重不再与原始样本一致，于是
重抽样分布的中心不是像元等权均值——直接取分位会出现点估计落在区间外
(MTZ 气候 −0.82 却给 [−2.47, −0.91])。

统一为**块等权**估计量：先算每个 50 km 块的组内 |SHAP| 均值，再对块等权
平均。点估计与重抽样用同一估计量，区间自洽，且与 §3.2 "在 50 km 块层面
估计阶段对比"的口径一致。

组定义与 s38_residual_models.py 相同：
  Climate = pre_mean, Tem_mean, CO2_mean, SSR, VPD, SC_PDSI, EDDI  (0–6)
  Terrain = aspect, dem, slope                                     (7–9)
  Geographic = lon, lat                                            (10–11)

输出
----
out/shap/stage_diff_group_absshap_ci.csv
列：zone, group, n_metric, metrics, d, lo, hi, se
d 为 Over-mature − Mature（单位：d），lo/hi 为 400 次块 bootstrap 的 2.5/97.5 分位。
各指标在同一重抽样内先平均，再取分位（不是"先取各自区间再平均"）。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REV_ROOT  # noqa: E402

SHAP_DIR = os.path.join(REV_ROOT, "out", "shap")
OUT = os.path.join(SHAP_DIR, "stage_diff_group_absshap_ci.csv")

GROUPS = {
    "climate": np.arange(0, 7),
    "terrain": np.arange(7, 10),
    "geographic": np.arange(10, 12),
}
# 注意：这里的 "Over-mature" 是 load_models() 建缓存键时用的**内部键**（必须与
# main() 里的字面量一致），不是图例文字；2026-11-02 统一命名时**故意未改**。
# 改名会让 cache[(z, m, "Over-mature")] 查不到，静默跳过全部区。
STAGE = {1: "Young", 2: "Half-mature", 3: "Near-mature", 4: "Mature", 5: "Over-mature"}
TARGET = {"growing": "GSL", "greenup": "SOS", "dormancy": "EOS"}
ZONES = ["CTZ", "MTZ", "PZ", "STZ", "TZ", "WTZ"]
N_BOOT = 400


def block_means(vals, blks, shared):
    """每个共享块的均值；块内无样本时置 0 并在计数中排除。"""
    pos = {b: i for i, b in enumerate(shared)}
    s = np.zeros(len(shared))
    c = np.zeros(len(shared))
    for v, b in zip(vals, blks):
        i = pos.get(b)
        if i is not None:
            s[i] += v
            c[i] += 1
    return s / np.maximum(c, 1)


def load_models():
    cache = {}
    for f in os.listdir(SHAP_DIR):
        if not f.endswith(".npz"):
            continue
        z, s, t = f[5:-4].split("_")           # 去掉前缀 shap_
        cache[(z, TARGET[t], STAGE[int(s)])] = np.load(os.path.join(SHAP_DIR, f))
    return cache


def main():
    cache = load_models()
    rows = []
    for z in ZONES:
        mets = [m for m in ("GSL", "SOS", "EOS")
                if (z, m, "Mature") in cache and (z, m, "Over-mature") in cache]
        if not mets:
            continue
        for g, idx in GROUPS.items():
            boot = np.zeros(N_BOOT)
            pts = []
            for j, m in enumerate(mets):
                A, B = cache[(z, m, "Mature")], cache[(z, m, "Over-mature")]
                shared = np.intersect1d(np.unique(A["blk"]), np.unique(B["blk"]))
                ma = block_means(np.abs(A["shap"][:, idx]).sum(1), A["blk"], shared)
                mb = block_means(np.abs(B["shap"][:, idx]).sum(1), B["blk"], shared)
                pts.append(mb.mean() - ma.mean())
                rng = np.random.default_rng(20261022 + j)
                for k in range(N_BOOT):
                    p = rng.integers(0, len(shared), len(shared))
                    boot[k] += (mb[p].mean() - ma[p].mean()) / len(mets)
            d = float(np.mean(pts))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            assert lo <= d <= hi, (z, g, d, lo, hi)
            rows.append(dict(zone=z, group=g, n_metric=len(mets),
                             metrics="+".join(mets), d=d, lo=lo, hi=hi,
                             se=float(boot.std(ddof=1))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 160)
    for g in ("climate", "geographic", "terrain"):
        s = out[out.group == g].set_index("zone")
        print(f"== {g} ==")
        for z in ("WTZ", "PZ", "MTZ", "CTZ", "STZ", "TZ"):
            r = s.loc[z]
            star = "*" if r.lo * r.hi > 0 else " "
            print(f"  {z} (n={int(r.n_metric)} {r.metrics:11s}): "
                  f"{r.d:+7.2f} [{r.lo:+7.2f}, {r.hi:+7.2f}] se={r.se:5.2f} {star}")
        print()
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
