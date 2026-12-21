"""
viz_subset.py
-------------
把 data/subset/metal_lowidx/REPORT.txt 的全部内容做成 Nature 风格的可视化报告页。
支持中英双语：--lang en（默认）输出英文版，--lang zh 输出中文版。

排版规范
========
· Arial/Helvetica（中文回退微软雅黑），正文 9–11 px（对应期刊 7–8 pt）
· 白底、无卡片、无圆角、无阴影；面板间以留白 + 0.8 px 细线分隔，左上角面板字母 a–j
· 坐标轴：仅左/下脊线 0.8 px 黑；刻度朝外 3 px；无网格
· 配色 NPG（Nature Publishing Group）色板，色盲友好
· 表格为三线表：顶线 1.4 px、表头线 0.8 px、底线 1.4 px
· 热力图：单色 Blues 渐变 + 白色细网格 + 独立色标

    python scripts/viz_subset.py                # -> results/subset_metal_lowidx.html
    python scripts/viz_subset.py --lang zh      # -> results/subset_metal_lowidx_zh.html
"""

from __future__ import annotations

import argparse
import html
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "data" / "subset" / "metal_lowidx"
OUT_EN = ROOT / "results" / "subset_metal_lowidx.html"
OUT_ZH = ROOT / "results" / "subset_metal_lowidx_zh.html"

ELEM_RE = re.compile(r"[A-Z][a-z]?")
SPLITS = ["train", "val_id", "val_ood_ads", "val_ood_cat", "val_ood_both"]

NPG = {
    "train": "#3C5488",
    "val_id": "#00A087",
    "val_ood_ads": "#E64B35",
    "val_ood_cat": "#4DBBD5",
    "val_ood_both": "#F39B7F",
}
INK = "#000000"
GREY = "#6b6b6b"
BAR = "#3C5488"
BAR2 = "#8491B4"

# 含 CJK 的字体栈：缺了中文回退会让 SVG 掉到宋体
FONT = 'Arial,Helvetica,"Microsoft YaHei","PingFang SC",sans-serif'

# --------------------------------------------------------------------------
# 文案
# --------------------------------------------------------------------------
TEXTS = {
    "en": {
        "title": "Metal-alloy subset for adsorption-energy learning",
        "src": "Source", "geom": "geometry", "gen": "screening script", "n460": "460,328 configurations",
        "kpi": [
            ("Training configurations", "{n_train}", "{pct}% of 460k"),
            ("Adsorbates", "{n_ads}", "of 68 species"),
            ("Chemical formulae", "{n_form}", "18-metal alloys"),
            ("Low-index facets", "{n_fac}", "max |hkl| ≤ 1"),
            ("Label mean", "{mean} eV", "s.d. {std} eV"),
        ],
        "pa_title": "Overview and selection criteria",
        "pa_cap": "The filtered training set at a glance. All five conditions must hold and are applied in sequence.",
        "chips": ["(i) elements inside 18-metal whitelist", "(ii) max(|h|,|k|,|l|) ≤ 1",
                  "(iii) adsorbate elements ≤ 3", "(iv) non-empty surface-neighbour shell",
                  "(v) site segment rebuilt from initial geometry"],
        "wl_label": "Whitelist",
        "wl": ("Fe Co Ni Cu Ru Rh Pd Ag Pt Au Ir Ti V Cr Mn Zn Mo W. Any formula containing S, P, Si, Se, Al, "
               "Hf, Zr, Ga, Y, Sn or Te is discarded, which likewise removes oxides, sulphides, phosphides, "
               "silicides, nitrides and hydrides."),
        "pb_title": "Screening cascade",
        "pb_cap": "Bar length is proportional to the number of configurations surviving each step.",
        "ax_b": "Configurations",
        "kept": "% kept", "drop": "−{}",
        "pb_note": ("Right-hand column: configurations removed at that step (upper) and the fraction of the "
                    "original 460k retained (lower). The element whitelist alone removes {d1} configurations "
                    "({p1}%), because 51.7% of formulae contain a non-metal; the low-index requirement removes "
                    "a further 53.5% of what remains. Criterion (iv) is applied <i>after</i> the site segment has been "
                    "rebuilt from the initial geometry, so inclusion is not conditioned on the relaxation "
                    "outcome."),
        "steps": {"train 原始": "460k input", "催化剂元素全在白名单": "Elements in whitelist",
                  "低指数面 max|hkl|<=1": "Low-index facets", "吸附物元素<=3": "Adsorbate ≤ 3 elements",
                  "近邻表面元素非空": "Non-empty neighbour shell", "__rebuild__": "After site rebuild"},
        "pc_title": "Site-segment reconstruction",
        "pc_cap": ("The original 460k text derives the site segment from relaxed geometry, leaking the "
                   "relaxation outcome into the model input."),
        "th_step": ["Step", "Configurations", "Note"],
        "pc_rows": [("Input (criteria i–iv)", "passes the four structural filters"),
                    ("Rebuilt", "adsorbate–surface bond resolved in the initial geometry"),
                    ("Failed", "no bond found; segment emptied and the entry dropped"),
                    ("Segment changed", "{pct}% of rebuilt entries"),
                    ("Retained", "non-empty surface-neighbour shell")],
        "pc_notes": [
            "Bond criterion <i>d</i> ≤ 1.1(<i>r</i><sub>cov,i</sub> + <i>r</i><sub>cov,j</sub>) under "
            "minimum-image periodic boundaries. Tolerance 1.1 rather than the script default of 1.0 is used "
            "because initial configurations carry slightly stretched bonds: 1.0 fails on 20% of entries, "
            "whereas 1.1 resolves all 1,200 sampled cases without inflating neighbour counts.",
            'All five splits were rebuilt with the same rule, so training and validation text share a single '
            'provenance. Site segments in <span class="mono">train_460k.parquet</span> must not be mixed with '
            'this subset.',
            "Before rebuilding, empty segments corresponded to mean <i>y</i> = −0.84 eV against −1.80 eV for "
            "populated ones; the empty marker was thus a proxy for weak binding — a label leakage channel that "
            "is now removed.",
        ],
        "pd_title": "Composition of the five splits",
        "pd_cap": "Validation sets were filtered with identical rules; retention refers to each original set.",
        "th_splits": ["Split", "<i>n</i>", "Adsorbates", "Formulae", "Facets", "Elements",
                      "mean <i>y</i>", "s.d.", "<i>P</i><sub>5</sub>", "median", "<i>P</i><sub>95</sub>", "Range"],
        "pd_note": ("Retention against the original validation sets (≈24,950 configurations each): "
                    "val_id 3.0%, val_ood_ads 3.2%, val_ood_cat 2.8%, val_ood_both 2.2%. All energies in eV."),
        "pe_title": "Label distribution",
        "pe_cap": ("Bin width 0.5 eV. The mean of {mean} eV lies well below the 460k value of −1.526 eV because "
                   "criterion (iv) removes the weak-binding branch."),
        "ax_hist_x": 'Relaxed adsorption energy, <tspan font-style="italic">y</tspan> (eV)',
        "ax_hist_y": "Configurations",
        "mean_lab": "mean = {mean}",
        "pf_title": "Facet distribution",
        "pf_cap": "Bars give the share within each split; the table lists counts followed by shares.",
        "ax_fac_y": "Share of split (%)",
        "th_facet": "Facet",
        "pf_note": ("{n_fac_all} facets in total: {n_fac} occur in the training set, and val_ood_cat "
                    "additionally contains (1 −1 0) and (1 −1 1)."),
        "pg_title": "Catalyst element coverage",
        "pg_cap": "Percentage of configurations containing each element.",
        "cb_lab": "% of configurations", "th_el": "Element",
        "pg_note": ("Values are the percentage of configurations in each split containing the element, rows "
                    "ordered by training frequency. All 18 elements occur in training; val_ood_cat spans 15 "
                    "and val_ood_both 16. The OOD-catalyst split is deliberately element-biased "
                    "(Ti 58.8%, Ni 48.0%, Cr 30.0%)."),
        "ph_title": "Adsorbate complexity",
        "ph_cap": "Adsorbates grouped by the number of distinct elements.",
        "leg_el": ["1 element", "2 elements", "3 elements"],
        "th_complex": "Composition",
        "ph_note": ("Element count parsed from the adsorbate name; criterion (iii) caps it at three. The two "
                    "adsorbate-OOD splits contain no single-element adsorbates by construction."),
        "pi_title": "Most frequent catalyst formulae",
        "pi_cap": "Top ten by number of training configurations.",
        "ax_form": "Training configurations",
        "pi_note": ("{n_form} distinct formulae. Even the most frequent accounts for only {pct}% of training "
                    "data, so almost no system repeats — generalisation must come from element combinations "
                    "rather than memorised entries."),
        "pj_title": "Caveats",
        "pj_cap": "Statements that must accompany any number reported from this subset.",
        "pj_notes": [
            "Criterion (iv) removes 183,423 configurations that correlate strongly with weak binding or "
            "desorption: the 460k mean is −1.526 eV against {mean} eV here. <b>The subset does not represent "
            "the full 460k label distribution and cannot be compared with earlier results on that basis.</b>",
            "All five splits use site segments rebuilt from initial geometry at tolerance 1.1, so there is "
            "neither relaxation leakage nor a provenance mismatch between training and validation.",
            "At {n_train} training configurations the subset suits fine-tuning of a pretrained geometry "
            "backbone rather than training from scratch; with 559–807 validation configurations per split, "
            "single-epoch noise is about ±0.03 eV, so early-stopping patience should be widened.",
            'To relax the criteria, <span class="mono">--low-index-max 2</span> admits (211)/(221)/(210) and '
            "yields ≈28.7k training configurations; dropping only non-metals instead of applying the 18-element "
            "whitelist yields ≈59k.",
        ],
        "foot": ('EM-Fusion · metal_lowidx subset · generated by <span class="mono">scripts/viz_subset.py</span> · '
                 "values recomputed from the subset parquet files; cascade and reconstruction statistics parsed "
                 "from REPORT.txt"),
        "lh": "1.72",
    },
    "zh": {
        "title": "金属合金子集：面向吸附能学习的数据构成",
        "src": "数据来源", "geom": "几何", "gen": "筛选脚本", "n460": "460,328 条构型",
        "kpi": [
            ("训练构型数", "{n_train}", "占 460k 的 {pct}%"),
            ("吸附物", "{n_ads}", "68 种中保留"),
            ("化学式", "{n_form}", "18 种金属的合金"),
            ("低指数晶面", "{n_fac}", "max |hkl| ≤ 1"),
            ("标签均值", "{mean} eV", "标准差 {std} eV"),
        ],
        "pa_title": "数据概览与筛选条件",
        "pa_cap": "筛选后训练集的一览。五条条件须同时成立，按顺序施加。",
        "chips": ["(i) 化学式元素 ⊆ 18 种金属白名单", "(ii) max(|h|,|k|,|l|) ≤ 1",
                  "(iii) 吸附物元素种类 ≤ 3", "(iv) 近邻表面元素非空",
                  "(v) 位点段由初始结构重建"],
        "wl_label": "白名单",
        "wl": ("Fe Co Ni Cu Ru Rh Pd Ag Pt Au Ir Ti V Cr Mn Zn Mo W。化学式中出现 S、P、Si、Se、Al、Hf、Zr、"
               "Ga、Y、Sn、Te 任一元素即整条剔除，氧化物、硫化物、磷化物、硅化物、氮化物与氢化物同样被排除。"),
        "pb_title": "筛选漏斗",
        "pb_cap": "条长与该步保留的构型数成正比。",
        "ax_b": "构型数",
        "kept": "% 留存", "drop": "−{}",
        "pb_note": ("右列为该步剔除量（上）与原 460k 的留存比例（下）。仅元素白名单一项就剔除 {d1} 条"
                    "（{p1}%），因为 51.7% 的化学式含非金属；低指数面要求又在此基础上去掉 53.5%。"
                    "第 (iv) 条在<b>重建之后</b>判定，入选与否不取决于弛豫结果。"),
        "steps": {"train 原始": "460k 全量", "催化剂元素全在白名单": "元素在白名单内",
                  "低指数面 max|hkl|<=1": "低指数面", "吸附物元素<=3": "吸附物 ≤ 3 元素",
                  "近邻表面元素非空": "近邻非空", "__rebuild__": "重建后校验"},
        "pc_title": "位点段重建",
        "pc_cap": "原始 460k 文本的位点段取自弛豫后几何，等于把弛豫结果写进了模型输入。",
        "th_step": ["步骤", "构型数", "说明"],
        "pc_rows": [("输入（已过 i–iv）", "通过四条结构筛选"),
                    ("重建成功", "初始几何中判出吸附质–表面键"),
                    ("重建失败", "无成键，位点段置空并剔除"),
                    ("段内容改变", "占重建成功样本的 {pct}%"),
                    ("最终保留", "近邻表面元素非空")],
        "pc_notes": [
            "键判据 <i>d</i> ≤ 1.1(<i>r</i><sub>cov,i</sub> + <i>r</i><sub>cov,j</sub>)，最小镜像周期边界。"
            "容差取 1.1 而非脚本默认的 1.0：初始构型键长略长，1.0 时有 20% 判不出键，1.1 在 1,200 条抽样中"
            "全部命中，且近邻数量无明显膨胀。",
            '五个 split 用同一规则重建，训练与验证文本口径一致。'
            '<span class="mono">train_460k.parquet</span> 中的位点段不可与本子集混用。',
            "重建前，空段样本的 <i>y</i> 均值为 −0.84 eV，非空样本为 −1.80 eV；"
            "空段标记因此等价于「弱吸附」的代理变量，这条泄漏通道现已移除。",
        ],
        "pd_title": "五个 split 的组成",
        "pd_cap": "验证集按同一规则筛选；留存率相对各自的原始验证集。",
        "th_splits": ["split", "样本数", "吸附物", "化学式", "晶面", "元素",
                      "均值 <i>y</i>", "标准差", "<i>P</i><sub>5</sub>", "中位数", "<i>P</i><sub>95</sub>", "区间"],
        "pd_note": ("相对原始验证集（各约 24,950 条）的留存率：val_id 3.0%、val_ood_ads 3.2%、"
                    "val_ood_cat 2.8%、val_ood_both 2.2%。能量单位均为 eV。"),
        "pe_title": "标签分布",
        "pe_cap": ("分箱宽度 0.5 eV。均值为 {mean} eV，明显低于 460k 全量的 −1.526 eV，"
                   "原因是条件 (iv) 移除了弱吸附分支。"),
        "ax_hist_x": '弛豫吸附能 <tspan font-style="italic">y</tspan>（eV）',
        "ax_hist_y": "构型数",
        "mean_lab": "均值 = {mean}",
        "pf_title": "晶面分布",
        "pf_cap": "柱高为各 split 内部占比；表格给出绝对数与占比。",
        "ax_fac_y": "占该 split 比例（%）",
        "th_facet": "晶面",
        "pf_note": ("共 {n_fac_all} 个晶面：训练集出现 {n_fac} 个，val_ood_cat 另含 (1 −1 0) 与 (1 −1 1)。"),
        "pg_title": "催化剂元素覆盖",
        "pg_cap": "含该元素的构型占各 split 的比例。",
        "cb_lab": "占构型比例（%）", "th_el": "元素",
        "pg_note": ("数值为各 split 中含该元素的构型占比，行按训练集出现频率降序。训练集覆盖全部 18 种元素；"
                    "val_ood_cat 只出现 15 种、val_ood_both 16 种。OOD-催化剂集的元素偏置是刻意构造的"
                    "（Ti 58.8%、Ni 48.0%、Cr 30.0%）。"),
        "ph_title": "吸附物元素种类",
        "ph_cap": "按吸附质名解析出的元素种类数分组。",
        "leg_el": ["1 元", "2 元", "3 元"],
        "th_complex": "构成",
        "ph_note": ("元素种类由吸附质名解析，条件 (iii) 将其上限设为 3。两个吸附物 OOD split 按构造不含单元素吸附物。"),
        "pi_title": "最常见的催化剂化学式",
        "pi_cap": "按训练构型数取前 10。",
        "ax_form": "训练构型数",
        "pi_note": ("共 {n_form} 个化学式。出现最多的一个也只占训练数据的 {pct}%，体系几乎不重复——"
                    "泛化只能来自元素组合，而非对已见条目的记忆。"),
        "pj_title": "注意事项",
        "pj_cap": "引用本子集任何数字时都应同时给出的说明。",
        "pj_notes": [
            "条件 (iv) 剔除的 183,423 条构型与弱吸附/脱附高度相关：460k 全量均值为 −1.526 eV，"
            "本子集为 {mean} eV。<b>子集不能代表全量 460k 的标签分布，不能据此与早期结果横向比较。</b>",
            "五个 split 的位点段均以初始几何、容差 1.1 重建，既无弛豫泄漏，也不存在训练/验证口径不一致。",
            "子集共 {n_train} 条训练构型，适合在预训练几何主干上微调，不宜从零训练；"
            "各验证集仅 559–807 条，单轮指标噪声约 ±0.03 eV，早停 patience 应放宽。",
            '如需放宽：<span class="mono">--low-index-max 2</span> 纳入 (211)/(221)/(210)，训练集约 2.87 万条；'
            "若只排非金属而不套用 18 种白名单，约 5.9 万条。",
        ],
        "foot": ('EM-Fusion · metal_lowidx 子集 · 由 <span class="mono">scripts/viz_subset.py</span> 生成 · '
                 "组成数值由子集 parquet 重算，漏斗与重建统计解析自 REPORT.txt"),
        "lh": "1.85",
    },
}


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def parse_rows(s: str) -> dict:
    parts = s.split(" [SEP] ")
    out = {"ads": parts[0].strip()}
    cat = parts[1].strip() if len(parts) > 1 else ""
    m = re.match(r"^(.*?)\s*\((-?\d+)\s+(-?\d+)\s+(-?\d+)\)$", cat)
    out["formula"] = m.group(1).strip() if m else cat
    out["facet"] = f"({m.group(2)} {m.group(3)} {m.group(4)})" if m else ""
    return out


def load(name: str, sub: Path = SUB) -> pd.DataFrame:
    df = pd.read_parquet(sub / f"{name}.parquet")
    rows = [parse_rows(s) for s in df["string"]]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["cat_el"] = df["formula"].map(lambda x: set(ELEM_RE.findall(x)))
    df["ads_el"] = df["ads"].map(lambda x: len(set(ELEM_RE.findall(x))))
    return df


def funnel_from_report(sub: Path = SUB) -> tuple[list[tuple[str, int, int]], dict]:
    txt = (sub / "REPORT.txt").read_text(encoding="utf-8")
    steps: list[tuple[str, int, int]] = []
    for line in txt.splitlines():
        m = re.match(r"\s{2}(.+?)\s{2,}([\d,]+)(?:\s{2,}-([\d,]+))?$", line)
        if not m:
            continue
        name = m.group(1).strip()
        if not (name.endswith("原始") or name.startswith(("催化剂", "低指数", "吸附物元素", "近邻"))):
            continue
        steps.append((name, int(m.group(2).replace(",", "")),
                      int(m.group(3).replace(",", "")) if m.group(3) else 0))
    reb: dict = {}
    m = re.search(r"train\s*:\s*([\d,]+) 条 -> 成功 ([\d,]+) / 失败 ([\d,]+)，段内容改变 ([\d,]+)", txt)
    if m:
        reb = {"input": int(m.group(1).replace(",", "")), "ok": int(m.group(2).replace(",", "")),
               "fail": int(m.group(3).replace(",", "")), "changed": int(m.group(4).replace(",", ""))}
    m = re.search(r"重建后近邻为空再剔除 ([\d,]+)，保留 ([\d,]+)", txt)
    if m:
        reb["drop_empty"] = int(m.group(1).replace(",", ""))
        reb["final"] = int(m.group(2).replace(",", ""))
    return steps, reb


# --------------------------------------------------------------------------
# SVG 基元
# --------------------------------------------------------------------------
def esc(s) -> str:
    return html.escape(str(s))


def tick(x, y, axis="x", ln=3.2, sw=0.8) -> str:
    if axis == "x":
        return f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y+ln:.1f}" stroke="{INK}" stroke-width="{sw}"/>'
    return f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x-ln:.1f}" y2="{y:.1f}" stroke="{INK}" stroke-width="{sw}"/>'


def nice_ticks(vmax: float, n: int = 4) -> list[float]:
    if vmax <= 0:
        return [0.0]
    raw = vmax / n
    mag = 10 ** np.floor(np.log10(raw))
    step = 10 * mag
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    out, v = [], 0.0
    while v <= vmax * 1.0001:
        out.append(round(v, 6))
        v += step
    return out


def hbar_nature(items, xmax, xticks, xlab, kept_lab, w=880, bh=11, gap=7, label_w=150,
                color=BAR, drop=None, fmt="{:,.0f}"):
    right = 128
    x0 = label_w + 8
    plotw = w - x0 - right
    base = len(items) * (bh + gap) + 6
    h = base + 40
    s = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" font-family=\'{FONT}\'>']
    s.append(f'<line x1="{x0}" y1="2" x2="{x0}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    s.append(f'<line x1="{x0}" y1="{base}" x2="{x0+plotw}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    for t in xticks:
        px = x0 + plotw * t / xmax
        s.append(tick(px, base))
        s.append(f'<text x="{px:.1f}" y="{base+12}" text-anchor="middle" font-size="8" fill="{INK}">{fmt.format(t)}</text>')
    s.append(f'<text x="{x0+plotw/2:.1f}" y="{base+25}" text-anchor="middle" font-size="8.5" fill="{INK}">{esc(xlab)}</text>')
    for i, (lab, v) in enumerate(items):
        y = i * (bh + gap) + 4
        bw = max(1.2, plotw * v / xmax)
        s.append(f'<text x="{label_w}" y="{y+bh*0.8:.1f}" text-anchor="end" font-size="8.5" fill="{INK}">{esc(lab)}</text>')
        s.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{bw:.2f}" height="{bh}" fill="{color}"/>')
        s.append(f'<text x="{x0+bw+6:.1f}" y="{y+bh*0.8:.1f}" font-size="8.2" fill="{INK}">{fmt.format(v)}</text>')
        if drop:
            d, keep = drop[i]
            if d:
                s.append(f'<text x="{x0+plotw+14:.1f}" y="{y+bh*0.62:.1f}" font-size="7.8" fill="{INK}">−{d:,}</text>')
                s.append(f'<text x="{x0+plotw+14:.1f}" y="{y+bh*0.62+8.5:.1f}" font-size="7.4" fill="{GREY}">{keep:.1f}{kept_lab}</text>')
    s.append("</svg>")
    return "".join(s)


def grouped_nature(cats, series, colors, ylab, w=880, hgt=250, ymax=None, fmt="{:.0f}"):
    pad_l, pad_b, pad_t = 46, 54, 10
    plotw = w - pad_l - 10
    ploth = hgt - pad_b - pad_t
    vmax = ymax or max(max(v) for v in series.values()) * 1.05
    ticks = nice_ticks(vmax, 4)
    vtop = ticks[-1] if ticks[-1] >= vmax * 0.98 else ticks[-1] * 1.25
    gw = plotw / len(cats)
    bw = gw * 0.8 / len(series)
    base = pad_t + ploth
    s = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" height="{hgt}" role="img" font-family=\'{FONT}\'>']
    for t in ticks:
        y = base - ploth * t / vtop
        s.append(tick(pad_l, y, axis="y"))
        s.append(f'<text x="{pad_l-6}" y="{y+3:.1f}" text-anchor="end" font-size="8" fill="{INK}">{fmt.format(t)}</text>')
    s.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    s.append(f'<line x1="{pad_l}" y1="{base}" x2="{w-10}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    for i, c in enumerate(cats):
        for j, (nm, vals) in enumerate(series.items()):
            v = vals[i]
            bh = ploth * v / vtop
            x = pad_l + gw * i + gw * 0.1 + bw * j
            s.append(f'<rect x="{x:.2f}" y="{base-bh:.2f}" width="{bw*0.86:.2f}" height="{max(0.6,bh):.2f}" '
                     f'fill="{colors[nm]}"><title>{esc(nm)} {esc(c)}: {v:.1f}</title></rect>')
        s.append(f'<text x="{pad_l+gw*i+gw/2:.1f}" y="{base+13}" text-anchor="middle" font-size="7.9" fill="{INK}">{esc(c)}</text>')
    s.append(f'<text x="{pad_l-30}" y="{pad_t+ploth/2:.1f}" font-size="8.5" fill="{INK}" '
             f'transform="rotate(-90 {pad_l-30} {pad_t+ploth/2:.1f})" text-anchor="middle">{esc(ylab)}</text>')
    s.append("</svg>")
    return "".join(s)


def hist_nature(vals, xlab, ylab, mean_lab, w=880, hgt=232, binw=0.5):
    lo = np.floor(vals.min() / binw) * binw
    hi = np.ceil(vals.max() / binw) * binw
    edges = np.arange(lo, hi + binw, binw)
    cnt, _ = np.histogram(vals, bins=edges)
    pad_l, pad_b, pad_t = 48, 52, 12
    plotw, ploth = w - pad_l - 14, hgt - pad_b - pad_t
    vmax = cnt.max() * 1.06
    yticks = nice_ticks(vmax, 4)
    vtop = yticks[-1] if yticks[-1] >= vmax * 0.98 else yticks[-1] * 1.25
    base = pad_t + ploth
    bw = plotw / len(cnt)
    s = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" height="{hgt}" role="img" font-family=\'{FONT}\'>']
    for t in yticks:
        y = base - ploth * t / vtop
        s.append(tick(pad_l, y, axis="y"))
        s.append(f'<text x="{pad_l-6}" y="{y+3:.1f}" text-anchor="end" font-size="8" fill="{INK}">{t:,.0f}</text>')
    s.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    s.append(f'<line x1="{pad_l}" y1="{base}" x2="{w-14}" y2="{base}" stroke="{INK}" stroke-width="0.8"/>')
    for i, c in enumerate(cnt):
        bh = ploth * c / vtop
        s.append(f'<rect x="{pad_l+bw*i:.2f}" y="{base-bh:.2f}" width="{max(0.8,bw-0.9):.2f}" '
                 f'height="{bh:.2f}" fill="{BAR}"><title>{edges[i]:.2f} – {edges[i+1]:.2f} eV: {c:,}</title></rect>')
    for t in np.arange(np.ceil(lo / 2) * 2, hi + 0.01, 2):
        px = pad_l + plotw * (t - lo) / (hi - lo)
        s.append(tick(px, base))
        s.append(f'<text x="{px:.1f}" y="{base+12}" text-anchor="middle" font-size="8" fill="{INK}">{t:.0f}</text>')
    mu = vals.mean()
    mx = pad_l + plotw * (mu - lo) / (hi - lo)
    s.append(f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{base}" stroke="{INK}" stroke-width="0.8" stroke-dasharray="3 2"/>')
    s.append(f'<text x="{mx+4:.1f}" y="{pad_t+9}" font-size="7.8" fill="{INK}">{esc(mean_lab)}</text>')
    s.append(f'<text x="{pad_l+plotw/2:.1f}" y="{hgt-8}" text-anchor="middle" font-size="8.5" fill="{INK}">{xlab}</text>')
    s.append(f'<text x="{pad_l-32}" y="{pad_t+ploth/2:.1f}" font-size="8.5" fill="{INK}" '
             f'transform="rotate(-90 {pad_l-32} {pad_t+ploth/2:.1f})" text-anchor="middle">{esc(ylab)}</text>')
    s.append("</svg>")
    return "".join(s)


def ramp(p: float) -> str:
    stops = [(0.0, (247, 251, 255)), (0.25, (198, 219, 239)),
             (0.5, (107, 174, 214)), (0.75, (33, 113, 181)), (1.0, (8, 48, 107))]
    p = min(1.0, max(0.0, p))
    for i in range(len(stops) - 1):
        a, b = stops[i], stops[i + 1]
        if a[0] <= p <= b[0]:
            t = (p - a[0]) / (b[0] - a[0])
            c = [a[1][k] + (b[1][k] - a[1][k]) * t for k in range(3)]
            return "#%02x%02x%02x" % tuple(int(round(x)) for x in c)
    return "#08306b"


def fg_on(bg: str) -> str:
    r, g, b = (int(bg[i:i + 2], 16) for i in (1, 3, 5))
    return "#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) / 255 < 0.60 else INK


def colorbar_html(vmax: float, label: str) -> str:
    return (f'<div class="cbar"><div class="grad"></div>'
            f'<div class="ticks"><span>0</span><span>{vmax/2:.0f}</span><span>{vmax:.0f}</span></div></div>'
            f'<div class="cblab">{esc(label)}</div>')


# --------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------
def build(lang: str, sub: Path = SUB) -> Path:
    t = TEXTS[lang]
    data = {n: load(n, sub) for n in SPLITS if (sub / f"{n}.parquet").exists()}
    steps, reb = funnel_from_report(sub)
    tr = data["train"]
    nref = len(tr)

    def comp(df):
        el = Counter()
        for s in df["cat_el"]:
            for e in s:
                el[e] += 1
        y = df["y_relaxed"]
        return {
            "n": len(df), "ads": df["ads"].nunique(), "form": df["formula"].nunique(),
            "fac": df["facet"].nunique(), "el": len(set().union(*df["cat_el"])),
            "mean": y.mean(), "std": y.std(), "p5": y.quantile(.05), "p50": y.median(),
            "p95": y.quantile(.95), "min": y.min(), "max": y.max(),
            "el_share": {k: v / len(df) * 100 for k, v in el.items()},
            "ads_el": df["ads_el"].value_counts().sort_index().to_dict(),
            "fac_cnt": df["facet"].value_counts().to_dict(),
            "form_top": df["formula"].value_counts().head(10).to_dict(),
        }

    C = {n: comp(d) for n, d in data.items()}
    all_fac = Counter()
    for n in data:
        all_fac.update(C[n]["fac_cnt"])
    facets = sorted(all_fac, key=lambda f: (-C["train"]["fac_cnt"].get(f, 0), -all_fac[f]))
    els = sorted(C["train"]["el_share"], key=lambda e: -C["train"]["el_share"][e])
    letters = iter("abcdefghij")

    vals = dict(n_train=f"{C['train']['n']:,}", pct=f"{C['train']['n']/460328*100:.2f}",
                n_ads=C["train"]["ads"], n_form=f"{C['train']['form']:,}", n_fac=C["train"]["fac"],
                mean=f"{C['train']['mean']:.2f}".replace("-", "−"),
                std=f"{C['train']['std']:.2f}")

    def panel(title, cap, body):
        return (f'<section class="panel"><div class="ph"><span class="pl">{next(letters)}</span>'
                f'<h2>{title}</h2></div><p class="cap">{cap}</p>{body}</section>')

    H: list[str] = []
    A = H.append
    A(f"""<!DOCTYPE html><html lang="{'zh-CN' if lang == 'zh' else 'en'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(t['title'])}</title>
<style>
*{{box-sizing:border-box}}
html{{-webkit-font-smoothing:antialiased}}
body{{margin:0;background:#fff;color:#000;font-family:{FONT};
 font-size:10.5px;line-height:{t['lh']}}}
.wrap{{max-width:920px;margin:0 auto;padding:40px 26px 56px}}
h1{{font-size:15.5px;font-weight:700;margin:0 0 3px;letter-spacing:-.1px;line-height:1.4}}
.sub{{font-size:8.8px;color:{GREY};margin:0 0 2px}}
.sub .m,.mono{{font-family:Consolas,"Courier New",monospace;font-size:8.4px}}
.panel{{padding:20px 0 4px;border-top:.8px solid #000;margin-top:24px}}
.panel:first-of-type{{border-top:none;margin-top:16px;padding-top:0}}
.ph{{display:flex;align-items:baseline;gap:7px;margin-bottom:1px}}
.pl{{font-size:12px;font-weight:700;line-height:1.1}}
h2{{font-size:11px;font-weight:700;margin:0}}
.cap{{font-size:8.9px;color:{GREY};margin:2px 0 11px;max-width:790px}}
.grid{{display:grid;grid-template-columns:repeat(5,1fr);margin:4px 0 4px}}
.kpi{{padding:0 12px;border-left:.8px solid #000}}
.kpi:first-child{{padding-left:0;border-left:none}}
.kpi .k{{font-size:8.4px;color:{GREY}}}
.kpi .v{{font-size:15.5px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.4}}
.kpi .d{{font-size:8.2px;color:{GREY}}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
thead th{{font-size:8.5px;font-weight:400;color:{GREY};text-align:right;padding:5px 6px;
 border-top:1.4px solid #000;border-bottom:.8px solid #000}}
thead th:first-child{{text-align:left}}
tbody td{{font-size:9.1px;text-align:right;padding:3.6px 6px;border-bottom:none}}
tbody td:first-child{{text-align:left}}
tbody tr:last-child td{{border-bottom:1.4px solid #000}}
.tn td,.tn th{{padding-left:4px;padding-right:4px}}
.fixed{{table-layout:fixed}}
.legend{{display:flex;gap:13px;flex-wrap:wrap;font-size:8.3px;margin:0 0 5px}}
.legend i{{display:inline-block;width:7px;height:7px;margin-right:4px;vertical-align:middle}}
.hm{{border-spacing:1.5px 1.5px;border-collapse:separate;table-layout:fixed;width:100%}}
.hm th{{font-size:8.3px;font-weight:400;color:{GREY};text-align:center;padding:2px}}
.hm th.row{{text-align:left;color:{INK};font-size:8.7px;width:48px;font-weight:400}}
.hm td{{font-size:8.1px;text-align:center;padding:3px 0}}
.notes{{margin:3px 0 0;padding-left:15px;font-size:9.1px;max-width:810px}}
.notes li{{margin-bottom:4px}}
.chips{{display:flex;flex-wrap:wrap;gap:5px;margin:1px 0 7px}}
.chip{{border:.8px solid #000;padding:1.5px 7px;font-size:8.5px}}
.wl{{font-size:8.7px;color:{GREY};margin:0}}
.wl b{{color:{INK};font-weight:400;letter-spacing:.2px}}
.cbar{{display:inline-block;vertical-align:middle}}
.cbar .grad{{height:7px;width:150px;border:.8px solid #000;
 background:linear-gradient(90deg,#f7fbff 0%,#c6dbef 25%,#6baed6 50%,#2171b5 75%,#08306b 100%)}}
.cbar .ticks{{display:flex;justify-content:space-between;width:150px;font-size:7.4px;line-height:1.2}}
.cblab{{display:inline-block;vertical-align:middle;font-size:7.4px;margin-left:8px;margin-bottom:9px}}
.foot{{margin-top:30px;font-size:8.2px;color:{GREY};text-align:center;border-top:.8px solid #000;padding-top:7px}}
@media(max-width:760px){{.grid{{grid-template-columns:repeat(2,1fr)}}.kpi{{border-left:none;padding:4px 0}}}}
</style></head><body><div class="wrap">""")

    A(f"<h1>{esc(t['title'])}</h1>")
    A(f'<p class="sub">{t["src"]} <span class="m">data/subset/metal_lowidx/</span> · '
      f'{t["geom"]} <span class="m">data/460k/data.lmdb</span>（{t["n460"]}） · '
      f'{t["gen"]} <span class="m">scripts/filter_subset.py</span></p>')

    # a 概览
    kpi = ['<div class="grid">']
    for lab, v, d in t["kpi"]:
        kpi.append(f'<div class="kpi"><div class="k">{lab}</div>'
                   f'<div class="v">{v.format(**vals)}</div><div class="d">{d.format(**vals)}</div></div>')
    kpi.append("</div>")
    body = "".join(kpi) + '<div class="chips" style="margin-top:16px">'
    for c in t["chips"]:
        body += f'<span class="chip">{c}</span>'
    body += (f'</div><p class="wl"><b>{t["wl_label"]}</b> {t["wl"]}</p>')
    A(panel(t["pa_title"], t["pa_cap"], body))

    # b 漏斗
    step_map = t["steps"]
    items = [(step_map.get(s[0].strip(), s[0]), s[1]) for s in steps]
    drops = [(s[2], s[1] / steps[0][1] * 100) for s in steps]
    if reb and reb.get("final", 0) != items[-1][1]:
        items.append((step_map["__rebuild__"], reb.get("final", 0)))
        drops.append((reb.get("drop_empty", 0), reb.get("final", 0) / steps[0][1] * 100))
    body = hbar_nature(items, steps[0][1], [0, 100_000, 200_000, 300_000, 400_000],
                       t["ax_b"], t["kept"], drop=drops)
    body += (f'<p class="cap" style="margin:6px 0 0">'
             + t["pb_note"].format(d1=f"{steps[0][1]-steps[1][1]:,}",
                                   p1=f"{(steps[0][1]-steps[1][1])/steps[0][1]*100:.1f}") + "</p>")
    A(panel(t["pb_title"], t["pb_cap"], body))

    # c 重建
    if reb:
        pct_changed = f"{reb['changed']/max(1,reb['ok'])*100:.1f}"
        body = ('<table class="tn"><colgroup><col style="width:30%"><col style="width:22%"><col></colgroup>'
                f'<thead><tr><th>{t["th_step"][0]}</th><th>{t["th_step"][1]}</th>'
                f'<th style="text-align:left;padding-left:12px">{t["th_step"][2]}</th></tr></thead><tbody>')
        nums = [f"{reb['input']:,}", f"{reb['ok']:,}", f"{reb['fail']}", f"{reb['changed']:,}",
                f"{reb.get('final',0):,}"]
        for (lab, note), num in zip(t["pc_rows"], nums):
            body += (f'<tr><td>{lab}</td><td>{num}</td>'
                     f'<td style="text-align:left;color:{GREY};padding-left:12px">{note.format(pct=pct_changed)}</td></tr>')
        body += "</tbody></table>"
        body += '<ul class="notes" style="margin-top:11px">' + "".join(
            f"<li>{n}</li>" for n in t["pc_notes"]) + "</ul>"
        A(panel(t["pc_title"], t["pc_cap"], body))

    # d 五 split
    body = ('<table class="fixed"><colgroup><col style="width:15.5%">'
            + '<col style="width:7.7%">' * 11 + '</colgroup>'
            + "<thead><tr>" + "".join(f"<th>{h}</th>" for h in t["th_splits"]) + "</tr></thead><tbody>")
    for n in data:
        c = C[n]
        body += (f'<tr><td><span style="display:inline-block;width:7px;height:7px;margin-right:5px;'
                 f'background:{NPG[n]}"></span>{n}</td>'
                 f"<td>{c['n']:,}</td><td>{c['ads']}</td><td>{c['form']:,}</td><td>{c['fac']}</td><td>{c['el']}</td>"
                 f"<td>{c['mean']:.3f}</td><td>{c['std']:.3f}</td><td>{c['p5']:.2f}</td><td>{c['p50']:.2f}</td>"
                 f"<td>{c['p95']:.2f}</td><td>[{c['min']:.2f}, {c['max']:.2f}]</td></tr>")
    body += "</tbody></table>" + f'<p class="cap" style="margin:8px 0 0">{t["pd_note"]}</p>'
    A(panel(t["pd_title"], t["pd_cap"], body))

    # e 标签分布
    A(panel(t["pe_title"], t["pe_cap"].format(mean=f"{C['train']['mean']:.2f}"),
            hist_nature(tr["y_relaxed"].to_numpy(), t["ax_hist_x"], t["ax_hist_y"],
                        t["mean_lab"].format(mean=f"{C['train']['mean']:.2f}"))))

    # f 晶面
    fac_pct = {n: [C[n]["fac_cnt"].get(f, 0) / C[n]["n"] * 100 for f in facets] for n in data}
    body = ('<div class="legend">' + "".join(
        f'<span><i style="background:{NPG[n]}"></i>{n}</span>' for n in data) + "</div>")
    body += grouped_nature(facets, fac_pct, NPG, t["ax_fac_y"], ymax=30, fmt="{:.0f}")
    body += ('<table class="tn fixed" style="margin-top:6px"><colgroup><col style="width:20%">'
             + '<col style="width:16%">' * len(data) + '</colgroup><thead><tr>'
             f'<th>{t["th_facet"]}</th>' + "".join(f"<th>{n}</th>" for n in data) + "</tr></thead><tbody>")
    for f in facets:
        body += (f"<tr><td>{esc(f)}</td>" + "".join(
            f"<td>{C[n]['fac_cnt'].get(f,0):,}<span style='color:{GREY}'> / "
            f"{C[n]['fac_cnt'].get(f,0)/C[n]['n']*100:.1f}%</span></td>" for n in data) + "</tr>")
    body += "</tbody></table>"
    body += (f'<p class="cap" style="margin:8px 0 0">'
             + t["pf_note"].format(n_fac_all=len(facets), n_fac=C["train"]["fac"]) + "</p>")
    A(panel(t["pf_title"], t["pf_cap"], body))

    # g 元素
    body = colorbar_html(40, t["cb_lab"])
    body += (f'<table class="hm"><thead><tr><th class="row">{t["th_el"]}</th>'
             + "".join(f"<th>{n}</th>" for n in data) + "</tr></thead><tbody>")
    for e in els:
        body += f'<tr><th class="row">{e}</th>'
        for n in data:
            v = C[n]["el_share"].get(e, 0.0)
            bg = ramp(v / 40)
            body += f'<td style="background:{bg};color:{fg_on(bg)}">{v:.1f}</td>'
        body += "</tr>"
    body += "</tbody></table>" + f'<p class="cap" style="margin:8px 0 0">{t["pg_note"]}</p>'
    A(panel(t["pg_title"], t["pg_cap"], body))

    # h 吸附物元数
    body = ('<div class="legend">'
            f'<span><i style="background:#C6DBEF"></i>{t["leg_el"][0]}</span>'
            f'<span><i style="background:#6BAED6"></i>{t["leg_el"][1]}</span>'
            f'<span><i style="background:#08306B"></i>{t["leg_el"][2]}</span></div>')
    body += ('<table class="tn fixed"><colgroup><col style="width:18%"><col style="width:30%">'
             + '<col style="width:17.3%">' * 3 + '</colgroup><thead><tr><th>split</th>'
             f'<th style="text-align:left">{t["th_complex"]}</th>'
             f'<th>{t["leg_el"][0]}</th><th>{t["leg_el"][1]}</th><th>{t["leg_el"][2]}</th></tr></thead><tbody>')
    for n in data:
        d = C[n]["ads_el"]
        tot = sum(d.values())
        body += f'<tr><td>{n}</td><td style="text-align:left">'
        body += '<div style="display:flex;height:9px;width:92%;max-width:300px">'
        for k, col in [(1, "#C6DBEF"), (2, "#6BAED6"), (3, "#08306B")]:
            p = d.get(k, 0) / tot * 100
            if p > 0:
                body += f'<div style="width:{p:.2f}%;background:{col}" title="{k} 元素 {p:.1f}%"></div>'
        body += "</div></td>"
        body += "".join(f"<td>{d.get(k,0):,}<span style='color:{GREY}'> / {d.get(k,0)/tot*100:.0f}%</span></td>"
                        for k in (1, 2, 3)) + "</tr>"
    body += "</tbody></table>" + f'<p class="cap" style="margin:8px 0 0">{t["ph_note"]}</p>'
    A(panel(t["ph_title"], t["ph_cap"], body))

    # i 化学式
    top = list(C["train"]["form_top"].items())
    body = hbar_nature([(k, v) for k, v in top], 160, [0, 40, 80, 120, 160],
                       t["ax_form"], t["kept"], color=BAR2, label_w=112, bh=12, gap=6)
    body += (f'<p class="cap" style="margin:6px 0 0">'
             + t["pi_note"].format(n_form=f"{C['train']['form']:,}", pct=f"{top[0][1]/nref*100:.2f}") + "</p>")
    A(panel(t["pi_title"], t["pi_cap"], body))

    # j 注意事项
    body = '<ul class="notes">' + "".join(
        f"<li>{n.format(n_train=vals['n_train'], mean=vals['mean'])}</li>" for n in t["pj_notes"]) + "</ul>"
    A(panel(t["pj_title"], t["pj_cap"], body))

    A(f'<p class="foot">{t["foot"]}</p>')
    A("</div></body></html>")

    tag = "" if sub.name == "metal_lowidx" else f"_{sub.name.split('metal_lowidx')[-1].strip('_')}"
    out = (OUT_ZH if lang == "zh" else OUT_EN).with_name(
        f"subset_{sub.name}{'_zh' if lang == 'zh' else ''}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(H), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--dir", default=str(SUB), help="子集目录，默认 metal_lowidx")
    args = ap.parse_args()
    p = build(args.lang, Path(args.dir))
    print(f"写出 {p}  ({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
