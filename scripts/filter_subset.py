"""
filter_subset.py
----------------
从 460k 全量筛出「金属 + 低指数面 + 吸附物<=3元素 + 位点非空」的干净子集，
并把训练集文本换成用初始结构重建的无泄漏版本。

筛选规则（默认值即当前要求）
============================
1. 催化剂只保留 18 种过渡/贵金属及其合金：
   Fe Co Ni Cu Ru Rh Pd Ag Pt Au Ir Ti V Cr Mn Zn Mo W
   化学式里出现任一非白名单元素（S/P/Si/Se/Al/Ga/Hf/Zr/Y/Sn/Te/... ，
   以及氧化物、硫化物、磷化物、硅化物、氮化物、氢化物）就整条丢弃。
2. 晶面只保留低指数面：max(|h|,|k|,|l|) <= 1，
   即 (100)(010)(001)(110)(101)(011)(111) 及带负号的等价写法。
3. 吸附物元素种类 <= 3。
4. 位点段近邻表面元素非空（剔除 18.3 万条脱附/未找到位点的样本）。
5. 训练集位点段改用 pos（初始结构）重建，消除「空段=弱吸附」的标签泄漏，
   与四个 val_*_init 集的文本口径保持一致。

输出
====
data/subset/metal_lowidx/
    train.parquet / val_*.parquet   （sid / string / y_relaxed / text_complete）
    REPORT.txt
    sids.txt

用法
====
    python scripts/filter_subset.py                      # 默认规则 + 重建（推荐）
    python scripts/filter_subset.py --no-rebuild         # 跳过重建，只筛
    python scripts/filter_subset.py --low-index-max 2    # 放宽到 (211)(221)(210) 等
    python scripts/filter_subset.py --dry-run            # 只打印漏斗
"""

from __future__ import annotations

import argparse
import importlib.util
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

ALLOY = [
    "Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Pt", "Au", "Ir",
    "Ti", "V", "Cr", "Mn", "Zn", "Mo", "W",
]
ALLOY_SET = set(ALLOY)

TRAIN_SRC = DATA / "train_460k.parquet"
TRAIN_LMDB = DATA / "460k" / "data.lmdb"
# name -> (文本 parquet, 对应几何 LMDB)
VAL_SRCS = {
    "val_id": (DATA / "val_id_init.parquet", DATA / "val_id" / "data.lmdb"),
    "val_ood_ads": (DATA / "val_ood_ads_init.parquet", DATA / "val_ood_ads" / "data.lmdb"),
    "val_ood_cat": (DATA / "val_ood_cat_init.parquet", DATA / "val_ood_cat" / "data.lmdb"),
    "val_ood_both": (DATA / "val_ood_both_init.parquet", DATA / "val_ood_both" / "data.lmdb"),
}

ELEM_RE = re.compile(r"[A-Z][a-z]?")
SEG3_RE = re.compile(r"^\[([^\]]*)\]\s*\[([^\]]*)\]$")


def _load_rebuild_mod():
    spec = importlib.util.spec_from_file_location(
        "rebuild_text", ROOT / "scripts" / "rebuild_text.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def elements(s: str) -> set[str]:
    return set(ELEM_RE.findall(s))


def parse(df: pd.DataFrame) -> pd.DataFrame:
    parts = df["string"].str.split(r" \[SEP\] ", regex=True, expand=True)
    out = pd.DataFrame(index=df.index)
    out["sid"] = df["sid"].values
    out["string"] = df["string"].values
    out["y"] = df["y_relaxed"].values
    out["ads"] = parts[0].fillna("").str.strip()

    cat = parts[1].fillna("").str.strip()
    m = cat.str.extract(r"^(.*?)\s*\((-?\d+)\s+(-?\d+)\s+(-?\d+)\)$")
    out["formula"] = m[0].fillna("").str.strip()
    out["facet"] = cat.str.extract(r"\(([^)]*)\)$")[0].fillna("").str.strip()
    out["hmax"] = m[[1, 2, 3]].astype("float").abs().max(axis=1)
    out["hkl"] = cat.str.extract(r"\(([^)]*)\)$")[0].fillna("").str.strip()

    seg = parts[2].fillna("").str.strip()
    m3 = seg.str.extract(SEG3_RE)
    out["site"] = m3[0].fillna("").str.strip()
    out["nb"] = m3[1].fillna("").str.strip()
    out["ads_el"] = out["ads"].map(lambda s: len(elements(s)))
    out["cat_el"] = out["formula"].map(elements)
    return out


def apply_rules(p: pd.DataFrame, low_index_max: int, tag: str, include_nb: bool = True):
    keep = np.ones(len(p), dtype=bool)
    funnel = [(f"{tag} 原始", len(p))]

    keep &= p["cat_el"].map(lambda s: 0 < len(s) and s <= ALLOY_SET).values
    funnel.append(("催化剂元素全在白名单", int(keep.sum())))

    keep &= (p["hmax"] <= low_index_max).values
    funnel.append((f"低指数面 max|hkl|<={low_index_max}", int(keep.sum())))

    keep &= ((p["ads_el"] >= 1) & (p["ads_el"] <= 3)).values
    funnel.append(("吸附物元素<=3", int(keep.sum())))

    if include_nb:
        keep &= (p["nb"] != "").values
        funnel.append(("近邻表面元素非空", int(keep.sum())))
    return p[keep].copy(), funnel


def rebuild_split(p: pd.DataFrame, reader, rb, bond_tol: float) -> tuple[pd.DataFrame, dict]:
    """用 pos（初始结构）重建第三段，返回新表与统计。"""
    stats = {"ok": 0, "fail": 0, "changed": 0, "nb_empty_after": 0}
    strings, flags = [], []
    for sid, old in zip(p["sid"], p["string"]):
        rec = reader.record(int(sid))
        seg3, ok = ("[] []", False) if rec is None else rb.build_third_segment(rec, "init", bond_tol)
        if not ok:
            seg3 = rb.EMPTY_MARKER
            flags.append(0)
            stats["fail"] += 1
        else:
            flags.append(1)
            stats["ok"] += 1
        segs = [s.strip() for s in old.split("[SEP]")]
        while len(segs) < 3:
            segs.append(rb.EMPTY_MARKER)
        new = " [SEP] ".join(segs[:2] + [seg3])
        strings.append(new)
        if seg3 != segs[2]:
            stats["changed"] += 1

    out = p.copy()
    out["string"] = strings
    out["text_complete"] = flags
    m3 = out["string"].str.split(r" \[SEP\] ", regex=True, expand=True)[2].fillna("")
    m3 = m3.str.strip().str.extract(SEG3_RE)
    out["nb"] = m3[1].fillna("").str.strip()
    out["site"] = m3[0].fillna("").str.strip()
    stats["nb_empty_after"] = int((out["nb"] == "").sum())
    return out, stats


def composition(p: pd.DataFrame, name: str, nref: int | None = None) -> list[str]:
    L = [f"----- {name} -----"]
    pct = f"  (占原始 {len(p)/nref*100:.1f}%)" if nref else ""
    L.append(f"  样本数 {len(p):,}{pct}")
    L.append(f"  吸附物 {p['ads'].nunique()}  化学式 {p['formula'].nunique()}  "
             f"晶面 {p['facet'].nunique()}  催化剂元素 {len(set().union(*p['cat_el']))}")
    y = p["y"]
    L.append(f"  y_relaxed  mean {y.mean():.3f}  std {y.std():.3f}  "
             f"p5 {y.quantile(.05):.2f}  p50 {y.median():.2f}  p95 {y.quantile(.95):.2f}  "
             f"[{y.min():.2f}, {y.max():.2f}]")
    L.append("  晶面: " + ", ".join(f"({k}) {v:,}" for k, v in p["facet"].value_counts().items()))
    c = Counter()
    for s in p["cat_el"]:
        for e in s:
            c[e] += 1
    L.append("  元素覆盖: " + ", ".join(f"{k} {v/len(p)*100:.1f}%" for k, v in c.most_common()))
    L.append("  吸附物元数: " + str(p["ads_el"].value_counts().sort_index().to_dict()))
    L.append("  化学式 Top10: " + ", ".join(f"{k} {v}" for k, v in p["formula"].value_counts().head(10).items()))
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-index-max", type=int, default=1)
    ap.add_argument("--out-dir", default=str(DATA / "subset" / "metal_lowidx_v2"))
    ap.add_argument("--no-rebuild", action="store_true", help="不重建位点段，直接用原文本")
    ap.add_argument("--bond-tol", type=float, default=1.1,
                    help="键判据 d <= tol*(r_cov_i+r_cov_j)；1.0 可复现 relaxed 原文本，"
                         "初始结构键略长，1.1 可覆盖全部样本")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    L: list[str] = []
    A = L.append

    A("=" * 80)
    A("筛选报告：金属合金 + 低指数面 + 吸附物≤3元素 + 位点非空")
    A("=" * 80)
    A(f"数据源   : {TRAIN_SRC.relative_to(ROOT)}  （几何对应 data/460k/data.lmdb，460,328 条）")
    A(f"低指数面 : max(|h|,|k|,|l|) <= {args.low_index_max}")
    A(f"催化剂   : {' '.join(ALLOY)}  （共 {len(ALLOY)} 种，任一非白名单元素即剔除）")
    A(f"位点段   : 近邻表面元素非空" + ("；并用初始结构重建（无泄漏）" if not args.no_rebuild else ""))
    A("")

    raw_train = pd.read_parquet(TRAIN_SRC)
    p_tr = parse(raw_train)

    # 顺序：元素/晶面/吸附物（不依赖几何） -> 用 pos 重建第三段 -> 再判近邻非空
    cand, funnel = apply_rules(p_tr, args.low_index_max, "train", include_nb=args.no_rebuild)
    kept: dict[str, pd.DataFrame] = {}
    stats, n_ok = None, len(cand)

    if not args.no_rebuild:
        rb = _load_rebuild_mod()
        reader = rb.LmdbReader(str(TRAIN_LMDB))
        before = len(cand)
        cand, stats = rebuild_split(cand, reader, rb, args.bond_tol)
        n_ok = len(cand)
        cand = cand[cand["nb"] != ""].copy()
    else:
        cand = cand[cand["nb"] != ""].copy()
    funnel.append(("近邻表面元素非空", len(cand)))
    kept["train"] = cand

    A("== 漏斗 ==")
    prev = None
    for step, n in funnel:
        A(f"  {step:26s} {n:8,}" + ("" if prev is None else f"   -{prev-n:,}"))
        prev = n
    A("")

    if not args.no_rebuild:
        A(f"== 位点段重建（source=pos，tol={args.bond_tol:.2f}）==")
        A(f"  train   : {before:,} 条 -> 成功 {stats['ok']:,} / 失败 {stats['fail']:,}"
          f"，段内容改变 {stats['changed']:,}")
        A(f"            重建后近邻为空再剔除 {n_ok - len(cand):,}，保留 {len(cand):,}")
        A("")

    for name, (path, lmdb_path) in VAL_SRCS.items():
        if not path.exists():
            A(f"[跳过] {name}: 缺 {path.name}")
            continue
        vp = parse(pd.read_parquet(path))
        kv, _ = apply_rules(vp, args.low_index_max, name, include_nb=args.no_rebuild)
        line = f"  {name:14s}: {len(vp):,} -> 前三规则 {len(kv):,}"
        if not args.no_rebuild:
            b0 = len(kv)
            vreader = rb.LmdbReader(str(lmdb_path))
            kv, s3 = rebuild_split(kv, vreader, rb, args.bond_tol)
            kv = kv[kv["nb"] != ""].copy()
            line += f" -> 重建成功 {s3['ok']:,} / 失败 {s3['fail']:,} -> 保留 {len(kv):,}"
        A(line)
        kept[name] = kv
    A("")

    nref = len(cand)
    for name, kp in kept.items():
        L.extend(composition(kp, name, None if name == "train" else nref))
        A("")

    # 标签偏移提示
    A("----- 口径提示 -----")
    A("  · 顺序为「先重建、后筛近邻」：第四条规则在 pos 文本上判定，")
    A("    不依赖弛豫结果，避免了按弛豫是否脱附挑样本的选择偏差。")
    A(f"    原 460k 全量 mean y = {p_tr['y'].mean():.3f}，最终子集 mean y = {cand['y'].mean():.3f}。")
    A("  · 五个 split 的位点段均用同一规则（pos, tol=%.2f）重建，口径一致、无弛豫泄漏。" % args.bond_tol)
    A("  · 子集仅 %s 条，建议在预训练权重上微调，而非从零训练。" % f"{len(cand):,}")
    A("")

    txt = "\n".join(L)
    print(txt)
    if args.dry_run:
        print("\n[dry-run] 未写文件")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, kp in kept.items():
        cols = ["sid", "string", "y_relaxed"]
        o = kp.rename(columns={"y": "y_relaxed"})
        if "text_complete" in o:
            cols.append("text_complete")
        o[cols].to_parquet(out_dir / f"{name}.parquet", index=False)
    cand[["sid"]].to_csv(out_dir / "sids.txt", index=False, header=False)
    (out_dir / "REPORT.txt").write_text(txt, encoding="utf-8")
    print(f"\n已写入 {out_dir}")


if __name__ == "__main__":
    main()
