"""
rebuild_text.py
---------------
重建 CatBERT 三段文本的第三段（位点 / 近邻信息）。

两个动机
========

1) 28.6% 的样本第三段为空
   实测 data/train_100k.parquet 中 28.6% 的样本第三段是 `[] []`，例如
       "NH [SEP] Al20Rh8 (2 1 1) [SEP] [] []"
   位点信息恰恰是文本相对几何读出最具互补性的部分，缺失可惜。

2) 现有文本疑似来自弛豫结构（标签泄漏）
   反向验证：以「共价半径之和」为键判据、最小镜像 PBC 距离，
   在已有文本的样本上重建第三段并与原文本比对：

       坐标来源      tol    位型一致    结合元素一致
       pos (初始)    1.00     ~42%         ~17%
       pos_relaxed   1.00    89.5%        98.2%

   元素一致率 98.2% 基本锁定了原始构造规则：
       键 ⇔ d(i,j) <= r_cov(i) + r_cov(j)，坐标取 **pos_relaxed**。

   IS2RE 任务的输入只有初始结构，因此原文本携带了弛豫后几何的信息，
   构成对 y_relaxed 的**标签泄漏**：多模态增益可能部分来自泄漏而非化学语义。

   本脚本默认 --source init，即只用初始结构重建**全部**样本的第三段，
   产出无泄漏文本；--source relaxed 可复现原始（泄漏）版本作对照。

使用方式
========
    # 1. 验证重建规则（在已有文本的样本上比对）
    python scripts/rebuild_text.py --validate 600 --source relaxed --bond-tol 1.0

    # 2. 生成无泄漏文本（推荐，重建所有样本）
    python scripts/rebuild_text.py \
        --parquet data/train_100k.parquet \
        --out data/train_100k_init.parquet \
        --source init --mode all

    # 3. 仅补全空段、保留原有文本（不消除泄漏）
    python scripts/rebuild_text.py --source relaxed --mode fill
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from ase.data import chemical_symbols, covalent_radii

EMPTY_MARKER = "[] []"
SITE_NAMES = {1: "atop", 2: "bridge"}

# 最小镜像卷积所需的 27 个相邻晶胞平移
_CELL_OFFSETS = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=float,
)


def site_name(n: int) -> str:
    """单个吸附原子键合的表面原子数 → 位型。"""
    return SITE_NAMES.get(n, "hollow")


def _min_image_dist(pos: np.ndarray, cell: np.ndarray, src: int, targets: np.ndarray):
    """src 原子到 targets 各原子的最小镜像距离（考虑 PBC）。"""
    shifts = _CELL_OFFSETS @ cell                            # (27, 3)
    delta = pos[targets][None, :, :] + shifts[:, None, :] - pos[src]
    return np.linalg.norm(delta, axis=-1).min(axis=0)        # (len(targets),)


def build_third_segment(
    rec: dict,
    source: str = "init",
    bond_tol: float = 1.0,
) -> tuple[str, bool]:
    """
    重建第三段：`[结合吸附原子 + 结合表面原子 + 位型] [次邻近表面原子]`

    参数
    ----
    source   : "init" 用 pos（无泄漏）；"relaxed" 用 pos_relaxed（复现原始）
    bond_tol : 键判据 d <= bond_tol · (r_cov_i + r_cov_j)

    返回 (segment, ok)；ok=False 表示无吸附质或未检出任何键。
    """
    key = "pos_relaxed" if source == "relaxed" else "pos"
    if rec.get(key) is None:
        return EMPTY_MARKER, False

    pos = np.asarray(rec[key], dtype=float)
    cell = np.asarray(rec["cell"], dtype=float).reshape(3, 3)
    z = np.asarray(rec["atomic_numbers"]).reshape(-1).astype(int)
    tags = np.asarray(rec["tags"]).reshape(-1).astype(int)

    ads_idx = np.where(tags == 2)[0]
    slab_idx = np.where(tags != 2)[0]
    if len(ads_idx) == 0 or len(slab_idx) == 0:
        return EMPTY_MARKER, False

    radii = covalent_radii[np.clip(z, 0, len(covalent_radii) - 1)]

    # 吸附原子 → 表面原子 的键
    per_ads: dict[int, np.ndarray] = {}
    for a in ads_idx:
        dmin = _min_image_dist(pos, cell, a, slab_idx)
        bonded = slab_idx[dmin <= bond_tol * (radii[a] + radii[slab_idx])]
        if len(bonded):
            per_ads[int(a)] = bonded
    if not per_ads:
        return EMPTY_MARKER, False

    binding_ads = sorted(per_ads.keys())
    binding_slab = sorted({int(s) for v in per_ads.values() for s in v})
    site = site_name(max(len(v) for v in per_ads.values()))

    # 次邻近：与结合表面原子成键、且不在结合层内的其他表面原子
    binding_set = set(binding_slab)
    neighbors: set[int] = set()
    rest = np.array([i for i in slab_idx if int(i) not in binding_set], dtype=int)
    if len(rest):
        for s in binding_slab:
            dmin = _min_image_dist(pos, cell, s, rest)
            hit = rest[dmin <= bond_tol * (radii[s] + radii[rest])]
            neighbors.update(int(x) for x in hit)

    def syms(indices):
        return [chemical_symbols[z[i]] for i in indices]

    first = " ".join(syms(binding_ads) + syms(binding_slab) + [site])
    second = " ".join(syms(sorted(neighbors)))
    return f"[{first}] [{second}]", True


def split_segments(text: str) -> list[str]:
    return [s.strip() for s in text.split("[SEP]")]


def _site_of(seg: str) -> str | None:
    for name in ("atop", "bridge", "hollow"):
        if name in seg:
            return name
    return None


def _head_elems(seg: str) -> list[str]:
    head = seg.split("]")[0].strip("[ ")
    return sorted(w for w in head.split() if w not in ("atop", "bridge", "hollow"))


def _tail_elems(seg: str) -> list[str]:
    parts = seg.split("[")
    return sorted(parts[2].strip("] ").split()) if len(parts) > 2 else []


class LmdbReader:
    def __init__(self, lmdb_path: str, sid_map_cache: str | None = None):
        self.path = Path(lmdb_path)
        self.env = lmdb.open(
            str(self.path),
            subdir=self.path.is_dir(),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        cache = sid_map_cache or (str(self.path) + ".sid2idx.pkl")
        if not Path(cache).exists():
            raise FileNotFoundError(
                f"缺少 sid→idx 映射缓存 {cache}；先加载一次数据集以生成该缓存。"
            )
        with open(cache, "rb") as f:
            self.sid_to_idx = pickle.load(f)

    def record(self, sid: int) -> dict | None:
        idx = self.sid_to_idx.get(int(sid))
        if idx is None:
            return None
        with self.env.begin() as txn:
            raw = txn.get(str(idx).encode())
        if raw is None:
            return None
        obj = pickle.loads(raw)
        return dict(obj.__dict__) if not isinstance(obj, dict) else obj


def run_validate(df: pd.DataFrame, reader: LmdbReader, n: int, source: str, bond_tol: float):
    """在已有完整文本的样本上重建并比对，用于确认规则与坐标来源。"""
    complete = df[~df["string"].str.contains(r"\[\] \[\]", regex=True)].head(n)
    print(f"[validate] {len(complete)} 条已有文本样本 | source={source} bond_tol={bond_tol}")

    site_hit = head_hit = tail_hit = both_hit = total = 0
    examples = []
    for sid, text in zip(complete["sid"], complete["string"]):
        rec = reader.record(sid)
        if rec is None:
            continue
        rebuilt, ok = build_third_segment(rec, source, bond_tol)
        if not ok:
            continue
        total += 1
        orig = split_segments(text)[2]
        s_ok = _site_of(orig) == _site_of(rebuilt)
        h_ok = _head_elems(orig) == _head_elems(rebuilt)
        t_ok = _tail_elems(orig) == _tail_elems(rebuilt)
        site_hit += s_ok
        head_hit += h_ok
        tail_hit += t_ok
        both_hit += s_ok and h_ok
        if len(examples) < 4:
            examples.append((orig, rebuilt, s_ok and h_ok))

    if total == 0:
        print("[validate] 没有可比对样本")
        return

    print(f"\n  可比对样本       : {total}")
    print(f"  位型一致率       : {site_hit / total * 100:.1f}%")
    print(f"  结合元素一致率   : {head_hit / total * 100:.1f}%")
    print(f"  近邻元素一致率   : {tail_hit / total * 100:.1f}%")
    print(f"  位型+结合元素    : {both_hit / total * 100:.1f}%")
    print("\n  样例（原始 / 重建）：")
    for orig, rebuilt, ok in examples:
        print(f"    [{'OK ' if ok else 'DIFF'}] 原始: {orig}")
        print(f"           重建: {rebuilt}")
    if source == "relaxed" and head_hit / total > 0.9:
        print(
            "\n  [判读] 高一致率说明原始文本由**弛豫后结构**生成。IS2RE 输入仅有初始结构，"
            "\n         故原文本对 y_relaxed 存在标签泄漏，应改用 --source init 生成训练文本。"
        )


def main():
    parser = argparse.ArgumentParser(description="重建 CatBERT 文本第三段（位点信息）")
    parser.add_argument("--parquet", type=str, default="data/train_100k.parquet")
    parser.add_argument("--lmdb", type=str, default="data/100k/train/data.lmdb")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--sid-map", type=str, default=None)
    parser.add_argument("--bond-tol", type=float, default=1.0)
    parser.add_argument(
        "--source",
        choices=["init", "relaxed"],
        default="init",
        help="init=仅用初始结构（无泄漏，推荐）；relaxed=复现原始构造（含泄漏）",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "fill"],
        default="all",
        help="all=重建所有样本（配合 init 可消除泄漏）；fill=只补空段",
    )
    parser.add_argument("--validate", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    reader = LmdbReader(args.lmdb, args.sid_map)

    if args.validate:
        run_validate(df, reader, args.validate, args.source, args.bond_tol)
        return

    empty_mask = df["string"].str.contains(r"\[\] \[\]", regex=True).to_numpy()
    n_empty = int(empty_mask.sum())
    targets = np.arange(len(df)) if args.mode == "all" else np.where(empty_mask)[0]
    print(
        f"[rebuild] {args.parquet}: {len(df):,} 行，空第三段 {n_empty:,} "
        f"({n_empty / len(df) * 100:.1f}%)\n"
        f"[rebuild] source={args.source} mode={args.mode} bond_tol={args.bond_tol} "
        f"→ 待处理 {len(targets):,} 行"
    )
    if args.source == "init":
        print("[rebuild] 使用初始结构：产出文本不含弛豫信息（无标签泄漏）")

    new_strings = df["string"].tolist()
    complete_flags = (~empty_mask).astype(int).tolist()
    rebuilt_n = failed_n = 0

    for pos_i in targets:
        sid = int(df["sid"].iloc[pos_i])
        rec = reader.record(sid)
        if rec is None:
            failed_n += 1
            continue
        seg3, ok = build_third_segment(rec, args.source, args.bond_tol)
        if not ok:
            # 保持原样（可能本就为空）；标记为不完整
            complete_flags[pos_i] = 0
            failed_n += 1
            continue
        segs = split_segments(new_strings[pos_i])
        while len(segs) < 3:
            segs.append(EMPTY_MARKER)
        segs[2] = seg3
        new_strings[pos_i] = " [SEP] ".join(segs)
        complete_flags[pos_i] = 1
        rebuilt_n += 1
        if rebuilt_n % 10000 == 0:
            print(f"  已重建 {rebuilt_n:,} / {len(targets):,}")

    out_df = df.copy()
    out_df["string"] = new_strings
    out_df["text_complete"] = complete_flags

    out_path = args.out or str(
        Path(args.parquet).with_name(f"{Path(args.parquet).stem}_{args.source}.parquet")
    )
    out_df.to_parquet(out_path, index=False)

    total_complete = int(out_df["text_complete"].sum())
    print(
        f"\n[rebuild] 成功 {rebuilt_n:,} | 失败 {failed_n:,}\n"
        f"[rebuild] 完整文本占比: {total_complete:,}/{len(df):,} "
        f"({total_complete / len(df) * 100:.1f}%)\n"
        f"[rebuild] 已写入: {out_path}\n"
        f"          新增列 text_complete（0/1），dataset 读取后送入门控。"
    )


if __name__ == "__main__":
    main()
