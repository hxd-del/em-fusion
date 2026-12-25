"""资产下载：检查本地缓存，缺失才从 HuggingFace Hub 下载（已下载则跳过）。"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

from em_fusion.inference import constants as C


def _validate_repo_id(repo_id: str) -> None:
    if (not repo_id) or "/" not in repo_id or repo_id.startswith("your-username"):
        raise ValueError(
            "未配置 HuggingFace repo id。请在 em_fusion.inference.constants 里设置 "
            "DEFAULT_REPO_ID（形如 '<user>/<repo>'），或调用 ensure_assets(repo_id=...) 传入。"
        )


def missing_assets(cache_dir: Path) -> list[str]:
    """返回本地缺失（不存在或空文件）的资产相对路径列表。"""
    missing: list[str] = []
    for rel in C.ASSET_FILES:
        p = cache_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            missing.append(rel)
    return missing


def ensure_assets(
    repo_id: str | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    """检查并（按需）下载全部资产，返回 {相对路径: 绝对路径}。

    已下载的文件直接命中本地缓存，不发网络请求；`force=True` 时强制重下。
    """
    repo_id = repo_id or C.DEFAULT_REPO_ID
    cache_dir = Path(cache_dir or C.DEFAULT_CACHE_DIR)
    _validate_repo_id(repo_id)

    todo = C.ASSET_FILES if force else missing_assets(cache_dir)

    if todo:
        if verbose:
            print(f"[em-fusion] 缺失 {len(todo)}/{len(C.ASSET_FILES)} 个资产，下载 → {cache_dir}")
        for rel in todo:
            if verbose:
                print(f"  ↓ {rel}")
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                local_dir=str(cache_dir),
                local_dir_use_symlinks=False,
            )
    elif verbose:
        print(f"[em-fusion] 资产已就位（{len(C.ASSET_FILES)} 个文件）→ {cache_dir}")

    resolved: dict[str, str] = {}
    for rel in C.ASSET_FILES:
        p = cache_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"资产缺失且下载失败: {rel}（{p}）")
        resolved[rel] = str(p)
    return resolved
