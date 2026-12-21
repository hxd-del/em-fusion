
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="HER_MXene 5 折交叉验证 runner")
    parser.add_argument("--config", type=str, default="configs/her_mxene_finetune.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="只打印每折命令，不实际训练")
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    with open(args.config, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    base_output = base.get("output_dir", "./checkpoints/her_mxene_finetune")
    lmdb = base["data"]["train_lmdb"]
    base_run = base.get("run_name", "her_mxene_finetune")

    finetune_script = str(root / "scripts" / "finetune_mxene.py")

    for fold in range(args.start_fold, args.folds + 1):
        cfg = copy.deepcopy(base)
        cfg["data"]["train_text_parquet"] = f"data/her_mxene/folds/fold{fold}/train.parquet"
        cfg["data"]["val_sets"] = [{
            "name": f"fold{fold}",
            "lmdb": lmdb,
            "text_parquet": f"data/her_mxene/folds/fold{fold}/val.parquet",
        }]
        cfg["output_dir"] = f"{base_output}/fold{fold}"
        cfg["run_name"] = f"{base_run}_fold{fold}"

        per_fold_cfg = root / "data" / "her_mxene" / "folds" / f"fold{fold}" / f"config_{base_run}.yaml"
        per_fold_cfg.parent.mkdir(parents=True, exist_ok=True)
        with open(per_fold_cfg, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

        cmd = [sys.executable, finetune_script, "--config", str(per_fold_cfg)]
        print(f"\n[run_mxene_cv] fold {fold}/{args.folds}: {' '.join(cmd)}")
        if args.dry_run:
            continue

        ret = subprocess.run(cmd, cwd=str(root))
        if ret.returncode != 0:
            print(f"[run_mxene_cv] fold {fold} 失败（exit {ret.returncode}），中断。")
            sys.exit(ret.returncode)

    print(f"\n[run_mxene_cv] 全部 {args.folds} 折完成。聚合指标：python scripts/eval_mxene_cv.py")


if __name__ == "__main__":
    main()
