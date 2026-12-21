
from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch_geometric.data import Batch

from fairchem.core.common.typing import assert_is_instance
from fairchem.core.datasets.lmdb_dataset import data_list_collater

from .optimizable import OptimizableBatch, OptimizableUnitCellBatch
from .optimizers.lbfgs_torch import LBFGS

if TYPE_CHECKING:
    from fairchem.core.trainers import BaseTrainer


def ml_relax(
    batch: Batch,
    model: BaseTrainer,
    steps: int,
    fmax: float,
    relax_opt: dict[str] | None = None,
    relax_cell: bool = False,
    relax_volume: bool = False,
    save_full_traj: bool = True,
    transform: torch.nn.Module | None = None,
    mask_converged: bool = True,
):
    relax_opt = relax_opt or {}
    if not hasattr(batch, "pbc"):
        OptimizableBatch.ignored_changes = {"pbc"}

    batches = deque([batch])
    relaxed_batches = []
    while batches:
        batch = batches.popleft()
        oom = False
        ids = batch.sid

        if relax_cell or relax_volume:
            optimizable = OptimizableUnitCellBatch(
                batch.clone(),
                trainer=model,
                transform=transform,
                mask_converged=mask_converged,
                hydrostatic_strain=relax_volume,
            )
        else:
            optimizable = OptimizableBatch(
                batch.clone(),
                trainer=model,
                transform=transform,
                mask_converged=mask_converged,
            )

        traj_dir = relax_opt.get("traj_dir")
        relax_opt.update({"traj_dir": Path(traj_dir) if traj_dir is not None else None})

        optimizer = LBFGS(
            optimizable_batch=optimizable,
            save_full_traj=save_full_traj,
            traj_names=ids,
            **relax_opt,
        )

        e: RuntimeError | None = None
        try:
            optimizer.run(fmax=fmax, steps=steps)
            relaxed_batches.append(optimizable.batch)
        except RuntimeError as err:
            e = err
            oom = True
            torch.cuda.empty_cache()

        if oom:
            data_list = batch.to_data_list()
            if len(data_list) == 1:
                raise assert_is_instance(e, RuntimeError)
            logging.info(
                f"Failed to relax batch with size: {len(data_list)}, splitting into two..."
            )
            mid = len(data_list) // 2
            batches.appendleft(
                data_list_collater(data_list[:mid], otf_graph=optimizable.otf_graph)
            )
            batches.appendleft(
                data_list_collater(data_list[mid:], otf_graph=optimizable.otf_graph)
            )

    OptimizableBatch.ignored_changes = {}

    relaxed_batch = Batch.from_data_list(relaxed_batches)

    if isinstance(relaxed_batch.sid, list):
        relaxed_batch.sid = [sid for sid_list in relaxed_batch.sid for sid in sid_list]

    return relaxed_batch
