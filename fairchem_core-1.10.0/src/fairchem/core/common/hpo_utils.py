
from __future__ import annotations

import math

from ray import tune


def tune_reporter(
    iters,
    train_metrics,
    val_metrics,
    test_metrics=None,
    metric_to_opt: str = "val_loss",
    min_max: str = "min",
) -> None:
    train = label_metric_dict(train_metrics, "train")
    val = label_metric_dict(val_metrics, "val")
    if math.isnan(val[metric_to_opt]):
        if min_max == "min":
            val[metric_to_opt] = 100000.0
        if min_max == "max":
            val[metric_to_opt] = 0.0
    test = label_metric_dict(test_metrics, "test") if test_metrics else {}
    tune.report(**iters, **train, **val, **test)


def label_metric_dict(metric_dict, split):
    new_dict = {}
    for key in metric_dict:
        new_dict[f"{split}_{key}"] = metric_dict[key]
    return new_dict
