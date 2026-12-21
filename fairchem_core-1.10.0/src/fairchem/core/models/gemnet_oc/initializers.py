
from __future__ import annotations

from functools import partial

import torch


def _standardize(kernel):
    eps = 1e-6
    axis = [0, 1] if len(kernel.shape) == 3 else 1
    var, mean = torch.var_mean(kernel, dim=axis, unbiased=True, keepdim=True)
    return (kernel - mean) / (var + eps) ** 0.5


def he_orthogonal_init(tensor: torch.Tensor) -> torch.Tensor:
    tensor = torch.nn.init.orthogonal_(tensor)

    fan_in = tensor.shape[:-1].numel() if len(tensor.shape) == 3 else tensor.shape[1]

    with torch.no_grad():
        tensor.data = _standardize(tensor.data)
        tensor.data *= (1 / fan_in) ** 0.5

    return tensor


def grid_init(tensor: torch.Tensor, start: int = -1, end: int = 1) -> torch.Tensor:
    fan_in = tensor.shape[1]

    with torch.no_grad():
        data = torch.linspace(
            start, end, fan_in, device=tensor.device, dtype=tensor.dtype
        ).expand_as(tensor)
        tensor.copy_(data)

    return tensor


def log_grid_init(tensor: torch.Tensor, start: int = -4, end: int = 0) -> torch.Tensor:
    fan_in = tensor.shape[1]

    with torch.no_grad():
        data = torch.logspace(
            start, end, fan_in, device=tensor.device, dtype=tensor.dtype
        ).expand_as(tensor)
        tensor.copy_(data)

    return tensor


def get_initializer(name, **init_kwargs):
    name = name.lower()
    if name == "heorthogonal":
        initializer = he_orthogonal_init
    elif name == "zeros":
        initializer = torch.nn.init.zeros_
    elif name == "grid":
        initializer = grid_init
    elif name == "loggrid":
        initializer = log_grid_init
    else:
        raise UserWarning(f"Unknown initializer: {name}")

    return partial(initializer, **init_kwargs)
