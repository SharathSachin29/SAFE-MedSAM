"""Prostate V1/V2 episodic adapter TTA primitives (3 steps, AdamW lr=5e-4)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict

import torch
import torch.nn as nn


def binary_entropy_map(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = probs.clamp(min=eps, max=1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


def snapshot_state(module: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in module.state_dict().items())


def restore_state(module: nn.Module, snap: Dict[str, torch.Tensor]) -> None:
    dev = next(module.parameters()).device
    sd = module.state_dict()
    module.load_state_dict(
        OrderedDict((k, v.detach().to(device=dev, dtype=sd[k].dtype).clone()) for k, v in snap.items()),
        strict=True,
    )


def verify_exact_restore(module: nn.Module, snap: Dict[str, torch.Tensor]) -> bool:
    dev = next(module.parameters()).device
    for k, v in module.state_dict().items():
        if not torch.equal(v, snap[k].to(device=dev, dtype=v.dtype)):
            return False
    return True
