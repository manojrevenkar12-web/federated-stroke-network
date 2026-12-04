"""Poisoned sites: one flips its labels; one scales its update to push the model off course (model replacement)."""
from __future__ import annotations

import torch


def flip_labels(y: torch.Tensor) -> torch.Tensor:
    return 1.0 - y


def boost(update: torch.Tensor, factor: float = -6.0) -> torch.Tensor:
    return update * factor
