"""Aggregation rules. FedAvg weights updates by sample count; the robust rules bound what a few poisoned sites can do."""
from __future__ import annotations

import torch


def fedavg(updates: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    w = torch.tensor(weights, dtype=torch.float32)
    return (torch.stack(updates) * (w / w.sum()).unsqueeze(1)).sum(0)


def trimmed_mean(updates: list[torch.Tensor], weights: list[float], trim: float = 0.2) -> torch.Tensor:
    u = torch.stack(updates)
    k = int(trim * len(updates))
    s, _ = torch.sort(u, 0)
    return s[k: len(updates) - k].mean(0) if len(updates) - 2 * k > 0 else s.median(0).values


def median(updates: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    return torch.stack(updates).median(0).values


def norm_clip(updates: list[torch.Tensor], weights: list[float], factor: float = 2.0) -> torch.Tensor:
    """Clip each update to `factor` × the median update norm, then FedAvg. Works with secure aggregation if sites clip."""
    norms = torch.stack([u.norm() for u in updates])
    bound = factor * norms.median()
    clipped = [u * min(1.0, float(bound / (n + 1e-12))) for u, n in zip(updates, norms, strict=True)]
    return fedavg(clipped, weights)


RULES = {"fedavg": fedavg, "trimmed_mean": trimmed_mean, "median": median, "norm_clip": norm_clip}
