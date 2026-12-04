"""Update compression for slow links: 8-bit stochastic quantisation, and top-k sparsification with error feedback.
Bytes are counted as they would go on the wire."""
from __future__ import annotations

import torch


def none(u: torch.Tensor, state: dict, g: torch.Generator) -> tuple[torch.Tensor, int]:
    return u, 4 * u.numel()


def q8(u: torch.Tensor, state: dict, g: torch.Generator) -> tuple[torch.Tensor, int]:
    scale = u.abs().max().clamp(min=1e-12) / 127
    x = u / scale
    lo = torch.floor(x)
    x = lo + (torch.rand(x.shape, generator=g) < (x - lo)).float()
    return x.clamp(-127, 127) * scale, u.numel() + 4


def topk(u: torch.Tensor, state: dict, g: torch.Generator, frac: float = 0.05) -> tuple[torch.Tensor, int]:
    e = state.get("residual", torch.zeros_like(u))
    v = u + e
    k = max(1, int(frac * v.numel()))
    idx = v.abs().topk(k).indices
    out = torch.zeros_like(v)
    out[idx] = v[idx]
    state["residual"] = v - out
    return out, k * (4 + 4)


CODECS = {"none": none, "q8": q8, "topk": topk}
