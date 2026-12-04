"""DP-SGD on a hospital: per-patient gradients (torch.func), clipped to norm C, Gaussian noise σC added to the sum,
Poisson-sampled batches so the accountant's sampling assumption holds."""
from __future__ import annotations

import torch
from torch.func import functional_call, grad, vmap


def dp_step(model, loss_fn, xb, ib, yb, clip: float, sigma: float, lr: float, expected_batch: float, gen: torch.Generator):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, x, im, y):
        out = functional_call(model, p, (x.unsqueeze(0), im.unsqueeze(0)))
        return loss_fn(out, y.unsqueeze(0))

    if len(yb) > 0:
        g = vmap(grad(loss_one), in_dims=(None, 0, 0, 0))(params, xb, ib, yb)
        norms = torch.sqrt(sum(v.reshape(len(yb), -1).pow(2).sum(1) for v in g.values()))
        factor = (clip / (norms + 1e-12)).clamp(max=1.0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            s = (g[name] * factor.view(-1, *([1] * (g[name].dim() - 1)))).sum(0) if len(yb) > 0 else torch.zeros_like(p)
            noise = torch.normal(0.0, sigma * clip, size=p.shape, generator=gen)
            p.sub_(lr * (s + noise) / expected_batch)
