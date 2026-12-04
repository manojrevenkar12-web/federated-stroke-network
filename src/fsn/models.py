"""Models small enough to train on a hospital workstation: a fused tabular + image network for 90-day outcome, and a
small network for pre-hospital large-vessel-occlusion triage on ambulance devices."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from fsn.world.cohort import FEATURES

# Fixed, published normalisation so every site scales the same way without sharing data.
MEAN = np.array([72, 0.5, 9, 180, 160, 135, 0.25, 0.18, 0.28, 0.65, 0.4, 0.1], np.float32)
SCALE = np.array([12, 0.5, 7, 150, 25, 45, 0.43, 0.38, 0.45, 0.48, 0.49, 0.3], np.float32)
EDGE_MEAN = np.array([73, 3, 165, 110, 0.27, 0.3], np.float32)
EDGE_SCALE = np.array([12, 2.5, 25, 80, 0.44, 0.46], np.float32)


def scale(X: np.ndarray) -> np.ndarray:
    return ((X - MEAN) / SCALE).astype(np.float32)


def scale_edge(X: np.ndarray) -> np.ndarray:
    return ((X - EDGE_MEAN) / EDGE_SCALE).astype(np.float32)


class OutcomeNet(nn.Module):
    def __init__(self, n_tab: int = len(FEATURES)):
        super().__init__()
        self.img = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(4, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                 nn.Linear(8 * 4 * 4, 12), nn.ReLU())
        self.tab = nn.Sequential(nn.Linear(n_tab, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(36, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, x, img):
        return self.head(torch.cat([self.tab(x), self.img(img.unsqueeze(1))], 1)).squeeze(1)


class TriageNet(nn.Module):
    def __init__(self, n: int = 6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, img=None):
        return self.net(x).squeeze(1)


def flat(m: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def load_flat(m: nn.Module, v: torch.Tensor) -> None:
    i = 0
    with torch.no_grad():
        for p in m.parameters():
            k = p.numel()
            p.copy_(v[i:i + k].view_as(p))
            i += k


def flops_per_sample(m: nn.Module) -> float:
    """Rough forward FLOPs; training is counted as three times forward."""
    if isinstance(m, OutcomeNet):
        conv = 2 * (16 * 16 * 4 * 9) + 2 * (8 * 8 * 8 * 4 * 9)
        dense = 2 * (128 * 12 + 12 * 24 + 36 * 12 + 12)
        return float(conv + dense)
    return float(2 * sum(p.numel() for p in m.parameters()))
