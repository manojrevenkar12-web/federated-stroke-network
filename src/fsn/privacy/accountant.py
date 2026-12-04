"""Rényi DP accountant for the sampled Gaussian mechanism (Mironov, Talwar, Zhang 2019), integer orders, with the
improved RDP-to-(ε, δ) conversion of Balle et al. 2020. Each hospital tracks its own budget."""
from __future__ import annotations

import math

ORDERS = list(range(2, 64)) + [80, 96, 128, 192, 256]


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of one step at integer order alpha with sampling rate q and noise multiplier sigma."""
    if q == 0:
        return 0.0
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    log_a = -math.inf
    for k in range(alpha + 1):
        log_coef = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        term = log_coef + k * math.log(q) + (alpha - k) * math.log(1 - q) + (k * k - k) / (2 * sigma ** 2)
        log_a = _log_add(log_a, term)
    return log_a / (alpha - 1)


def epsilon(q: float, sigma: float, steps: int, delta: float) -> tuple[float, int]:
    """(ε, best order) after `steps` steps."""
    best, best_a = math.inf, ORDERS[0]
    for a in ORDERS:
        rdp = steps * rdp_sampled_gaussian(q, sigma, a)
        eps = rdp + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best:
            best, best_a = eps, a
    return max(best, 0.0), best_a


class Accountant:
    def __init__(self, delta: float):
        self.delta = delta
        self.rdp = [0.0] * len(ORDERS)

    def step(self, q: float, sigma: float, n: int = 1) -> None:
        for i, a in enumerate(ORDERS):
            self.rdp[i] += n * rdp_sampled_gaussian(q, sigma, a)

    @property
    def epsilon(self) -> float:
        best = math.inf
        for a, r in zip(ORDERS, self.rdp, strict=True):
            best = min(best, r + math.log1p(-1 / a) - (math.log(self.delta) + math.log(a)) / (a - 1))
        return max(best, 0.0)


def sigma_for(target_eps: float, q: float, steps: int, delta: float, lo: float = 0.3, hi: float = 50.0) -> float:
    """Smallest noise multiplier that keeps ε at or below the target after `steps` steps (bisection)."""
    if epsilon(q, hi, steps, delta)[0] > target_eps:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        if epsilon(q, mid, steps, delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi
