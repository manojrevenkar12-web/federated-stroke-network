"""Shamir secret sharing over a 127-bit prime field, for recovering dropped sites' masks."""
from __future__ import annotations

import secrets

P = 2**127 - 1


def split(secret: int, n: int, t: int) -> list[tuple[int, int]]:
    if not 1 <= t <= n:
        raise ValueError("need 1 <= t <= n")
    coefs = [secret % P] + [secrets.randbelow(P) for _ in range(t - 1)]
    return [(x, sum(c * pow(x, i, P) for i, c in enumerate(coefs)) % P) for x in range(1, n + 1)]


def combine(shares: list[tuple[int, int]]) -> int:
    s = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, (xj, _) in enumerate(shares):
            if i != j:
                num = num * (-xj) % P
                den = den * (xi - xj) % P
        s = (s + yi * num * pow(den, -1, P)) % P
    return s
