"""Energy and CO2 per round from compute and traffic, by the site's grid. Device efficiencies and the network energy
per byte are stated assumptions, as in the README."""
from __future__ import annotations

J_PER_FLOP = {"hospital": 2.0e-10, "edge": 6.0e-10, "server": 1.5e-10}
J_PER_BYTE = 0.06 * 3.6e6 / 1e9   # 0.06 kWh per GB
J_TO_KWH = 1 / 3.6e6


def grams(joules: float, g_per_kwh: float) -> float:
    return joules * J_TO_KWH * g_per_kwh
