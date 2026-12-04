"""Runs every design on dev or held-out seeds and writes reports/{dev,heldout}.json."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from statistics import mean, pstdev

import numpy as np

from fsn import analytics
from fsn.fl.run import Design, mia_noise_floor, run
from fsn.paths import REPORTS, load
from fsn.world.cohort import build


def jobs(seed: int) -> list[tuple[str, dict]]:
    d = load("designs")
    h, e = d["hospital"], d["edge"]
    out = []
    for group in ("designs", "privacy_curve", "leakage"):
        for name, kw in h[group].items():
            out.append((name, {**h["common"], **kw}))
    for rule in h["attack_rules"]:
        out.append((f"attack_{rule}", {**h["common"], "rule": rule, "attack": h["attack"]}))
    for name, kw in e["designs"].items():
        out.append((name, {**e["common"], **kw}))
    return out


def _one(args):
    seed, name, kw = args
    world = build(load("world"), seed)
    r = run(world, Design(name=name, **kw), seed)
    r.pop("quality_reports", None) if name != "fedavg" else None
    return seed, name, r


def _extras(seed: int) -> dict:
    world = build(load("world"), seed)
    from fsn.fl.run import _sites
    _, te, _, _ = _sites(world, Design(name="x"))
    rng = np.random.default_rng(seed)
    return {"analytics": analytics.run(world, key_bits=2048, laplace_scale=2.0, seed=seed),
            "mia_noise_floor": mia_noise_floor(te, rng),
            "patients": {h.train.site: int(len(h.train.y) + len(h.test.y)) for h in world.hospitals},
            "edge_cases": int(sum(len(u.y) for u in world.edge))}


NUMERIC = ["auroc", "worst_site_auroc", "brier", "ece", "epsilon", "mia_advantage", "bytes_up", "bytes_down", "co2_g", "kwh",
           "seconds", "best_round", "rounds_to_target", "co2_to_target_g", "bytes_to_target", "recovered_dropouts", "aborted_rounds",
           "own_site_auroc", "auroc_min_site_model"]


def summarise(per_seed: dict[str, list[dict]]) -> dict:
    out = {}
    for name, rs in per_seed.items():
        s = {}
        for k in NUMERIC:
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                s[k] = mean(vals)
                s[k + "_sd"] = pstdev(vals) if len(vals) > 1 else 0.0
        sites = {}
        for r in rs:
            for site, v in (r.get("per_site") or {}).items():
                sites.setdefault(site, []).append(v)
        if sites:
            s["per_site"] = {k: mean(v) for k, v in sites.items()}
        out[name] = s
    return out


def run_set(which: str, workers: int = 2) -> dict:
    cfg = load("world")
    seeds = cfg[f"{which}_seeds"]
    tasks = [(s, n, kw) for s in seeds for n, kw in jobs(s)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, tasks))
        extras = dict(zip(seeds, ex.map(_extras, seeds), strict=True))
    per: dict[str, list[dict]] = {}
    for _, name, r in results:
        r.pop("curve", None)
        per.setdefault(name, []).append(r)
    local_per_site = {}
    out = {"set": which, "seeds": seeds, "summary": summarise(per), "per_seed": per,
           "quality": per["fedavg"][0].get("quality_reports"), "extras": {str(k): v for k, v in extras.items()},
           "local_per_site": local_per_site, "run_at": datetime.now(UTC).isoformat(timespec="seconds")}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{which}.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return out
