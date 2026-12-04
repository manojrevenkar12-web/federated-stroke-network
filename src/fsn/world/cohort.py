"""Simulated stroke patients per hospital, with a 16x16 lesion image, a 90-day outcome, and the data faults real
exports have. The truth (infarct core volume, which records were corrupted) stays in `Truth`; sites only hand over
`SiteData`."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = ["age", "female", "nihss", "onset_min", "sbp", "glucose", "afib", "prior_stroke", "diabetes",
            "hypertension", "thrombolysis", "thrombectomy"]
EDGE_FEATURES = ["age", "fast_ed", "sbp", "onset_min", "afib", "gaze_deviation"]


@dataclass
class SiteData:
    site: str
    country: str
    kind: str
    X: np.ndarray            # (n, len(FEATURES)) raw export, may contain NaN and unit errors
    img: np.ndarray          # (n, 16, 16)
    y: np.ndarray            # (n,) poor outcome (mRS 3-6 at 90 days)
    ids: np.ndarray          # patient pseudonyms (duplicates share one)


@dataclass
class Truth:
    core: np.ndarray
    corrupted_glucose: np.ndarray
    duplicate: np.ndarray
    bad_image: np.ndarray


@dataclass
class Hospital:
    train: SiteData
    test: SiteData
    truth: Truth


@dataclass
class EdgeUnit:
    unit: str
    X: np.ndarray
    y: np.ndarray            # large vessel occlusion


@dataclass
class World:
    hospitals: list[Hospital]
    edge: list[EdgeUnit]
    edge_test: EdgeUnit
    cfg: dict = field(repr=False)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _image(r: np.random.Generator, size: int, core: float, noise: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = r.uniform(4, size - 4, 2)
    rad = 1.0 + 4.5 * core
    lesion = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2)))
    brain = 0.5 + 0.08 * np.sin(xx / 3.0) * np.cos(yy / 4.0)
    img = brain - 0.35 * lesion + r.normal(0, noise, (size, size))
    return np.clip(img, 0, 1).astype(np.float32)


def _patients(r: np.random.Generator, n: int, site: dict, cfg: dict):
    mix = cfg["case_mix"][site["kind"]]
    age = np.clip(r.normal(72 + mix["age_shift"], 12, n), 25, 100)
    female = r.random(n) < 0.48
    nihss = np.clip(np.round(r.gamma(2.0, 4.0, n) + mix["nihss_shift"]), 0, 42)
    onset = np.clip(r.lognormal(np.log(150), 0.6, n), 20, 1440)
    sbp = np.clip(r.normal(160, 25, n), 90, 240)
    afib = r.random(n) < 0.25 + 0.003 * (age - 72)
    diabetes = r.random(n) < 0.28
    glucose = np.clip(r.normal(125 + 45 * diabetes, 30, n), 60, 450)  # mg/dL
    prior = r.random(n) < 0.18
    htn = r.random(n) < 0.65
    lvo = r.random(n) < _sigmoid(-3.0 + 0.18 * nihss + 0.6 * afib)
    lysis = (onset < 270) & (r.random(n) < 0.6)
    ectomy = lvo & site["thrombectomy"] & (onset < 720) & (r.random(n) < 0.8)
    core = np.clip(_sigmoid(-2.2 + 0.11 * nihss + 0.0025 * onset + 1.0 * lvo - 1.2 * ectomy + r.normal(0, 0.5, n)), 0, 1)
    logit = (-2.7 + 0.035 * (age - 72) + 0.12 * nihss + 2.2 * core + 0.006 * (glucose - 125) + 0.35 * afib + 0.3 * prior
             + 0.25 * diabetes - 0.45 * lysis - 0.8 * ectomy + 0.004 * (sbp - 160))
    y = (r.random(n) < _sigmoid(logit)).astype(np.float32)
    X = np.stack([age, female, nihss, onset, sbp, glucose, afib, prior, diabetes, htn, lysis, ectomy], 1).astype(np.float32)
    img = np.stack([_image(r, cfg["image_size"], c, site["noise"]) for c in core])
    return X, img, y, core, lvo


def _faults(r, site, X, img, y, ids, cfg, duplicates: bool = True):
    f = cfg["data_faults"]
    n = len(y)
    g = np.zeros(n, bool)
    if site["id"] == f["glucose_mmol_site"]:
        g = r.random(n) < f["glucose_mmol_share"]
        X[g, FEATURES.index("glucose")] /= 18.0
    bad = np.zeros(n, bool)
    if site["id"] == f["scanner_fault_site"]:
        bad = r.random(n) < f["scanner_fault_share"]
        for i in np.where(bad)[0]:
            img[i] = 0.0 if r.random() < 0.5 else 1.0
    miss = r.random(X.shape) < f["missing_share"]
    miss[:, FEATURES.index("thrombectomy")] = False
    X[miss] = np.nan
    dup = np.zeros(n, bool)
    if duplicates and site["id"] == f["duplicate_site"]:
        k = int(f["duplicate_share"] * n)
        idx = r.choice(n, k, replace=False)
        X, img, y, ids = (np.concatenate([X, X[idx]]), np.concatenate([img, img[idx]]), np.concatenate([y, y[idx]]),
                          np.concatenate([ids, ids[idx]]))
        g = np.concatenate([g, g[idx]])
        bad = np.concatenate([bad, bad[idx]])
        dup = np.concatenate([dup, np.ones(k, bool)])
    return X, img, y, ids, g, bad, dup


def build(cfg: dict, seed: int) -> World:
    root = np.random.default_rng(seed)
    hospitals = []
    for site in cfg["hospitals"]:
        r = np.random.default_rng(root.integers(2**63))
        X, img, y, core, _ = _patients(r, site["n"], site, cfg)
        ids = np.array([f"{site['id']}-{i:05d}" for i in range(len(y))])
        n_test = int(cfg["test_share"] * len(y))
        perm = r.permutation(len(y))
        te, tr = perm[:n_test], perm[n_test:]
        # the same export faults hit the site's live data at prediction time (no duplicates: one prediction per patient)
        Xtr, imgtr, ytr, idtr, g, bad, dup = _faults(r, site, X[tr].copy(), img[tr].copy(), y[tr].copy(), ids[tr], cfg)
        Xte, imgte, yte, idte, *_ = _faults(r, site, X[te].copy(), img[te].copy(), y[te].copy(), ids[te], cfg, duplicates=False)
        core_tr = np.concatenate([core[tr], np.zeros(len(ytr) - len(tr))])
        hospitals.append(Hospital(
            train=SiteData(site["id"], site["country"], site["kind"], Xtr, imgtr, ytr, idtr),
            test=SiteData(site["id"], site["country"], site["kind"], Xte, imgte, yte, idte),
            truth=Truth(core_tr, g, dup, bad)))
    e = cfg["edge"]
    r = np.random.default_rng(root.integers(2**63))
    units = []

    def edge_cases(n):
        age = np.clip(r.normal(73, 12, n), 25, 100)
        nihss = np.clip(np.round(r.gamma(2.0, 4.0, n)), 0, 42)
        afib = r.random(n) < 0.27
        lvo = r.random(n) < _sigmoid(-3.0 + 0.18 * nihss + 0.6 * afib)
        fast_ed = np.clip(np.round(nihss / 4.2 + 2.0 * lvo + r.normal(0, 1.0, n)), 0, 9)
        gaze = (r.random(n) < 0.15 + 0.5 * lvo).astype(float)
        X = np.stack([age, fast_ed, np.clip(r.normal(165, 25, n), 90, 240), np.clip(r.lognormal(np.log(90), 0.6, n), 10, 900),
                      afib, gaze], 1).astype(np.float32)
        return X, lvo.astype(np.float32)

    for u in range(e["units"]):
        n = int(r.integers(e["cases"][0], e["cases"][1] + 1))
        X, y = edge_cases(n)
        units.append(EdgeUnit(f"ambulance-{u:02d}", X, y))
    Xt, yt = edge_cases(3000)
    return World(hospitals, units, EdgeUnit("edge-test", Xt, yt), cfg)
