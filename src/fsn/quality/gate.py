"""Ingestion checks each site runs before its data reaches training: schema, units, ranges, duplicates, missing
values and image quality. Nothing leaves the site; the report (counts only) is shared with the coordinator."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fsn.world.cohort import FEATURES, SiteData

RANGES = {"age": (18, 110), "female": (0, 1), "nihss": (0, 42), "onset_min": (0, 2880), "sbp": (60, 280),
          "glucose": (40, 600), "afib": (0, 1), "prior_stroke": (0, 1), "diabetes": (0, 1), "hypertension": (0, 1),
          "thrombolysis": (0, 1), "thrombectomy": (0, 1)}


@dataclass
class Report:
    site: str
    rows_in: int
    duplicates_removed: int = 0
    glucose_converted: int = 0
    out_of_range_set_missing: int = 0
    missing_imputed: int = 0
    images_quarantined: int = 0
    rows_out: int = 0
    notes: list[str] = field(default_factory=list)


def image_ok(img: np.ndarray) -> tuple[bool, str]:
    """Blank or saturated slices, or slices with almost no structure, are scanner faults."""
    if not np.isfinite(img).all():
        return False, "non-finite pixels"
    if img.std() < 0.02:
        return False, "flat image"
    if (img >= 0.99).mean() > 0.6 or (img <= 0.01).mean() > 0.6:
        return False, "saturated or blank"
    return True, ""


TEMPLATE = None


def _template(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return (0.5 + 0.08 * np.sin(xx / 3.0) * np.cos(yy / 4.0)).astype(np.float32)


def clean(d: SiteData, impute: dict[str, float] | None = None, inference: bool = False) -> tuple[SiteData, Report]:
    """Training mode drops duplicates and quarantines bad images. Inference mode keeps every patient: a faulty image is
    replaced by a neutral template so the prediction rests on the clinical data, and the report says so."""
    rep = Report(d.site, len(d.y))
    X, img, y, ids = d.X.copy(), d.img.copy(), d.y.copy(), d.ids.copy()
    # 1. duplicates: same pseudonym exported twice
    _, first = np.unique(ids, return_index=True)
    keep = np.zeros(len(ids), bool)
    keep[first] = True
    if inference:
        keep[:] = True
    rep.duplicates_removed = int((~keep).sum())
    X, img, y, ids = X[keep], img[keep], y[keep], ids[keep]
    # 2. units: glucose below 35 is not plausible in mg/dL but is in mmol/L
    g = FEATURES.index("glucose")
    mmol = np.isfinite(X[:, g]) & (X[:, g] < 35)
    X[mmol, g] *= 18.0
    rep.glucose_converted = int(mmol.sum())
    # 3. ranges
    for j, f in enumerate(FEATURES):
        lo, hi = RANGES[f]
        bad = np.isfinite(X[:, j]) & ((X[:, j] < lo) | (X[:, j] > hi))
        rep.out_of_range_set_missing += int(bad.sum())
        X[bad, j] = np.nan
    # 4. missing values: site medians (or values supplied by the federation)
    miss = ~np.isfinite(X)
    rep.missing_imputed = int(miss.sum())
    med = {f: float(np.nanmedian(X[:, j])) for j, f in enumerate(FEATURES)}
    if impute:
        med.update(impute)
    for j, f in enumerate(FEATURES):
        X[miss[:, j], j] = med[f]
    # 5. images
    ok = np.array([image_ok(im)[0] for im in img])
    rep.images_quarantined = int((~ok).sum())
    if inference:
        img[~ok] = _template(img.shape[-1])
    else:
        X, img, y, ids = X[ok], img[ok], y[ok], ids[ok]
    rep.rows_out = len(y)
    if rep.glucose_converted:
        rep.notes.append(f"{rep.glucose_converted} glucose values looked like mmol/L and were converted")
    return SiteData(d.site, d.country, d.kind, X, img, y, ids), rep


def passthrough(d: SiteData) -> SiteData:
    """No gate: only what training cannot run without (missing values filled with 0)."""
    X = np.nan_to_num(d.X.copy(), nan=0.0)
    return SiteData(d.site, d.country, d.kind, X, d.img, d.y, d.ids)
