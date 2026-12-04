"""Federated analytics for exploratory analysis: each hospital encrypts its counts and sums under the analyst's
Paillier key; the coordinator multiplies ciphertexts (adds plaintexts) without being able to read them; the analyst
decrypts only the network totals, and can add Laplace noise before anything is published."""
from __future__ import annotations

import time

import numpy as np

from fsn.quality import gate
from fsn.secure import paillier
from fsn.world.cohort import FEATURES, World

STATS = ["patients", "poor_outcome", "age_x10", "nihss_x10", "thrombectomy", "lvo_onset_lt_270"]


def site_stats(X: np.ndarray, y: np.ndarray) -> list[int]:
    a, n, o = FEATURES.index("age"), FEATURES.index("nihss"), FEATURES.index("onset_min")
    return [len(y), int(y.sum()), int(np.round(X[:, a] * 10).sum()), int(np.round(X[:, n] * 10).sum()),
            int(X[:, FEATURES.index("thrombectomy")].sum()), int((X[:, o] < 270).sum())]


def run(world: World, key_bits: int = 2048, laplace_scale: float = 0.0, seed: int = 0) -> dict:
    t0 = time.time()
    sk = paillier.keygen(key_bits)
    pk = sk.pub
    keygen_s = time.time() - t0
    rng = np.random.default_rng(seed)
    plain = np.zeros(len(STATS), dtype=np.int64)
    acc = None
    ciphertext_bytes = 0
    t1 = time.time()
    for h in world.hospitals:
        clean, _ = gate.clean(h.train)
        v = site_stats(clean.X, clean.y)
        plain += np.array(v)
        enc = [pk.encrypt(x) for x in v]
        ciphertext_bytes += sum((c.bit_length() + 7) // 8 for c in enc)
        acc = enc if acc is None else [pk.add(a, b) for a, b in zip(acc, enc, strict=True)]
    enc_s = time.time() - t1
    total = [sk.decrypt(c) for c in acc]
    released = [float(x + (rng.laplace(0, laplace_scale) if laplace_scale > 0 else 0.0)) for x in total]
    return {"stats": dict(zip(STATS, total, strict=True)), "matches_plaintext": bool(np.array_equal(np.array(total), plain)),
            "released": dict(zip(STATS, released, strict=True)), "keygen_seconds": keygen_s, "encrypt_add_seconds": enc_s,
            "ciphertext_bytes": ciphertext_bytes, "sites": len(world.hospitals), "key_bits": key_bits,
            "mean_age": total[2] / 10 / total[0], "poor_outcome_rate": total[1] / total[0]}
