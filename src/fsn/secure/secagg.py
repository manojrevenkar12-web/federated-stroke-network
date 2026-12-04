"""Secure aggregation with dropout recovery (Bonawitz et al. 2017, double masking), for a semi-honest server.

Each site quantises its update to integers mod 2^32 and adds (a) a pairwise mask with every other site, derived from an
X25519 key agreement, which cancels in the sum, and (b) a self-mask from its own seed. Both secrets are Shamir-shared
with the other sites. If a site drops after sharing, survivors give the server shares of its key so its pairwise masks
can be removed; for surviving sites they give shares of the self-mask seed. The server learns only the sum."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from fsn.secure import shamir

MOD = 2**32
SCALE = 2**16


def prg(seed: bytes, n: int) -> np.ndarray:
    """AES-CTR keystream as n uint32 values."""
    enc = Cipher(algorithms.AES(seed[:32]), modes.CTR(b"\x00" * 16)).encryptor()
    return np.frombuffer(enc.update(b"\x00" * (4 * n)), dtype=np.uint32).astype(np.uint64)


def quantise(v: np.ndarray, clip: float) -> np.ndarray:
    v = np.clip(v, -clip, clip)
    return (np.round(v * SCALE).astype(np.int64) % MOD).astype(np.uint64)


def dequantise(s: np.ndarray, n_sites: int) -> np.ndarray:
    s = s.astype(np.int64)
    s = np.where(s >= MOD // 2, s - MOD, s)
    return s.astype(np.float64) / SCALE


def _pair_seed(priv: X25519PrivateKey, pub: X25519PublicKey, a: str, b: str) -> bytes:
    shared = priv.exchange(pub)
    info = ("|".join(sorted([a, b]))).encode()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


def _priv_int(priv: X25519PrivateKey) -> int:
    return int.from_bytes(priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()), "big")


def _priv_from_int(x: int) -> X25519PrivateKey:
    return X25519PrivateKey.from_private_bytes(x.to_bytes(32, "big"))


CHUNK = 120  # bits per shared chunk, below the 127-bit field


def _chunks(x: int) -> list[int]:
    return [(x >> (CHUNK * i)) & ((1 << CHUNK) - 1) for i in range(3)]


def _unchunk(parts: list[int]) -> int:
    return sum(p << (CHUNK * i) for i, p in enumerate(parts))


@dataclass
class Site:
    name: str
    priv: X25519PrivateKey = field(default_factory=X25519PrivateKey.generate)
    self_seed: int = field(default_factory=lambda: secrets.randbits(120))
    held: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)  # from site -> {"key"/"seed": share}

    @property
    def pub(self) -> X25519PublicKey:
        return self.priv.public_key()

    def masked(self, update: np.ndarray, clip: float, pubs: dict[str, X25519PublicKey]) -> np.ndarray:
        n = len(update)
        x = quantise(update, clip)
        x = (x + prg(self.self_seed.to_bytes(32, "big"), n)) % MOD
        for other, pk in pubs.items():
            if other == self.name:
                continue
            m = prg(_pair_seed(self.priv, pk, self.name, other), n)
            x = (x + m) % MOD if self.name < other else (x + MOD - m) % MOD
        return x


class Round:
    """One aggregation round. The server object holds only public keys, masked vectors and the shares it is given."""

    def __init__(self, sites: list[Site], threshold: int):
        if threshold <= len(sites) // 2:
            raise ValueError("threshold must exceed half the sites so the server cannot ask for both kinds of share")
        self.sites = {s.name: s for s in sites}
        self.t = threshold
        self.pubs = {s.name: s.pub for s in sites}
        # sites Shamir-share their key and self-mask seed with each other (encrypted point-to-point in practice)
        names = sorted(self.sites)
        for s in sites:
            key_parts = [shamir.split(c, len(names), threshold) for c in _chunks(_priv_int(s.priv))]
            ss = shamir.split(s.self_seed, len(names), threshold)
            for i, other in enumerate(names):
                holder = self.sites[other]
                holder.held[s.name] = {"seed": ss[i], "key": [kp[i] for kp in key_parts]}
        self.masked: dict[str, np.ndarray] = {}

    def submit(self, name: str, vec: np.ndarray) -> None:
        self.masked[name] = vec

    def finish(self, n: int) -> tuple[np.ndarray, dict]:
        survivors = sorted(self.masked)
        dropped = sorted(set(self.sites) - set(survivors))
        if len(survivors) < self.t:
            raise RuntimeError(f"only {len(survivors)} sites responded; at least {self.t} are needed to unmask")
        total = np.zeros(n, np.uint64)
        for v in self.masked.values():
            total = (total + v) % MOD
        # remove survivors' self-masks from seed shares
        for s in survivors:
            shares = [self.sites[h].held[s]["seed"] for h in survivors[: self.t]]
            seed = shamir.combine(shares)
            total = (total + MOD - prg(seed.to_bytes(32, "big"), n)) % MOD
        # remove the pairwise masks survivors share with dropped sites, using the dropped site's reconstructed key
        for d in dropped:
            holders = survivors[: self.t]
            parts = [shamir.combine([self.sites[h].held[d]["key"][c] for h in holders]) for c in range(3)]
            key = _priv_from_int(_unchunk(parts))
            for s in survivors:
                m = prg(_pair_seed(key, self.pubs[s], d, s), n)
                # survivor s added +m if s < d else -m; undo it
                total = (total + MOD - m) % MOD if s < d else (total + m) % MOD
        return total, {"survivors": survivors, "dropped": dropped}


def new_sites(names: list[str]) -> list[Site]:
    return [Site(n) for n in names]


def public_bytes(s: Site) -> bytes:
    return s.pub.public_bytes(Encoding.Raw, PublicFormat.Raw)
