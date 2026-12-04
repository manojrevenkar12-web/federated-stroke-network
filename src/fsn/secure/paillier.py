"""Paillier additively homomorphic encryption, for federated analytics: sites encrypt counts and sums under the
analyst's public key, the coordinator adds ciphertexts, only the analyst can decrypt the total."""
from __future__ import annotations

import math
import secrets

from cryptography.hazmat.primitives.asymmetric import rsa


class PublicKey:
    def __init__(self, n: int):
        self.n, self.n2, self.g = n, n * n, n + 1

    def encrypt(self, m: int) -> int:
        while True:
            r = secrets.randbelow(self.n)
            if r > 0 and math.gcd(r, self.n) == 1:
                break
        return (pow(self.g, m % self.n, self.n2) * pow(r, self.n, self.n2)) % self.n2

    def add(self, a: int, b: int) -> int:
        return (a * b) % self.n2


class PrivateKey:
    def __init__(self, p: int, q: int):
        self.pub = PublicKey(p * q)
        self.lam = math.lcm(p - 1, q - 1)
        self.mu = pow((pow(self.pub.g, self.lam, self.pub.n2) - 1) // self.pub.n, -1, self.pub.n)

    def decrypt(self, c: int) -> int:
        n = self.pub.n
        m = ((pow(c, self.lam, self.pub.n2) - 1) // n) * self.mu % n
        return m - n if m > n // 2 else m


def keygen(bits: int = 2048) -> PrivateKey:
    # reuse a vetted prime generator: the primes of a fresh RSA key
    k = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    nums = k.private_numbers()
    return PrivateKey(nums.p, nums.q)
