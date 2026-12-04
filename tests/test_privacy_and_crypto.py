import numpy as np
import pytest
import torch
from torch import nn

from fsn.privacy.accountant import Accountant, epsilon, sigma_for
from fsn.privacy.dpsgd import dp_step
from fsn.secure import paillier, secagg, shamir


def test_accountant_matches_the_published_mnist_reference():
    # Abadi et al. setting (q=256/60000, sigma=1.1, 60 epochs, delta=1e-5): reported eps about 2.9 with the older
    # conversion; the improved conversion gives a little less.
    q, steps = 256 / 60000, int(60 * 60000 / 256)
    eps, _ = epsilon(q, 1.1, steps, 1e-5)
    assert 2.3 < eps < 3.0


def test_accountant_is_monotone_and_sigma_for_hits_the_target():
    assert epsilon(0.01, 2.0, 1000, 1e-5)[0] < epsilon(0.01, 1.0, 1000, 1e-5)[0]
    assert epsilon(0.01, 1.0, 100, 1e-5)[0] < epsilon(0.01, 1.0, 1000, 1e-5)[0]
    s = sigma_for(3.0, 0.2, 60, 1e-5)
    assert epsilon(0.2, s, 60, 1e-5)[0] <= 3.0 < epsilon(0.2, s * 0.9, 60, 1e-5)[0]
    a = Accountant(1e-5)
    a.step(0.2, s, 60)
    assert a.epsilon == pytest.approx(epsilon(0.2, s, 60, 1e-5)[0], rel=1e-9)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(3, 1)

    def forward(self, x, img=None):
        return self.l(x).squeeze(1)


def test_dp_step_bounds_each_patients_influence():
    torch.manual_seed(0)
    m = Tiny()
    before = torch.cat([p.detach().reshape(-1) for p in m.parameters()]).clone()
    x = torch.randn(8, 3) * 1000  # huge inputs: unclipped gradients would be huge
    y = torch.ones(8)
    g = torch.Generator().manual_seed(0)
    dp_step(m, nn.BCEWithLogitsLoss(), x, torch.zeros(8, 1, 1), y, clip=1.0, sigma=0.0, lr=1.0, expected_batch=8, gen=g)
    after = torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    assert (after - before).norm() <= 1.0 + 1e-5  # mean of 8 clipped gradients


def test_shamir_threshold():
    shares = shamir.split(123456789, 5, 3)
    assert shamir.combine(shares[:3]) == 123456789
    assert shamir.combine([shares[0], shares[2], shares[4]]) == 123456789
    assert shamir.combine(shares[:2]) != 123456789


def test_secure_aggregation_is_exact_hides_updates_and_survives_dropouts():
    rng = np.random.default_rng(0)
    names = [f"h{i}" for i in range(7)]
    ups = {n: rng.normal(0, 0.2, 500) for n in names}
    sites = secagg.new_sites(names)
    rd = secagg.Round(sites, 4)
    for s in sites[:5]:  # two sites drop after key sharing
        rd.submit(s.name, s.masked(ups[s.name], 2.0, rd.pubs))
    total, info = rd.finish(500)
    assert info["dropped"] == ["h5", "h6"]
    assert np.abs(secagg.dequantise(total, 5) - sum(ups[n] for n in names[:5])).max() < 1e-3
    masked = secagg.dequantise(rd.masked["h0"], 1)
    assert abs(np.corrcoef(masked, ups["h0"])[0, 1]) < 0.15


def test_secure_aggregation_refuses_below_threshold():
    sites = secagg.new_sites(["a", "b", "c", "d", "e"])
    rd = secagg.Round(sites, 3)
    for s in sites[:2]:
        rd.submit(s.name, s.masked(np.zeros(10), 1.0, rd.pubs))
    with pytest.raises(RuntimeError):
        rd.finish(10)
    with pytest.raises(ValueError):
        secagg.Round(secagg.new_sites(["a", "b", "c", "d"]), 2)


def test_paillier_adds_under_encryption():
    sk = paillier.keygen(1024)
    c = sk.pub.add(sk.pub.encrypt(41), sk.pub.encrypt(1))
    assert sk.decrypt(c) == 42
    assert sk.decrypt(sk.pub.encrypt(-5)) == -5
