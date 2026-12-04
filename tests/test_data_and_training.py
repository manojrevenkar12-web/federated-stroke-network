import numpy as np
import pytest
import torch

from fsn import analytics
from fsn.attacks import mia
from fsn.fl import aggregate, compress
from fsn.fl.run import Design, run
from fsn.paths import load
from fsn.quality import gate
from fsn.world.cohort import FEATURES, build


@pytest.fixture(scope="module")
def world():
    cfg = load("world")
    return build(cfg, 7)


def test_gate_fixes_units_duplicates_and_bad_images(world):
    for h in world.hospitals:
        clean, rep = gate.clean(h.train)
        t = h.truth
        assert rep.duplicates_removed == int(t.duplicate.sum())
        # a few corrupted values were also blanked by missingness, so they are imputed rather than converted
        assert rep.glucose_converted >= 0.9 * int((t.corrupted_glucose & ~t.duplicate).sum())
        assert np.isfinite(clean.X).all()
        assert len(np.unique(clean.ids)) == len(clean.ids)
        assert all(gate.image_ok(im)[0] for im in clean.img)
        g = clean.X[:, FEATURES.index("glucose")]
        assert g.min() >= 40


def test_inference_gate_keeps_every_patient(world):
    h = world.hospitals[3]
    clean, rep = gate.clean(h.test, inference=True)
    assert len(clean.y) == len(h.test.y)


def test_robust_rules_resist_one_huge_update():
    good = [torch.ones(5) * 0.1 for _ in range(6)]
    bad = good + [torch.ones(5) * -100]
    w = [1.0] * 7
    assert aggregate.fedavg(bad, w).mean() < -10
    for r in ("trimmed_mean", "median", "norm_clip"):
        assert aggregate.RULES[r](bad, w).mean() > 0


def test_codecs_count_bytes_and_keep_signal():
    g = torch.Generator().manual_seed(0)
    u = torch.randn(1000)
    _, b0 = compress.none(u, {}, g)
    q, b1 = compress.q8(u, {}, g)
    s, b2 = compress.topk(u, {}, g)
    assert b0 == 4000 and b1 < 1100 and b2 < b1
    assert torch.nn.functional.cosine_similarity(q, u, 0) > 0.99


def test_membership_advantage():
    assert mia.advantage(np.zeros(100), np.ones(100)) == pytest.approx(1.0)
    r = np.random.default_rng(0)
    assert mia.advantage(r.random(2000), r.random(2000)) < 0.08


def test_federated_beats_local_and_secure_matches_plain(world):
    fast = dict(rounds=6)
    fed = run(world, Design("fedavg", **fast), 1)
    sec = run(world, Design("secure", secure=True, **fast), 1)
    loc = run(world, Design("local", mode="local", **fast), 1)
    assert fed["auroc"] > loc["auroc"]
    assert abs(fed["auroc"] - sec["auroc"]) < 0.02
    assert fed["co2_g"] > 0 and fed["bytes_up"] > 0


def test_private_run_reports_its_budget(world):
    r = run(world, Design("dp", dp_target_eps=3.0, rounds=3, batch=64, dp_lr=0.3, dp_clip=3.0), 1)
    assert r["epsilon"] <= 3.0 + 1e-6
    assert len(r["sigma_by_site"]) == len(world.hospitals)


def test_ambulance_federation_recovers_dropped_units(world):
    r = run(world, Design("edge", task="triage", secure=True, rounds=8, batch=16), 1)
    assert r["recovered_dropouts"] > 0 and r["auroc"] > 0.8


def test_encrypted_analytics_match_plaintext(world):
    out = analytics.run(world, key_bits=1024)
    assert out["matches_plaintext"]
    assert 60 < out["mean_age"] < 85


def test_platform_code_never_reads_the_truth():
    from fsn.paths import ROOT
    for part in ("fl", "quality", "secure", "privacy", "transport", "attacks"):
        for p in (ROOT / "src" / "fsn" / part).rglob("*.py"):
            assert ".truth" not in p.read_text(), f"{p} reads the simulated truth"
