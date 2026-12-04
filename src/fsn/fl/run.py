"""One federated (or local, or pooled) training run on a simulated network, and its measurements."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch import nn

from fsn import energy
from fsn.attacks import mia, poison
from fsn.fl import aggregate, compress
from fsn.models import OutcomeNet, TriageNet, flat, flops_per_sample, load_flat, scale, scale_edge
from fsn.privacy.accountant import Accountant, sigma_for
from fsn.privacy.dpsgd import dp_step
from fsn.quality import gate
from fsn.secure import secagg
from fsn.world.cohort import World


@dataclass
class Design:
    name: str
    task: str = "outcome"            # outcome (hospitals) or triage (ambulances)
    mode: str = "federated"          # federated, local, central
    rounds: int = 40
    local_epochs: int = 1
    lr: float = 0.05
    batch: int = 32
    rule: str = "fedavg"
    prox_mu: float = 0.0
    secure: bool = False
    secure_clip: float = 4.0
    dp_sigma: float | None = None
    dp_target_eps: float | None = None   # each site picks its own noise to meet this budget over the planned rounds
    dp_clip: float = 1.0
    dp_lr: float = 0.5
    delta: float = 1e-5
    codec: str = "none"
    gate: bool = True
    attack: dict = field(default_factory=dict)   # {"flip": [site], "boost": [site]}
    participation: float = 1.0
    target_auroc: float | None = None
    early_stop: bool = True


class _Tensors:
    def __init__(self, X, img, y):
        self.X = torch.tensor(X)
        self.img = torch.tensor(img) if img is not None else torch.zeros(len(y), 1, 1)
        self.y = torch.tensor(y)


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def _predict(model, t: _Tensors) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(t.X, t.img)).numpy()


def _losses(model, t: _Tensors) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return nn.functional.binary_cross_entropy_with_logits(model(t.X, t.img), t.y, reduction="none").numpy()


def _train_local(model, t: _Tensors, d: Design, g: torch.Generator, global_vec, acct: Accountant | None, flip: bool,
                 val: list[_Tensors] | None = None, sigma: float | None = None):
    """Local training. With `val`, keep the epoch with the lowest validation loss (used by local-only and pooled runs)."""
    model.train()
    best, best_vec = math.inf, None
    y = poison.flip_labels(t.y) if flip else t.y
    n = len(y)
    loss_fn = nn.BCEWithLogitsLoss()
    sigma = sigma if sigma is not None else d.dp_sigma
    if sigma is not None:
        q = min(1.0, d.batch / n)
        steps = max(1, int(round(d.local_epochs * n / d.batch)))
        for _ in range(steps):
            m = torch.rand(n, generator=g) < q
            dp_step(model, loss_fn, t.X[m], t.img[m], y[m], d.dp_clip, sigma, d.dp_lr, q * n, g)
        acct.step(q, sigma, steps)
        return
    opt = torch.optim.SGD(model.parameters(), lr=d.lr, momentum=0.9, weight_decay=1e-4)
    for _ in range(d.local_epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, d.batch):
            idx = perm[i:i + d.batch]
            opt.zero_grad()
            loss = loss_fn(model(t.X[idx], t.img[idx]), y[idx])
            if d.prox_mu > 0 and global_vec is not None:
                loss = loss + d.prox_mu / 2 * (torch.cat([p.reshape(-1) for p in model.parameters()]) - global_vec).pow(2).sum()
            loss.backward()
            opt.step()
        if val is not None:
            vl = _val_loss(model, val)
            if vl < best:
                best, best_vec = vl, flat(model)
            model.train()
    if best_vec is not None:
        load_flat(model, best_vec)


def _split(t: _Tensors, share: float, seed: int) -> tuple[_Tensors, _Tensors]:
    """Each site keeps a validation slice for federated evaluation; the server only sees validation losses."""
    n = len(t.y)
    perm = np.random.default_rng(seed).permutation(n)
    k = max(2, int(share * n))
    v, r = perm[:k], perm[k:]

    def take(idx):
        out = _Tensors.__new__(_Tensors)
        out.X, out.img, out.y = t.X[idx], t.img[idx], t.y[idx]
        return out
    return take(r), take(v)


def _sites(world: World, d: Design):
    """Training and test tensors per participant, after the site's own quality gate."""
    reports = []
    if d.task == "triage":
        tr = [(u.unit, "EDGE", *_split(_Tensors(scale_edge(u.X), None, u.y), 0.2, i)) for i, u in enumerate(world.edge)]
        te = _Tensors(scale_edge(world.edge_test.X), None, world.edge_test.y)
        return tr, {"all": te}, reports, None
    tr, te = [], {}
    for h in world.hospitals:
        if d.gate:
            clean, rep = gate.clean(h.train)
            reports.append(rep.__dict__)
            test, _ = gate.clean(h.test, inference=True)
        else:
            clean = gate.passthrough(h.train)
            test = gate.passthrough(h.test)
        tr.append((h.train.site, h.train.country, *_split(_Tensors(scale(clean.X), clean.img, clean.y), 0.15, len(tr))))
        te[h.test.site] = _Tensors(scale(test.X), test.img, test.y)
    allX = torch.cat([t.X for t in te.values()])
    te["all"] = _Tensors(allX.numpy(), torch.cat([t.img for t in te.values()]).numpy(), torch.cat([t.y for t in te.values()]).numpy())
    return tr, te, reports, None


def _val_loss(model, vals: list[_Tensors]) -> float:
    tot, n = 0.0, 0
    for v in vals:
        if len(v.y):
            tot += float(_losses(model, v).sum())
            n += len(v.y)
    return tot / max(n, 1)


def _evaluate(model, te: dict) -> dict:
    p = _predict(model, te["all"])
    y = te["all"].y.numpy()
    out = {"auroc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)), "ece": _ece(p, y)}
    per = {}
    for k, t in te.items():
        if k == "all" or len(np.unique(t.y.numpy())) < 2:
            continue
        per[k] = float(roc_auc_score(t.y.numpy(), _predict(model, t)))
    if per:
        out["per_site"] = per
        out["worst_site_auroc"] = min(per.values())
    return out


def run(world: World, d: Design, seed: int) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tr, te, reports, _ = _sites(world, d)
    make = (lambda: OutcomeNet()) if d.task == "outcome" else (lambda: TriageNet())
    carbon = world.cfg["carbon_g_per_kwh"]
    kind = "hospital" if d.task == "outcome" else "edge"
    flops = flops_per_sample(make())
    res = {"design": d.name, "task": d.task}

    if d.mode == "central":
        X = torch.cat([t.X for _, _, t, _ in tr])
        img = torch.cat([t.img for _, _, t, _ in tr])
        y = torch.cat([t.y for _, _, t, _ in tr])
        model = make()
        acct = Accountant(d.delta) if d.dp_sigma is not None else None
        _train_local(model, _Tensors(X.numpy(), img.numpy() if d.task == "outcome" else None, y.numpy()),
                     Design(**{**d.__dict__, "local_epochs": d.rounds * d.local_epochs}), g, None, acct, False,
                     val=[v for _, _, _, v in tr] if d.early_stop else None)
        res.update(_evaluate(model, te))
        res["epsilon"] = acct.epsilon if acct else None
        res["mia_advantage"] = _mia(model, tr, te, rng)
        res.update(bytes_up=0, bytes_down=0, co2_g=None, seconds=time.time() - t0)
        return res

    if d.mode == "local":
        scores, own = [], {}
        for name, _, t, v in tr:
            model = make()
            _train_local(model, t, Design(**{**d.__dict__, "local_epochs": d.rounds * d.local_epochs}), g, None, None, False,
                         val=[v])
            ev = _evaluate(model, te)
            scores.append(ev["auroc"])
            if "per_site" in ev and name in ev["per_site"]:
                own[name] = ev["per_site"][name]
        # each hospital's own model on its own patients, and the average of those models on the whole network
        res.update(auroc=float(np.mean(scores)), auroc_min_site_model=float(np.min(scores)),
                   per_site=own or None, worst_site_auroc=min(own.values()) if own else None,
                   own_site_auroc=float(np.mean(list(own.values()))) if own else None, bytes_up=0, bytes_down=0, co2_g=None,
                   seconds=time.time() - t0, epsilon=None)
        return res

    model = make()
    gvec = flat(model)
    n_params = gvec.numel()
    private = d.dp_sigma is not None or d.dp_target_eps is not None
    accts = {name: Accountant(d.delta) for name, _, _, _ in tr} if private else {}
    sigmas: dict[str, float | None] = {}
    for name, _, t, _ in tr:
        if d.dp_target_eps is not None:
            n = len(t.y)
            steps = d.rounds * max(1, int(round(d.local_epochs * n / d.batch)))
            sigmas[name] = sigma_for(d.dp_target_eps, min(1.0, d.batch / n), steps, d.delta)
        else:
            sigmas[name] = d.dp_sigma
    codec_state = {name: {} for name, _, _, _ in tr}
    vals = [v for _, _, _, v in tr]
    best_val, best_vec, best_round = math.inf, gvec.clone(), 0
    bytes_up = bytes_down = 0
    joules_by_country: dict[str, float] = {}
    curve, recovered, aborted = [], 0, 0
    flip = set(d.attack.get("flip", []))
    boost = set(d.attack.get("boost", []))
    ecfg = world.cfg["edge"]
    for rnd in range(d.rounds):
        part = [s for s in tr if rng.random() < (ecfg["online"] if d.task == "triage" else d.participation)]
        if len(part) < 2:
            curve.append(curve[-1] if curve else 0.5)
            continue
        ups, ws, names = [], [], []
        for name, country, t, _ in part:
            local = make()
            load_flat(local, gvec)
            _train_local(local, t, d, g, gvec if d.prox_mu > 0 else None, accts.get(name), name in flip, sigma=sigmas.get(name))
            u = flat(local) - gvec
            if name in boost:
                u = poison.boost(u)
            u, nbytes = compress.CODECS[d.codec](u, codec_state[name], g)
            ups.append(u)
            ws.append(float(len(t.y)))
            names.append(name)
            j = flops * 3 * len(t.y) * d.local_epochs * energy.J_PER_FLOP[kind]
            j += (nbytes + 4 * n_params) * energy.J_PER_BYTE
            joules_by_country[country] = joules_by_country.get(country, 0.0) + j
            bytes_up += nbytes if not d.secure else 4 * n_params
            bytes_down += 4 * n_params
        if d.secure:
            # sites pre-scale by their share of the round's samples; the server only ever sees the masked sum
            total_w = sum(ws)
            sites = secagg.new_sites(names)
            thr = len(names) // 2 + 1
            rd = secagg.Round(sites, thr)
            drop = d.task == "triage"
            for s, u, w in zip(sites, ups, ws, strict=True):
                if drop and rng.random() < ecfg["drop_mid_round"]:
                    continue
                vec = (u * (w / total_w)).numpy().astype(np.float64)
                if d.rule == "norm_clip":
                    pass
                rd.submit(s.name, s.masked(vec, d.secure_clip, rd.pubs))
            try:
                tot, info = rd.finish(n_params)
            except RuntimeError:
                aborted += 1
                curve.append(curve[-1] if curve else 0.5)
                continue
            recovered += len(info["dropped"])
            got = torch.tensor(secagg.dequantise(tot, len(info["survivors"])), dtype=torch.float32)
            share = sum(w for nm, w in zip(names, ws, strict=True) if nm in info["survivors"]) / total_w
            gvec = gvec + got / max(share, 1e-9)
        else:
            gvec = gvec + aggregate.RULES[d.rule](ups, ws)
        load_flat(model, gvec)
        # federated evaluation: every site reports its validation loss; the server keeps the best round's model
        vl = _val_loss(model, vals)
        if vl < best_val:
            best_val, best_vec, best_round = vl, gvec.clone(), rnd + 1
        if d.target_auroc is not None or rnd == d.rounds - 1 or rnd % 5 == 4:
            curve.append(_evaluate(model, te)["auroc"])
    load_flat(model, best_vec)
    res["best_round"] = best_round
    res.update(_evaluate(model, te))
    res["curve"] = curve
    res["bytes_up"], res["bytes_down"] = bytes_up, bytes_down
    res["co2_g"] = sum(energy.grams(j, carbon[c]) for c, j in joules_by_country.items())
    res["kwh"] = sum(joules_by_country.values()) * energy.J_TO_KWH
    res["epsilon"] = max((a.epsilon for a in accts.values()), default=None)
    res["sigma_by_site"] = {k: v for k, v in sigmas.items() if v is not None} or None
    res["recovered_dropouts"] = recovered
    res["aborted_rounds"] = aborted
    res["seconds"] = time.time() - t0
    res["quality_reports"] = reports
    if d.target_auroc is not None:
        hit = next((i for i, a in enumerate(curve) if a >= d.target_auroc), None)
        res["rounds_to_target"] = None if hit is None else hit + 1
        res["co2_to_target_g"] = None if hit is None else res["co2_g"] * (hit + 1) / max(1, len(curve))
        res["bytes_to_target"] = None if hit is None else (bytes_up + bytes_down) * (hit + 1) / max(1, len(curve))
    if d.task == "outcome":
        res["mia_advantage"] = _mia(model, tr, te, rng)
    return res


def mia_noise_floor(te, rng, reps: int = 20) -> float:
    """Advantage the attack 'finds' between two random halves of non-members: anything below this is noise."""
    n = len(te["all"].y)
    out = []
    for _ in range(reps):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        la = rng.random(len(a))
        lb = rng.random(len(b))
        out.append(mia.advantage(la, lb))
    return float(np.mean(out))


def _mia(model, tr, te, rng) -> float:
    members = (torch.cat([t.X for _, _, t, _ in tr]), torch.cat([t.img for _, _, t, _ in tr]),
               torch.cat([t.y for _, _, t, _ in tr]))
    k = min(len(members[2]), len(te["all"].y))
    idx = torch.tensor(rng.choice(len(members[2]), k, replace=False))
    mem = _Tensors(members[0][idx].numpy(), members[1][idx].numpy(), members[2][idx].numpy())
    return mia.advantage(_losses(model, mem), _losses(model, te["all"]))


def mean_sd(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs))
