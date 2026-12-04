"""The deployable federation: a coordinator process and one process per hospital, talking over mutual TLS.

Each hospital builds only its own records (from the simulated world, by name), runs its quality gate, trains on its
own data and sends a weighted update. The coordinator never receives a patient record; it holds the global model and
the audit log. Used by `fsn pki`, `fsn coordinator`, `fsn site` and `fsn demo`, and by docker-compose."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from fsn.fl.run import Design, _predict, _Tensors, _train_local
from fsn.models import OutcomeNet, flat, load_flat, scale
from fsn.paths import load
from fsn.quality import gate
from fsn.transport import channel, pki
from fsn.world.cohort import build


def issue(outdir: Path, sites: list[str], host: str = "coordinator") -> dict:
    """One CA, a server certificate for the coordinator and a client certificate per hospital."""
    ca = pki.CA()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "ca.crt").write_bytes(ca.pem)
    srv = ca.issue(host, "coordinator", server=True)
    pki.write(outdir, "coordinator", srv)
    serials = {"coordinator": srv.serial}
    for s in sites:
        issued = ca.issue(s, "hospital")
        pki.write(outdir, s, issued)
        serials[s] = issued.serial
    (outdir / "revoked.json").write_text("[]\n", encoding="utf-8")
    return serials


def initial_model(seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    return flat(OutcomeNet()).numpy().astype(np.float32)


def run_coordinator(certs: Path, expected: int, rounds: int, port: int, out: Path, host: str = "0.0.0.0", seed: int = 0,
                    ready=None) -> dict:
    revoked = set(json.loads((certs / "revoked.json").read_text())) if (certs / "revoked.json").exists() else set()
    coord = channel.Coordinator({"outcome": initial_model(seed)}, {"outcome": expected}, revoked)
    srv = channel.serve(coord, channel.server_context(certs / "ca.crt", certs / "coordinator.crt", certs / "coordinator.key"), host, port)
    if ready is not None:
        ready(srv.server_address[1])
    while coord.round["outcome"] < rounds:
        time.sleep(0.05)
    time.sleep(0.5)   # let the last clients read the final model
    srv.shutdown()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "global_model.npy", coord.models["outcome"])
    summary = {"rounds": coord.round["outcome"], "calls": len(coord.audit), "denied": sum(not a["allowed"] for a in coord.audit),
               "participants": sorted({a["cn"] for a in coord.audit})}
    (out / "audit.json").write_text(json.dumps({"summary": summary, "log": coord.audit}, indent=1) + "\n", encoding="utf-8")
    return summary


def run_site(certs: Path, name: str, host: str, port: int, rounds: int, world_seed: int = 1, server_name: str = "coordinator",
             retry_s: float = 30) -> dict:
    world = build(load("world"), world_seed)
    h = next(x for x in world.hospitals if x.train.site == name)
    clean, rep = gate.clean(h.train)
    test, _ = gate.clean(h.test, inference=True)
    tr = _Tensors(scale(clean.X), clean.img, clean.y)
    te = _Tensors(scale(test.X), test.img, test.y)
    d = Design(name="node")
    g = torch.Generator().manual_seed(world_seed * 1000 + sum(map(ord, name)))
    model = OutcomeNet()
    ctx = channel.client_context(certs / "ca.crt", certs / f"{name}.crt", certs / f"{name}.key")
    deadline = time.time() + retry_s
    while True:
        try:
            cl = channel.Client(ctx, host, port, server_name)
            break
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.5)
    first = None
    try:
        for r in range(rounds):
            while True:
                msg = cl.call(federation="outcome", method="get_model")
                if msg.get("round", 0) >= r:
                    break
                time.sleep(0.05)
            g_vec = torch.tensor(channel.unpack(msg["model"]))
            load_flat(model, g_vec)
            if first is None:
                first = float(roc_auc_score(te.y.numpy(), _predict(model, te)))
            _train_local(model, tr, d, g, g_vec, None, False)
            delta = (flat(model) - g_vec).numpy()
            ack = cl.call(federation="outcome", method="submit_update", update=channel.pack(delta), weight=len(tr.y), round=r)
            if "error" in ack:
                raise RuntimeError(f"{name}: {ack}")
        while cl.call(federation="outcome", method="get_model").get("round", 0) < rounds:
            time.sleep(0.05)
        load_flat(model, torch.tensor(channel.unpack(cl.call(federation="outcome", method="get_model")["model"])))
        final = float(roc_auc_score(te.y.numpy(), _predict(model, te)))
        return {"site": name, "rows": int(len(tr.y)), "gate": rep.__dict__, "auroc_round0": first, "auroc_final": final,
                "bytes_sent": cl.sent}
    finally:
        cl.close()


def demo(sites: list[str], rounds: int, workdir: Path, world_seed: int = 1) -> dict:
    """Coordinator and hospitals in one process (threads), over real mutual TLS on localhost."""
    import threading
    issue(workdir / "certs", sites, host="localhost")
    port: list[int] = []
    ev = threading.Event()

    def ready(p):
        port.append(p)
        ev.set()

    coord_out: dict = {}
    t = threading.Thread(target=lambda: coord_out.update(run_coordinator(workdir / "certs", len(sites), rounds, 0, workdir / "out",
                                                                         "127.0.0.1", ready=ready)), daemon=True)
    t.start()
    ev.wait(10)
    results: dict = {}
    ts = [threading.Thread(target=lambda s=s: results.update({s: run_site(workdir / "certs", s, "127.0.0.1", port[0], rounds,
                                                                          world_seed, server_name="localhost")}), daemon=True)
          for s in sites]
    for x in ts:
        x.start()
    for x in ts:
        x.join(600)
    t.join(30)
    return {"coordinator": coord_out, "sites": [results[s] for s in sites if s in results]}
