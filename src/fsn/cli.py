from __future__ import annotations

import argparse
import json
import sys

from fsn.paths import REPORTS, load


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="fsn", description="Federated stroke network lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("dev", "heldout"):
        s = sub.add_parser(name)
        s.add_argument("--workers", type=int, default=2)
    sub.add_parser("report")
    sub.add_parser("check")
    s = sub.add_parser("pki", help="issue the federation CA and certificates")
    s.add_argument("--out", default="certs")
    s.add_argument("--host", default="coordinator")
    s.add_argument("--sites", default="geneva_cc,milan_cc,lyon_pc")
    s = sub.add_parser("coordinator", help="run the coordinator over mutual TLS")
    s.add_argument("--certs", default="certs")
    s.add_argument("--port", type=int, default=8443)
    s.add_argument("--expected", type=int, default=3)
    s.add_argument("--rounds", type=int, default=10)
    s.add_argument("--out", default="out")
    s = sub.add_parser("site", help="run one hospital: its own data, its own gate, updates only")
    s.add_argument("--name", required=True)
    s.add_argument("--certs", default="certs")
    s.add_argument("--host", default="coordinator")
    s.add_argument("--port", type=int, default=8443)
    s.add_argument("--rounds", type=int, default=10)
    s = sub.add_parser("demo", help="coordinator and hospitals on localhost over mutual TLS")
    s.add_argument("--sites", default="geneva_cc,milan_cc,lyon_pc,alpine_rural")
    s.add_argument("--rounds", type=int, default=10)
    s.add_argument("--dir", default="demo")
    a = p.parse_args(argv)
    if a.cmd == "dev":
        from fsn.lab.study import run_set
        r = run_set("dev", a.workers)
        for n, s in r["summary"].items():
            print(f"{n:22s} auroc {s.get('auroc', float('nan')):.4f}  worst {s.get('worst_site_auroc', float('nan')):.3f}  "
                  f"eps {s.get('epsilon', float('nan')):.2f}  mia {s.get('mia_advantage', float('nan')):.3f}  co2 {s.get('co2_g', float('nan')):.4f}")
    elif a.cmd == "heldout":
        from fsn.lab import lock
        from fsn.lab.study import run_set
        if lock.LOCK.exists():
            sys.exit("held-out already ran (reports/heldout.lock). It runs once; see AGENTS.md.")
        if not (REPORTS / "dev.json").exists():
            sys.exit("run dev first")
        load("evals")
        run_set("heldout", a.workers)
        lock.write()
        print("held-out done and locked")
    elif a.cmd == "report":
        from fsn.lab import report
        report.write()
    elif a.cmd == "pki":
        from pathlib import Path

        from fsn.transport import node
        print(json.dumps(node.issue(Path(a.out), a.sites.split(","), a.host), indent=1))
    elif a.cmd == "coordinator":
        from pathlib import Path

        from fsn.transport import node
        print(json.dumps(node.run_coordinator(Path(a.certs), a.expected, a.rounds, a.port, Path(a.out))))
    elif a.cmd == "site":
        from pathlib import Path

        from fsn.transport import node
        r = node.run_site(Path(a.certs), a.name, a.host, a.port, a.rounds)
        print(json.dumps({k: v for k, v in r.items() if k != "gate"}))
    elif a.cmd == "demo":
        from pathlib import Path

        from fsn.transport import node
        r = node.demo(a.sites.split(","), a.rounds, Path(a.dir))
        print(json.dumps(r["coordinator"]))
        for x in r["sites"]:
            print(f"{x['site']:14s} rows {x['rows']:4d}  own-test AUROC round 0 {x['auroc_round0']:.3f} -> final {x['auroc_final']:.3f}  "
                  f"sent {x['bytes_sent'] / 1e6:.2f} MB")
    elif a.cmd == "check":
        from fsn.lab import contract, lock
        problems = lock.check()
        p = REPORTS / "heldout.json"
        if p.exists():
            for r in contract.evaluate(json.loads(p.read_text()), load("evals")):
                print(f"{'PASS' if r['passed'] else 'FAIL'} {r['id']}: {r['claim']} ({r['value']} vs {r['against']})")
        for x in problems:
            print("PROBLEM", x)
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
