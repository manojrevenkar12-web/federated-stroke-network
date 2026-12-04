"""Writes README.md from docs/README.template.md and the held-out report, and the charts in docs/. Never edit README.md."""
from __future__ import annotations

import json

from fsn.lab.contract import evaluate
from fsn.paths import DOCS, REPORTS, ROOT, load

NAMES = {"local": "Each hospital alone", "central": "Pooled data (not allowed; reference)", "fedavg": "Federated (FedAvg)",
         "fedprox": "Federated (FedProx)", "fedavg_no_gate": "Federated, no quality gate", "secure": "Federated + secure aggregation",
         "secure_dp_eps3": "Secure + differential privacy, ε = 3", "secure_dp_eps1": "Secure + DP, ε = 1",
         "secure_dp_eps8": "Secure + DP, ε = 8", "central_overfit": "Pooled, overfitted (attack target)",
         "edge_local": "Each ambulance alone", "edge_fedavg": "Federated", "edge_secure": "Federated + secure aggregation, with dropouts",
         "edge_q8": "Federated, 8-bit updates", "edge_topk": "Federated, top-5% updates"}
HOSPITAL = ["local", "central", "fedavg", "fedprox", "fedavg_no_gate", "secure", "secure_dp_eps3"]
EDGE = ["edge_local", "edge_fedavg", "edge_secure", "edge_q8", "edge_topk"]
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def _load(name: str):
    p = REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, d=3):
    return "–" if x is None else f"{x:,.{d}f}"


def mb(b):
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.0f} KB"


def mg(g):
    return "–" if g is None else f"{1000 * g:.1f} mg"


def _sigma(h: dict, design: str) -> dict:
    runs = h["per_seed"][design]
    sites = runs[0]["sigma_by_site"]
    return {s: sum(r["sigma_by_site"][s] for r in runs) / len(runs) for s in sites}


def hospital_table(h: dict, n_sites: int) -> str:
    s = h["summary"]
    rows = ["| Design | AUROC (± sd over seeds) | Worst hospital | Brier | Calibration error | ε | Membership attack advantage | "
            "Uploaded per site | CO₂ per training |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in HOSPITAL:
        x = s[d]
        up = mb(x["bytes_up"] / n_sites) if x.get("bytes_up") else "–"
        rows.append(f"| {NAMES[d]} | {f(x['auroc'])} ± {f(x['auroc_sd'])} | {f(x.get('worst_site_auroc'))} | {f(x.get('brier'))} | {f(x.get('ece'))} | "
                    f"{f(x.get('epsilon'), 2) if x.get('epsilon') else '–'} | {f(x.get('mia_advantage'))} | {up} | {mg(x.get('co2_g'))} |")
    return "\n".join(rows)


def site_table(h: dict, patients: dict) -> str:
    lo, fe = h["summary"]["local"]["per_site"], h["summary"]["fedavg"]["per_site"]
    rows = ["| Hospital | Patients | Own model | Federated model | Change |", "|---|---:|---:|---:|---:|"]
    for site in sorted(lo, key=lambda k: -patients[k]):
        rows.append(f"| {site} | {patients[site]:,} | {f(lo[site])} | {f(fe[site])} | **{fe[site] - lo[site]:+.3f}** |")
    return "\n".join(rows)


def privacy_table(h: dict) -> str:
    s = h["summary"]
    rows = ["| Budget per hospital | AUROC | Share of non-private AUROC | Membership attack advantage | Rounds used |", "|---|---:|---:|---:|---:|"]
    for d, label in (("secure_dp_eps1", "ε = 1"), ("secure_dp_eps3", "ε = 3"), ("secure_dp_eps8", "ε = 8"), ("secure", "none (ε = ∞)")):
        x = s[d]
        rows.append(f"| {label} | {f(x['auroc'])} | {100 * x['auroc'] / s['secure']['auroc']:.1f}% | {f(x['mia_advantage'])} | "
                    f"{round(x['best_round'])} |")
    return "\n".join(rows)


def sigma_table(h: dict, patients: dict) -> str:
    sg = _sigma(h, "secure_dp_eps3")
    rows = ["| Hospital | Patients | Noise multiplier σ for ε = 3 |", "|---|---:|---:|"]
    for site in sorted(sg, key=lambda k: -patients[k]):
        rows.append(f"| {site} | {patients[site]:,} | {sg[site]:.2f} |")
    return "\n".join(rows)


def attack_table(h: dict) -> str:
    s = h["summary"]
    rows = ["| Aggregation rule | AUROC under attack | Lost against clean FedAvg |", "|---|---:|---:|"]
    for r, label in (("fedavg", "Weighted mean (FedAvg)"), ("trimmed_mean", "Trimmed mean"), ("median", "Coordinate median"),
                     ("norm_clip", "Norm clipping")):
        x = s[f"attack_{r}"]["auroc"]
        rows.append(f"| {label} | {f(x)} | {x - s['fedavg']['auroc']:+.3f} |")
    return "\n".join(rows)


def edge_table(h: dict) -> str:
    s = h["summary"]
    rows = ["| Design | AUROC | Uploaded per run (all units) | CO₂ per run | Rounds to AUROC 0.90 | Dropped units recovered per run |",
            "|---|---:|---:|---:|---:|---:|"]
    for d in EDGE:
        x = s[d]
        rt = x.get("rounds_to_target")
        rows.append(f"| {NAMES[d]} | {f(x['auroc'])} | {mb(x['bytes_up']) if x.get('bytes_up') else '–'} | {mg(x.get('co2_g'))} | "
                    f"{f(rt, 1) if rt else '–'} | {round(x.get('recovered_dropouts') or 0)} |")
    return "\n".join(rows)


def quality_table(h: dict) -> str:
    rows = ["| Hospital | Rows in | Duplicates removed | Glucose converted from mmol/L | Scans quarantined | Rows out |",
            "|---|---:|---:|---:|---:|---:|"]
    for q in h["quality"]:
        rows.append(f"| {q['site']} | {q['rows_in']:,} | {q['duplicates_removed']} | {q['glucose_converted']} | {q['images_quarantined']} | "
                    f"{q['rows_out']:,} |")
    return "\n".join(rows)


def charts(h: dict, patients: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "fsn", "font.family": "DejaVu Sans"})
    s = h["summary"]
    out = []

    fig, ax = plt.subplots(figsize=(7, 3.6))
    lo, fe = s["local"]["per_site"], s["fedavg"]["per_site"]
    order = sorted(lo, key=lambda k: patients[k])
    for i, site in enumerate(order):
        ax.plot([lo[site], fe[site]], [i, i], color=GREY, lw=2, zorder=1)
    ax.scatter([lo[k] for k in order], range(len(order)), color=ORANGE, s=60, zorder=2, label="Hospital's own model",
               edgecolor="white", linewidth=2)
    ax.scatter([fe[k] for k in order], range(len(order)), color=BLUE, s=60, zorder=3, label="Federated model", edgecolor="white", linewidth=2)
    ax.set_yticks(range(len(order)), [f"{k} ({patients[k]:,})" for k in order])
    ax.set_xlabel("AUROC on the hospital's own patients (held-out)")
    ax.set_title("Smallest hospitals gain most from the federation", loc="left", color=INK, pad=26)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3, borderaxespad=0.2)
    ax.grid(axis="x", color="#efefef")
    fig.tight_layout()
    fig.savefig(DOCS / "per_hospital.svg")
    plt.close(fig)
    out.append("per_hospital.svg")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    eps = [1, 3, 8]
    au = [s[f"secure_dp_eps{e}"]["auroc"] for e in eps]
    ax.plot(eps, au, color=BLUE, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, label="Secure + DP")
    for y, lab in ((s["secure"]["auroc"], "no DP"), (s["local"]["auroc"], "each hospital alone")):
        ax.axhline(y, color=GREY, lw=1, ls="--")
        ax.text(0.85, y + 0.002, lab, va="bottom", color=INK2, fontsize=9)
    ax.set_xscale("log")
    ax.minorticks_off()
    lo_y = min(au + [s["local"]["auroc"]]) - 0.01
    ax.set_ylim(lo_y, s["secure"]["auroc"] + 0.01)
    ax.set_xticks(eps, [f"ε = {e}" for e in eps])
    ax.set_xlim(0.8, 14)
    ax.set_ylabel("AUROC (held-out)")
    ax.set_title("Privacy budget against accuracy, δ = 1e-5 per hospital", loc="left", color=INK)
    ax.grid(axis="y", color="#efefef")
    fig.tight_layout()
    fig.savefig(DOCS / "privacy_utility.svg")
    plt.close(fig)
    out.append("privacy_utility.svg")

    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = ["FedAvg (weighted mean)", "Trimmed mean", "Coordinate median", "Norm clipping"]
    vals = [s[f"attack_{r}"]["auroc"] for r in ("fedavg", "trimmed_mean", "median", "norm_clip")]
    clean = s["fedavg"]["auroc"]
    for i, v in enumerate(vals):
        ax.plot([v, clean], [i, i], color=GREY, lw=2, zorder=1)
    ax.scatter(vals, range(4), color=[ORANGE, BLUE, BLUE, BLUE], s=70, zorder=2, edgecolor="white", linewidth=2)
    ax.axvline(clean, color=GREY, ls="--", lw=1)
    ax.text(clean, -0.75, "no attack", color=INK2, fontsize=9, ha="center")
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.5, -1)
    ax.set_xlabel("AUROC with one label-flipping and one boosting hospital (held-out)")
    ax.set_title("What a poisoned round costs under each aggregation rule", loc="left", color=INK)
    ax.grid(axis="x", color="#efefef")
    fig.tight_layout()
    fig.savefig(DOCS / "poisoning.svg")
    plt.close(fig)
    out.append("poisoning.svg")
    return out


def write() -> None:
    dev, h = _load("dev"), _load("heldout")
    tpl = (DOCS / "README.template.md").read_text(encoding="utf-8")
    if not (dev and h):
        (ROOT / "README.md").write_text(tpl.replace("{{RESULTS}}", "_No held-out results yet: run `fsn dev`, `fsn heldout`, `fsn report`._"),
                                        encoding="utf-8")
        return
    checks = evaluate(h, load("evals"))
    s = h["summary"]
    ex = h["extras"]
    seeds = [str(x) for x in h["seeds"]]
    patients = {x["id"]: x["n"] for x in load("world")["hospitals"]}   # true patients; exports also carry duplicates
    an = [ex[k]["analytics"] for k in seeds]
    floor = sum(ex[k]["mia_noise_floor"] for k in seeds) / len(seeds)
    edge_cases = sum(ex[k]["edge_cases"] for k in seeds) / len(seeds)
    lo, fe = s["local"]["per_site"], s["fedavg"]["per_site"]
    small = sorted(lo, key=lambda k: patients[k])[:2]
    sg = _sigma(h, "secure_dp_eps3")
    q = {k: sum(x[k] for x in h["quality"]) for k in ("duplicates_removed", "glucose_converted", "images_quarantined")}  # first network
    failed = [c["id"] for c in checks if not c["passed"]]
    files = charts(h, patients)
    lines = [
        "## Results dashboard (held-out, generated)",
        "",
        f"Held-out: **{len(seeds)} simulated networks** (seeds {', '.join(seeds)}), each with {len(patients)} hospitals "
        f"({sum(patients.values()):,} patients) and {round(edge_cases):,} ambulance cases, run once and locked. Settings were chosen on "
        f"{len(dev['seeds'])} dev networks. Every number is measured on each hospital's own test patients, which never leave it.",
        "",
        "| | |",
        "|---|---|",
        f"| Stroke-outcome AUROC, whole network | each hospital alone {f(s['local']['auroc'])} → **federated {f(s['fedavg']['auroc'])}**; "
        f"pooling all data, which the law does not allow, {f(s['central']['auroc'])} |",
        f"| Worst-served hospital | {f(s['local']['worst_site_auroc'])} → **{f(s['fedavg']['worst_site_auroc'])}** |",
        f"| Smallest hospitals ({', '.join(f'{k}, {patients[k]} patients' for k in small)}) | "
        + "; ".join(f"{f(lo[k])} → **{f(fe[k])}**" for k in small) + " |",
        f"| Secure aggregation (coordinator sees only the sum) | AUROC {f(s['secure']['auroc'])} vs {f(s['fedavg']['auroc'])} without it |",
        f"| Differential privacy, ε = 3 per hospital (δ = 1e-5) | AUROC **{f(s['secure_dp_eps3']['auroc'])}** "
        f"({100 * s['secure_dp_eps3']['auroc'] / s['fedavg']['auroc']:.1f}% of non-private), budget used {f(s['secure_dp_eps3']['epsilon'], 2)}; "
        f"noise σ from {min(sg.values()):.2f} (largest hospital) to {max(sg.values()):.2f} (smallest) |",
        f"| Membership-inference advantage | overfitted pooled model {f(s['central_overfit']['mia_advantage'])} → private federated model "
        f"**{f(s['secure_dp_eps3']['mia_advantage'])}** (chance level on these test sizes: {f(floor)}) |",
        f"| Ingestion quality gate | AUROC {f(s['fedavg_no_gate']['auroc'])} → **{f(s['fedavg']['auroc'])}**; in the first network "
        f"{q['duplicates_removed']} duplicates, {q['glucose_converted']} glucose values in the wrong unit and "
        f"{q['images_quarantined']} broken scans caught |",
        f"| Poisoning (one label-flipping, one boosting hospital) | FedAvg {f(s['attack_fedavg']['auroc'])} → **median "
        f"{f(s['attack_median']['auroc'])}** |",
        f"| Ambulance LVO triage (40 edge units, 30% offline each round) | each unit alone {f(s['edge_local']['auroc'])} → **federated "
        f"{f(s['edge_fedavg']['auroc'])}**; with secure aggregation and units dropping mid-round {f(s['edge_secure']['auroc'])}, "
        f"{round(s['edge_secure']['recovered_dropouts'])} dropped units recovered per run |",
        f"| Upload and CO₂, ambulance network | {mb(s['edge_fedavg']['bytes_up'])} → {mb(s['edge_q8']['bytes_up'])} (8-bit) → "
        f"{mb(s['edge_topk']['bytes_up'])} (top-5%); CO₂ {mg(s['edge_fedavg']['co2_g'])} → **{mg(s['edge_q8']['co2_g'])}** → "
        f"{mg(s['edge_topk']['co2_g'])} per run |",
        f"| Encrypted federated statistics (Paillier, {an[0]['key_bits']}-bit) | sums match plaintext in "
        f"{sum(a['matches_plaintext'] for a in an)} of {len(an)} runs; {an[0]['sites']} hospitals encrypt and add in "
        f"{sum(a['encrypt_add_seconds'] for a in an) / len(an):.1f} s, {mb(an[0]['ciphertext_bytes'])} of ciphertext |",
        f"| Eval contract | {sum(c['passed'] for c in checks)} of {len(checks)} pre-registered claims hold"
        + (f"; **did not hold: {', '.join(failed)}**" if failed else "") + " |",
        "",
        *[f"![{x}](docs/{x})" for x in files[:1]],
        "",
        "### Hospital network: every design on the same patients",
        "",
        hospital_table(h, len(patients)),
        "",
        "Upload is per hospital per training run: model updates only, never records, counted for every planned round even when an "
        "earlier round is kept. Masked updates in secure aggregation are 32-bit integers, the same size as float32; the key "
        "agreement and Shamir shares on top are not counted.",
        "",
        "### Each hospital: its own model against the federated one",
        "",
        site_table(h, patients),
        "",
        "### Privacy against accuracy",
        "",
        *[f"![{x}](docs/{x})" for x in files[1:2]],
        "",
        privacy_table(h),
        "",
        "Every hospital spends the same budget. Each one solves for its own noise multiplier from its sampling rate and the planned "
        "rounds (RDP accountant, sampled Gaussian mechanism), so small hospitals add more noise:",
        "",
        sigma_table(h, patients),
        "",
        "### Poisoned updates",
        "",
        *[f"![{x}](docs/{x})" for x in files[2:3]],
        "",
        attack_table(h),
        "",
        "### Ambulance network (edge devices)",
        "",
        edge_table(h),
        "",
        "Top-k updates cannot go through secure aggregation (the coordinator would see which coordinates each unit sent), so the "
        "private path uses 8-bit updates.",
        "",
        "### Quality gate at each hospital (first held-out network)",
        "",
        quality_table(h),
        "",
        "The same gate runs on live patients at inference time: it never drops a patient, it imputes and replaces a broken scan with "
        "a neutral template so a prediction is still made.",
        "",
        "### Eval contract (written after dev, before held-out)",
        "",
        "| Check | Owner | Claim | Held-out | Against | |",
        "|---|---|---|---:|---:|---|",
        *[f"| {c['id']} | {c['owner']} | {c['claim']} | {f(c['value'])} | {f(c['against'])} | {'pass' if c['passed'] else '**fail**'} |"
          for c in checks],
    ]
    (ROOT / "README.md").write_text(tpl.replace("{{RESULTS}}", "\n".join(lines)), encoding="utf-8")
