# federated-stroke-network

Federated learning for a hospital network where patient data never moves. Eight simulated stroke centres in six
countries train one outcome model (90-day poor outcome from clinical variables and a small perfusion scan) without
sending a record anywhere, and forty ambulances train a large-vessel-occlusion triage model on the edge. The platform
adds what a clinical federation needs before it can go live: secure aggregation so the coordinator sees only sums,
differential privacy with a tracked budget per hospital, robust aggregation against poisoned updates, mutual-TLS site
identity with roles and revocation, a data-quality gate at every hospital, encrypted federated statistics, update
compression, and the energy and CO₂ of every round.

It is measured, not demoed: every design runs on the same simulated patients, whose true outcome model the platform
never sees, on dev networks that chose the settings and held-out networks run once behind a lock.

## Results dashboard (held-out, generated)

Held-out: **3 simulated networks** (seeds 101, 102, 103), each with 8 hospitals (4,980 patients) and 1,824 ambulance cases, run once and locked. Settings were chosen on 3 dev networks. Every number is measured on each hospital's own test patients, which never leave it.

| | |
|---|---|
| Stroke-outcome AUROC, whole network | each hospital alone 0.689 → **federated 0.740**; pooling all data, which the law does not allow, 0.737 |
| Worst-served hospital | 0.569 → **0.696** |
| Smallest hospitals (coastal_rural, 150 patients, alpine_rural, 180 patients) | 0.635 → **0.711**; 0.629 → **0.817** |
| Secure aggregation (coordinator sees only the sum) | AUROC 0.740 vs 0.740 without it |
| Differential privacy, ε = 3 per hospital (δ = 1e-5) | AUROC **0.717** (96.9% of non-private), budget used 3.00; noise σ from 1.73 (largest hospital) to 4.57 (smallest) |
| Membership-inference advantage | overfitted pooled model 0.210 → private federated model **0.027** (chance level on these test sizes: 0.032) |
| Ingestion quality gate | AUROC 0.727 → **0.740**; in the first network 112 duplicates, 212 glucose values in the wrong unit and 51 broken scans caught |
| Poisoning (one label-flipping, one boosting hospital) | FedAvg 0.666 → **median 0.731** |
| Ambulance LVO triage (40 edge units, 30% offline each round) | each unit alone 0.879 → **federated 0.937**; with secure aggregation and units dropping mid-round 0.936, 116 dropped units recovered per run |
| Upload and CO₂, ambulance network | 576 KB → 148 KB (8-bit) → 54 KB (top-5%); CO₂ 20.7 mg → **13.0 mg** → 11.3 mg per run |
| Encrypted federated statistics (Paillier, 2048-bit) | sums match plaintext in 3 of 3 runs; 8 hospitals encrypt and add in 4.2 s, 25 KB of ciphertext |
| Eval contract | 12 of 12 pre-registered claims hold |

![per_hospital.svg](docs/per_hospital.svg)

### Hospital network: every design on the same patients

| Design | AUROC (± sd over seeds) | Worst hospital | Brier | Calibration error | ε | Membership attack advantage | Uploaded per site | CO₂ per training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Each hospital alone | 0.689 ± 0.001 | 0.569 | – | – | – | – | – | – |
| Pooled data (not allowed; reference) | 0.737 ± 0.002 | 0.678 | 0.191 | 0.043 | – | 0.058 | – | – |
| Federated (FedAvg) | 0.740 ± 0.004 | 0.696 | 0.190 | 0.044 | – | 0.054 | 424 KB | 86.3 mg |
| Federated (FedProx) | 0.739 ± 0.004 | 0.696 | 0.191 | 0.048 | – | 0.055 | 424 KB | 86.3 mg |
| Federated, no quality gate | 0.727 ± 0.002 | 0.672 | 0.193 | 0.037 | – | 0.049 | 424 KB | 86.4 mg |
| Federated + secure aggregation | 0.740 ± 0.004 | 0.696 | 0.190 | 0.045 | – | 0.054 | 424 KB | 86.3 mg |
| Secure + differential privacy, ε = 3 | 0.717 ± 0.005 | 0.651 | 0.197 | 0.032 | 3.00 | 0.027 | 106 KB | 21.6 mg |

Upload is per hospital per training run: model updates only, never records, counted for every planned round even when an earlier round is kept. Masked updates in secure aggregation are 32-bit integers, the same size as float32; the key agreement and Shamir shares on top are not counted.

### Each hospital: its own model against the federated one

| Hospital | Patients | Own model | Federated model | Change |
|---|---:|---:|---:|---:|
| geneva_cc | 1,100 | 0.709 | 0.738 | **+0.030** |
| milan_cc | 1,000 | 0.723 | 0.736 | **+0.013** |
| barcelona_cc | 900 | 0.712 | 0.720 | **+0.008** |
| lyon_pc | 600 | 0.754 | 0.779 | **+0.024** |
| leuven_pc | 550 | 0.717 | 0.737 | **+0.020** |
| krakow_pc | 500 | 0.696 | 0.717 | **+0.021** |
| alpine_rural | 180 | 0.629 | 0.817 | **+0.188** |
| coastal_rural | 150 | 0.635 | 0.711 | **+0.076** |

### Privacy against accuracy

![privacy_utility.svg](docs/privacy_utility.svg)

| Budget per hospital | AUROC | Share of non-private AUROC | Membership attack advantage | Rounds used |
|---|---:|---:|---:|---:|
| ε = 1 | 0.656 | 88.7% | 0.031 | 9 |
| ε = 3 | 0.717 | 96.9% | 0.027 | 9 |
| ε = 8 | 0.728 | 98.5% | 0.032 | 10 |
| none (ε = ∞) | 0.740 | 100.0% | 0.054 | 10 |

Every hospital spends the same budget. Each one solves for its own noise multiplier from its sampling rate and the planned rounds (RDP accountant, sampled Gaussian mechanism), so small hospitals add more noise:

| Hospital | Patients | Noise multiplier σ for ε = 3 |
|---|---:|---:|
| geneva_cc | 1,100 | 1.73 |
| milan_cc | 1,000 | 1.80 |
| barcelona_cc | 900 | 1.88 |
| lyon_pc | 600 | 2.30 |
| leuven_pc | 550 | 2.39 |
| krakow_pc | 500 | 2.42 |
| alpine_rural | 180 | 3.93 |
| coastal_rural | 150 | 4.57 |

### Poisoned updates

![poisoning.svg](docs/poisoning.svg)

| Aggregation rule | AUROC under attack | Lost against clean FedAvg |
|---|---:|---:|
| Weighted mean (FedAvg) | 0.666 | -0.074 |
| Trimmed mean | 0.725 | -0.014 |
| Coordinate median | 0.731 | -0.009 |
| Norm clipping | 0.734 | -0.006 |

### Ambulance network (edge devices)

| Design | AUROC | Uploaded per run (all units) | CO₂ per run | Rounds to AUROC 0.90 | Dropped units recovered per run |
|---|---:|---:|---:|---:|---:|
| Each ambulance alone | 0.879 | – | – | – | 0 |
| Federated | 0.937 | 576 KB | 20.7 mg | 19.0 | 0 |
| Federated + secure aggregation, with dropouts | 0.936 | 577 KB | 20.8 mg | 19.3 | 116 |
| Federated, 8-bit updates | 0.937 | 148 KB | 13.0 mg | 19.0 | 0 |
| Federated, top-5% updates | 0.932 | 54 KB | 11.3 mg | 22.0 | 0 |

Top-k updates cannot go through secure aggregation (the coordinator would see which coordinates each unit sent), so the private path uses 8-bit updates.

### Quality gate at each hospital (first held-out network)

| Hospital | Rows in | Duplicates removed | Glucose converted from mmol/L | Scans quarantined | Rows out |
|---|---:|---:|---:|---:|---:|
| geneva_cc | 825 | 0 | 0 | 0 | 825 |
| milan_cc | 862 | 112 | 0 | 0 | 750 |
| barcelona_cc | 675 | 0 | 0 | 0 | 675 |
| lyon_pc | 450 | 0 | 0 | 51 | 399 |
| leuven_pc | 413 | 0 | 0 | 0 | 413 |
| krakow_pc | 375 | 0 | 212 | 0 | 375 |
| alpine_rural | 135 | 0 | 0 | 0 | 135 |
| coastal_rural | 113 | 0 | 0 | 0 | 113 |

The same gate runs on live patients at inference time: it never drops a patient, it imputes and replaces a broken scan with a neutral template so a prediction is still made.

### Eval contract (written after dev, before held-out)

| Check | Owner | Claim | Held-out | Against | |
|---|---|---|---:|---:|---|
| federated_beats_local | Clinical partners | The federated model beats each hospital training alone (network AUROC) | 0.740 | 0.689 | pass |
| federated_close_to_pooled | Clinical partners | Federated training reaches at least 97% of the AUROC of pooling all data, which the law does not allow | 1.004 | 0.970 | pass |
| worst_hospital_gains | Rural hospitals | The worst-served hospital does better with the federated model than with its own | 0.696 | 0.569 | pass |
| secure_aggregation_free | Platform | Secure aggregation costs less than 1% AUROC | 1.000 | 0.990 | pass |
| privacy_budget_met | Data protection | Every hospital stays within epsilon 3 (delta 1e-5) in the private design | 3.000 | 3.000 | pass |
| privacy_utility | Clinical partners | At epsilon 3 the model keeps at least 95% of the non-private AUROC | 0.969 | 0.950 | pass |
| quality_gate_helps | Data stewards | The ingestion gate raises AUROC on the sites' own faulty exports | 0.740 | 0.727 | pass |
| robust_under_attack | Security | With one label-flipping and one boosting hospital, median aggregation beats plain FedAvg | 0.731 | 0.666 | pass |
| private_model_leaks_less | Data protection | The membership attack gains less on the private model than on an overfitted pooled model | 0.027 | 0.210 | pass |
| ambulances_gain | Pre-hospital care | Federated LVO triage beats each ambulance training alone | 0.937 | 0.879 | pass |
| dropouts_survived | Platform | Secure aggregation with ambulances dropping mid-round keeps 99% of AUROC | 0.999 | 0.990 | pass |
| compression_saves_co2 | Sustainability | 8-bit updates cut ambulance-network CO2 by more than 20% | 0.629 | 0.800 | pass |

## How it works

| Part | What it does | Where |
|---|---|---|
| Simulated network | 8 hospitals (comprehensive, primary, rural) with different case mix, scanners and export faults; 40 ambulances, 30% offline per round | `config/world.yml`, `src/fsn/world` |
| Quality gate | Runs at each hospital: duplicates, unit errors (glucose mmol/L → mg/dL), ranges, imputation, broken-scan checks; at inference it never drops a patient | `src/fsn/quality` |
| Models | PyTorch: small CNN on the scan plus an MLP on 12 clinical variables; an MLP for prehospital triage | `src/fsn/models.py` |
| Federated training | FedAvg and FedProx, partial participation, federated validation to pick the round, local-only and pooled baselines | `src/fsn/fl/run.py` |
| Secure aggregation | Pairwise masks from X25519 + HKDF + AES-CTR, self-masks, Shamir shares over 2¹²⁷−1; dropped sites are unmasked from shares | `src/fsn/secure/secagg.py` |
| Differential privacy | DP-SGD with per-example gradients (`torch.func`), Poisson sampling; RDP accountant; each hospital solves for its own σ to meet a shared ε | `src/fsn/privacy` |
| Robust aggregation | Trimmed mean, coordinate median, norm clipping | `src/fsn/fl/aggregate.py` |
| Attacks | Label flipping, boosted model replacement, loss-threshold membership inference | `src/fsn/attacks` |
| Compression | 8-bit stochastic quantisation; top-k with error feedback | `src/fsn/fl/compress.py` |
| Energy and CO₂ | FLOPs × J/FLOP per device class, bytes × kWh/GB, grid intensity per country | `src/fsn/energy.py` |
| Federated statistics | Paillier encryption: hospitals send encrypted counts and sums, the coordinator adds ciphertexts, optional Laplace release | `src/fsn/analytics.py` |
| Transport | Own CA, role in the certificate, TLS 1.3 mutual auth, ACL per federation and method, revocation, audit log, stale-round rejection | `src/fsn/transport` |
| Deployment | `fsn coordinator` and one `fsn site` per hospital, in Docker Compose | `Dockerfile`, `docker-compose.yml` |
| Lab | Dev and held-out seeds, pre-registered eval contract, lock on every file that decides behaviour | `src/fsn/lab`, `config/evals.yml` |

## Limits

- **The patients are simulated.** Case mix, outcome model, scans and export faults are assumptions in `config/world.yml`,
  loosely shaped on published stroke cohorts; the platform is measured against them, not against real hospitals.
- **Privacy covers training updates, not everything.** The ε is for the gradients each hospital sends. The validation
  losses used to pick the best round are reported in clear and are not counted in the budget; a production system would
  add noise to them or fix the round count in advance.
- **CO₂ is an estimate**: FLOP counts times assumed joules per FLOP, network bytes times 0.06 kWh/GB, and national grid
  averages. It shows relative cost between designs, not a metered figure.
- **The network is local.** The measured runs simulate the rounds in one process; the mTLS coordinator and site
  processes are tested on localhost and in Docker Compose, not across real hospital firewalls. In the Compose file all
  certificates share one volume; a real deployment issues each hospital its key on its own machine.
- **Secure aggregation tolerates honest-but-curious servers and dropouts**, not a malicious server that lies about who
  dropped. Top-k compression cannot be combined with it.
- **Small numbers.** The scan is 16×16 and the models are small so that every design runs on a CPU in minutes; the
  methods do not depend on that, the timings do.

## Run it

```bash
pip install -e ".[dev]" && pytest -q && ruff check .
fsn dev && fsn heldout && fsn report && fsn check   # the study; held-out runs once
fsn demo --rounds 10                                 # coordinator and 4 hospitals over mutual TLS on localhost
docker compose run --rm pki && docker compose up coordinator geneva milan lyon     # the same as separate containers
```

See [AGENTS.md](AGENTS.md) for the invariants and [docs/adr](docs/adr) for the decisions.
