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

_No held-out results yet: run `fsn dev`, `fsn heldout`, `fsn report`._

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
docker compose run --rm pki && docker compose up     # the same as separate containers
```

See [AGENTS.md](AGENTS.md) for the invariants and [docs/adr](docs/adr) for the decisions.
