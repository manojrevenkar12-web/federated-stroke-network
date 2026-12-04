# AGENTS.md

Rules for anyone, person or agent, changing this repository.

## What this is

A federated learning platform for a stroke network (`src/fsn`) and a lab that measures it on simulated hospitals and
ambulances whose true outcome model the platform never sees.

## Invariants

1. **Records never leave a site.** Training code receives a site's own tensors and sends back only model updates (or
   encrypted aggregates). The coordinator (`transport/channel.py`) has no method that accepts records; its audit log
   holds calls, not data. A test checks this.
2. **The platform never reads truth.** Core volume, LVO flags for the hospital model and fault labels live in
   `world/cohort.py` for the lab only. `fl/`, `quality/`, `secure/`, `privacy/` and `transport/` must not import them.
3. **Privacy is accounted, not asserted.** Any design with `dp_target_eps` or `dp_sigma` reports ε from the RDP
   accountant; a change to sampling, rounds or local steps must go through `Accountant.step`. Never report a budget that
   was not computed.
4. **Secure aggregation is exact.** Masks cancel to the integer; a test checks the masked sum equals the plain sum with
   dropouts. Keep the threshold above half the sites.
5. **Certificates decide who may do what.** Roles come from the certificate OU and the ACL in `channel.py`; never from a
   field in the message. TLS 1.3 only; never disable verification.
6. **Held-out runs once.** `fsn heldout` refuses when `reports/heldout.lock` exists; `fsn check` fails if the held-out
   report, a config or any platform source changed afterwards.
7. **Reports are generated.** README.md and `docs/*.svg` come from `fsn report`; CI regenerates the README and fails on
   a difference.
8. **Simulated stays labelled.** Every number in the README is from the simulated world; say so wherever it is quoted.

## Commands

```bash
pip install -e ".[dev]" && pytest -q && ruff check .
fsn dev && fsn heldout && fsn report && fsn check
fsn demo --rounds 10
docker compose run --rm pki && docker compose up coordinator geneva milan lyon
```
