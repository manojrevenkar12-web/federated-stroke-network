# 2. Secure aggregation first, differential privacy on top, each hospital its own noise

## Context
An honest-but-curious coordinator can read an individual update and invert it towards records. Secure aggregation
hides individual updates but not what the sum reveals; differential privacy bounds that, at a cost in accuracy.

## Decision
Bonawitz-style double masking (X25519, AES-CTR, Shamir over 2^127−1) so the coordinator only learns the sum, with
dropout recovery. DP-SGD inside each hospital with a shared ε target; each hospital solves for its own σ from its
sampling rate, so small hospitals pay more noise instead of spending more budget.

## Consequences
Secure aggregation costs no accuracy in the lab. ε = 3 keeps about 97% of the non-private AUROC; ε = 1 is not useful at
this network size. Top-k compression cannot be combined with masking, so the private path uses 8-bit updates.
