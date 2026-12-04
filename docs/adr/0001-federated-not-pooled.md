# 1. Train where the data is

## Context
Stroke records are special-category health data under GDPR and Swiss law. Moving them to one place needs a legal basis
per hospital and per country, and most rural hospitals will not sign. Pooling is the accuracy reference, not an option.

## Decision
Every hospital trains on its own records and sends only weighted model updates; the coordinator averages. A hospital's
best round is chosen by federated validation (each hospital reports a validation loss on its own split).

## Consequences
The federated model matches pooled training in the lab and beats every hospital alone, most for the smallest. The
validation losses are a side channel not covered by the privacy budget (see Limits).
