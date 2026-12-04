# SKILLS.md

## Add a hospital or an ambulance fleet
Add it to `config/world.yml` (country for the grid intensity, kind for the case mix, size, scanner noise). Rerun
`fsn dev`; the per-hospital table shows whether it gains from the federation.

## Change the privacy budget
Set `dp_target_eps` (and `delta`) on a design in `config/designs.yml`. Each site solves for its own σ with
`privacy.accountant.sigma_for` over the planned rounds; `fsn dev` reports the ε actually spent. Check the privacy table
before and after.

## Add an aggregation rule
Write it in `fl/aggregate.py` (it receives the list of updates and weights), add it to `RULES`, and to `attack_rules` in
`config/designs.yml` so it is measured under poisoning.

## Add a site to a running federation
`fsn pki --sites <names>` issues certificates from the same CA in a real deployment; add the role to the ACL only if
the site needs a new method. Revoke by adding the serial to `certs/revoked.json` and restarting the coordinator.

## Connect a real hospital
Replace `world.cohort.build` in `transport/node.run_site` with a reader for the hospital's export (FHIR, OMOP or CSV)
that returns a `SiteData`; the quality gate, training and transport stay the same. Start with `fsn site` against a
coordinator on the test network, then the privacy design.
