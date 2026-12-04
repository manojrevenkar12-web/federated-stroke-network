# 3. A quality gate at every hospital, also at inference

## Context
Hospital exports differ: a site sends glucose in mmol/L, another duplicates rows, a scanner produces blank images. In a
federation nobody can look at the data centrally, so bad exports silently degrade everyone's model.

## Decision
Each site runs the same gate before training (duplicates, unit detection, ranges, imputation, image checks) and reports
only counts. At inference the gate never drops a patient: it imputes and replaces a broken scan with a template.

## Consequences
In the lab the gate is worth about two AUROC points to the whole network; its counts tell the data steward which
site to call.
