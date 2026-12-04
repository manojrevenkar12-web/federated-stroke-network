"""Checks the held-out report against config/evals.yml: each check reads a number by dotted path and compares it with a
fixed value or with another number from the report, optionally as a ratio."""
from __future__ import annotations

OPS = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b, "le": lambda a, b: a <= b}


def get(report: dict, path: str):
    cur = report
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def evaluate(report: dict, contract: dict) -> list[dict]:
    out = []
    for c in contract["checks"]:
        a = get(report, c["metric"])
        if "ratio_to" in c:
            base = get(report, c["ratio_to"])
            a = a / base if base else None
        b = get(report, c["compare"]) if "compare" in c else c["value"]
        ok = a is not None and b is not None and bool(OPS[c["op"]](a, b))
        out.append({"id": c["id"], "owner": c["owner"], "claim": c["claim"], "value": a, "against": b, "passed": ok})
    return out
