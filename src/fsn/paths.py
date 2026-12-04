from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
REPORTS = Path(os.environ.get("FSN_REPORTS", ROOT / "reports"))
DOCS = ROOT / "docs"


def load(name: str) -> dict:
    return yaml.safe_load((CONFIG / f"{name}.yml").read_text(encoding="utf-8"))
