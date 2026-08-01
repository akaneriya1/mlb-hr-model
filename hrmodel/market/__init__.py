"""Market-data layer: odds ingestion, de-vigging, CLV evaluation.

The model is market-blind by design — nothing in this package feeds
features or training. Odds are a benchmark and evaluation layer only.

Credentials: ``ODDS_API_KEY`` is read from the environment or from a
gitignored ``.env`` file at the project root (``KEY=value`` lines, no
quotes needed). The key is never logged and never committed.
"""

from __future__ import annotations

import os

from hrmodel import config


def load_env() -> None:
    """Populate os.environ from PROJECT_ROOT/.env (idempotent, no deps)."""
    envf = config.PROJECT_ROOT / ".env"
    if not envf.exists():
        return
    for line in envf.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def odds_api_key() -> str:
    load_env()
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit(
            "ODDS_API_KEY not set. Put `ODDS_API_KEY=<key>` in a .env file "
            "at the project root (gitignored) or export it.")
    return key
