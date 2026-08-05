"""MLB transactions ingestion (StatsAPI ``/api/v1/transactions``).

Pulls league transactions 2016→present in month chunks and writes one
parquet per season to ``data/raw/transactions/season=YYYY.parquet``.

Kept rows (grain: one row per transaction id x person):
- typeCode in {CU Recalled, SE Selected, OPT Optioned, DES Designated
  for Assignment, TR Trade, CLW Claimed Off Waivers, OUT Outrighted} at
  any level (these are roster moves between levels / clubs), plus
- SC (Status Change) rows whose to-team is an MLB club — this is where
  IL placements and IL activations live, identified from the
  description text and flagged ``il_place`` / ``il_activate``.

Columns: transaction_id, player_id, date, effective_date, type_code,
type_desc, move (normalized), from_team_id, to_team_id, description.

Invariants
----------
- Resumable: a completed past season is skipped unless --force; the
  current season is always re-pulled in full (transactions backfill
  retroactively, and a season file is small).
- Polite: ~0.6s sleep between month requests, tenacity retries.
- MLBAM person ids are consistent across majors and minors (verified in
  the Phase 4 report on known call-ups), so no id mapping is needed.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

TRANSACTIONS_DIR = config.RAW_DIR / "transactions"
API = "https://statsapi.mlb.com/api/v1/transactions"
TEAMS_API = "https://statsapi.mlb.com/api/v1/teams"
SLEEP_S = 0.6
KEEP_TYPES = ("CU", "SE", "OPT", "DES", "TR", "CLW", "OUT")

# The IL was named the "disabled list" before the 2019 season; both forms
# must match or pre-2019 seasons silently lose their IL rows.
_IL_PLACE = re.compile(
    r"placed .* on the .*(injured|disabled) list", re.IGNORECASE)
_IL_ACT = re.compile(
    r"(activated|reinstated) .* from the .*(injured|disabled) list",
    re.IGNORECASE)

MOVE_BY_TYPE = {"CU": "recall", "SE": "select", "OPT": "option",
                "DES": "dfa", "TR": "trade", "CLW": "waiver_claim",
                "OUT": "outright"}


def season_path(season: int) -> Path:
    return TRANSACTIONS_DIR / f"season={season}.parquet"


def _mlb_team_ids() -> set[int]:
    r = requests.get(TEAMS_API, params={"sportId": 1},
                     timeout=config.REQUEST_TIMEOUT)
    r.raise_for_status()
    return {t["id"] for t in r.json()["teams"]}


def _pull_range(start: dt.date, end: dt.date) -> list[dict]:
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(stop=stop_after_attempt(5),
           wait=wait_exponential(multiplier=2, min=2, max=60), reraise=True)
    def _go() -> list[dict]:
        r = requests.get(API, params={"startDate": start.isoformat(),
                                      "endDate": end.isoformat()},
                         timeout=config.REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json().get("transactions", [])

    return _go()


def _classify(row: dict, mlb_ids: set[int]) -> str | None:
    """Normalized move name, or None if the row is dropped."""
    tc = row.get("typeCode")
    if tc in KEEP_TYPES:
        return MOVE_BY_TYPE[tc]
    if tc == "SC":
        to_id = (row.get("toTeam") or {}).get("id")
        if to_id not in mlb_ids:
            return None
        desc = row.get("description") or ""
        if _IL_PLACE.search(desc):
            return "il_place"
        if _IL_ACT.search(desc):
            return "il_activate"
        return None
    return None


def build_season(season: int, force: bool = False) -> pd.DataFrame | None:
    """Pull one season's transactions (full calendar year, so offseason
    trades/selections that matter for the next spring are captured)."""
    path = season_path(season)
    is_past = season < dt.date.today().year
    if path.exists() and is_past and not force:
        log.info("transactions season %s already stored, skipping", season)
        return None
    mlb_ids = _mlb_team_ids()
    start = dt.date(season, 1, 1)
    end = min(dt.date(season, 12, 31), dt.date.today())
    rows: list[dict] = []
    cur = start
    while cur <= end:
        nxt = min(end, (cur.replace(day=1) + dt.timedelta(days=45))
                  .replace(day=1) - dt.timedelta(days=1))
        txs = _pull_range(cur, nxt)
        for t in txs:
            person = t.get("person") or {}
            if not person.get("id"):
                continue
            move = _classify(t, mlb_ids)
            if move is None:
                continue
            rows.append({
                "transaction_id": t.get("id"),
                "player_id": person["id"],
                "player_name": person.get("fullName"),
                "date": t.get("date"),
                "effective_date": t.get("effectiveDate") or t.get("date"),
                "type_code": t.get("typeCode"),
                "type_desc": t.get("typeDesc"),
                "move": move,
                "from_team_id": (t.get("fromTeam") or {}).get("id"),
                "to_team_id": (t.get("toTeam") or {}).get("id"),
                "description": t.get("description"),
            })
        log.info("transactions %s..%s: %d kept so far", cur, nxt, len(rows))
        cur = nxt + dt.timedelta(days=1)
        time.sleep(SLEEP_S)
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["transaction_id", "player_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("transactions season %s: %d rows -> %s", season, len(df), path)
    return df


def backfill(first: int = 2016, force: bool = False) -> None:
    for season in range(first, dt.date.today().year + 1):
        build_season(season, force=force)


def load_all() -> pd.DataFrame:
    files = sorted(TRANSACTIONS_DIR.glob("season=*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


@app.command()
def main(first: int = typer.Option(2016, "--first"),
         force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    backfill(first=first, force=force)


if __name__ == "__main__":
    app()
