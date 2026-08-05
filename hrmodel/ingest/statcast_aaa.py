"""Daily AAA Statcast ingestion (Savant minor-league search CSV).

Mirrors ``ingest/statcast.py`` for Triple-A (sport_id 11) — the only
minor-league level pulled, selected via ``hfLevel=AAA|`` on the
``statcast-search-minors/csv`` endpoint (verified: AAA-only team codes;
the unfiltered feed also includes tracked Single-A/FSL parks).

Outputs: per-day parquet at
``data/raw/statcast_aaa/season=YYYY/date=YYYY-MM-DD.parquet`` (all CSV
columns kept), plus ``_empty_dates.json`` / ``_failed_dates.json``
manifests with the same semantics as the MLB ingester: resumable,
idempotent, polite (2.5s sleep), and days within the last 3 days are
never marked empty (Savant posting lag).

AAA data begins 2023 (Hawk-Eye installed league-wide that season).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

AAA_DIR = config.RAW_DIR / "statcast_aaa"
EMPTY_MANIFEST = AAA_DIR / "_empty_dates.json"
FAILED_MANIFEST = AAA_DIR / "_failed_dates.json"

URL = "https://baseballsavant.mlb.com/statcast-search-minors/csv"
HEADERS = {"User-Agent": "Mozilla/5.0"}
AAA_FIRST_SEASON = 2023

# Generous AAA season windows (opening late March, regular season through
# late September, playoffs early October). Empty days cost one request.
AAA_DATE_RANGES: dict[int, tuple[str, str]] = {
    2023: ("2023-03-31", "2023-10-05"),
    2024: ("2024-03-29", "2024-10-05"),
    2025: ("2025-03-28", "2025-10-05"),
    2026: ("2026-03-27", "2026-10-05"),
}


def _load_manifest(path: Path) -> set[str]:
    if path.exists():
        return set(json.loads(path.read_text()))
    return set()


def _save_manifest(path: Path, dates: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(sorted(dates), indent=0))
    tmp.replace(path)


def season_days(season: int) -> list[dt.date]:
    if season not in AAA_DATE_RANGES:
        return []
    start_s, end_s = AAA_DATE_RANGES[season]
    start = dt.date.fromisoformat(start_s)
    end = min(dt.date.fromisoformat(end_s),
              dt.date.today() - dt.timedelta(days=1))
    if end < start:
        return []
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def day_path(day: dt.date) -> Path:
    return AAA_DIR / f"season={day.year}" / f"date={day.isoformat()}.parquet"


def missing_days(seasons: list[int]) -> list[dt.date]:
    empty = _load_manifest(EMPTY_MANIFEST)
    out: list[dt.date] = []
    for season in seasons:
        for day in season_days(season):
            if day.isoformat() in empty or day_path(day).exists():
                continue
            out.append(day)
    return out


def _pull_day_raw(day: dt.date) -> pd.DataFrame:
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(stop=stop_after_attempt(5),
           wait=wait_exponential(multiplier=2, min=4, max=60), reraise=True)
    def _go() -> pd.DataFrame:
        d = day.isoformat()
        r = requests.get(URL, params={
            "all": "true", "type": "details", "minors": "true",
            "hfLevel": "AAA|", "game_date_gt": d, "game_date_lt": d,
        }, timeout=180, headers=HEADERS)
        r.raise_for_status()
        return pd.read_csv(io.StringIO(r.text), low_memory=False)

    return _go()


def write_day(day: dt.date, df: pd.DataFrame) -> None:
    if df is None or len(df) == 0:
        if day >= dt.date.today() - dt.timedelta(days=3):
            log.info("statcast_aaa %s: 0 pitches but recent — retry later", day)
            return
        empty = _load_manifest(EMPTY_MANIFEST)
        empty.add(day.isoformat())
        _save_manifest(EMPTY_MANIFEST, empty)
        return
    path = day_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def backfill(seasons: list[int] | None = None,
             sleep_s: float | None = None) -> dict[str, int]:
    seasons = seasons or [s for s in AAA_DATE_RANGES
                          if s >= AAA_FIRST_SEASON]
    sleep_s = config.STATCAST_SLEEP_SECONDS if sleep_s is None else sleep_s
    todo = missing_days(seasons)
    log.info("statcast_aaa backfill: %d days for seasons %s", len(todo), seasons)
    counters = {"pulled": 0, "empty": 0, "failed": 0, "rows": 0}
    failed = _load_manifest(FAILED_MANIFEST)

    def attempt(day: dt.date) -> None:
        df = _pull_day_raw(day)
        write_day(day, df)
        n = 0 if df is None else len(df)
        if n == 0:
            counters["empty"] += 1
        else:
            counters["pulled"] += 1
            counters["rows"] += n
        log.info("statcast_aaa %s: %d pitches", day, n)

    for day in todo:
        try:
            attempt(day)
            failed.discard(day.isoformat())
        except Exception as e:  # noqa: BLE001
            log.warning("statcast_aaa %s FAILED: %s", day, e)
            failed.add(day.isoformat())
            counters["failed"] += 1
        _save_manifest(FAILED_MANIFEST, failed)
        time.sleep(sleep_s)

    for iso in sorted(failed):
        day = dt.date.fromisoformat(iso)
        if day_path(day).exists():
            failed.discard(iso)
            continue
        try:
            attempt(day)
            failed.discard(iso)
            counters["failed"] -= 1
        except Exception as e:  # noqa: BLE001
            log.warning("statcast_aaa retry %s FAILED again: %s", day, e)
        _save_manifest(FAILED_MANIFEST, failed)
        time.sleep(sleep_s)

    log.info("statcast_aaa backfill done: %s (still failed: %s)",
             counters, sorted(failed))
    return counters


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         sleep_s: float = typer.Option(None, "--sleep")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    backfill(list(seasons) if seasons else None, sleep_s=sleep_s)


if __name__ == "__main__":
    app()
