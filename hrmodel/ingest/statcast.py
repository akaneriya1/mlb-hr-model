"""Daily Statcast ingestion.

Pulls raw pitch-level Statcast data one calendar day at a time via
``pybaseball.statcast`` and writes each day to
``data/raw/statcast/season=YYYY/date=YYYY-MM-DD.parquet``.

Inputs:  Baseball Savant via pybaseball (HTTP).
Outputs: per-day parquet partitions (all columns kept), plus two manifests:
         ``_empty_dates.json`` (days confirmed to have zero pitches — off
         days) and ``_failed_dates.json`` (days that failed after retries).

Invariants
----------
- Resumable & idempotent: a day is pulled only if its parquet file does not
  exist and the day is not in the empty-dates manifest.
- Polite: ~2.5s sleep between HTTP pulls, tenacity exponential backoff.
- All game types are kept (regular season, postseason, exhibitions);
  downstream filters on the ``game_type`` column.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import typer

from hrmodel import config

log = logging.getLogger(__name__)

app = typer.Typer(add_completion=False)

EMPTY_MANIFEST = config.STATCAST_DIR / "_empty_dates.json"
FAILED_MANIFEST = config.STATCAST_FAILED_MANIFEST


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------
def _load_manifest(path: Path) -> set[str]:
    if path.exists():
        return set(json.loads(path.read_text()))
    return set()


def _save_manifest(path: Path, dates: set[str]) -> None:
    """Atomic write (temp + rename) so concurrent pullers cannot tear the
    file; a lost update between processes only means a harmless re-pull."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(sorted(dates), indent=0))
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Date iteration
# ---------------------------------------------------------------------------
def season_days(season: int) -> list[dt.date]:
    """All calendar days inside the configured window for a season."""
    start_s, end_s = config.SEASON_DATE_RANGES[season]
    start = dt.date.fromisoformat(start_s)
    end = min(dt.date.fromisoformat(end_s), dt.date.today() - dt.timedelta(days=1))
    if end < start:
        return []
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def day_path(day: dt.date) -> Path:
    return config.STATCAST_DIR / f"season={day.year}" / f"date={day.isoformat()}.parquet"


def missing_days(seasons: list[int]) -> list[dt.date]:
    """Days not yet stored and not known-empty, in chronological order."""
    empty = _load_manifest(EMPTY_MANIFEST)
    out: list[dt.date] = []
    for season in seasons:
        for day in season_days(season):
            if day.isoformat() in empty:
                continue
            if day_path(day).exists():
                continue
            out.append(day)
    return out


# ---------------------------------------------------------------------------
# Pulling
# ---------------------------------------------------------------------------
def _pull_day_raw(day: dt.date) -> pd.DataFrame:
    """Single-day statcast pull with retries. Imported lazily so tests that
    never touch the network do not import pybaseball."""
    from tenacity import retry, stop_after_attempt, wait_exponential

    import pybaseball

    pybaseball.cache.enable()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True,
    )
    def _go() -> pd.DataFrame:
        d = day.isoformat()
        return pybaseball.statcast(start_dt=d, end_dt=d, verbose=False, parallel=False)

    return _go()


def write_day(day: dt.date, df: pd.DataFrame) -> None:
    """Write one day's pitches, or record the day as empty.

    Days in the last 3 days that return zero pitches are NOT marked empty:
    Savant posts data with a lag, so an early pull of a real game day would
    otherwise be skipped forever. They stay "missing" and are retried on
    the next update.
    """
    if df is None or len(df) == 0:
        if day >= dt.date.today() - dt.timedelta(days=3):
            log.info("statcast %s: 0 pitches but recent — will retry later", day)
            return
        empty = _load_manifest(EMPTY_MANIFEST)
        empty.add(day.isoformat())
        _save_manifest(EMPTY_MANIFEST, empty)
        return
    path = day_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deprecated/object columns can carry mixed types; stringify object cols
    # that pyarrow chokes on is unnecessary in practice — savant returns
    # consistent types — so write directly.
    df.to_parquet(path, index=False)


def backfill(seasons: list[int] | None = None, sleep_s: float | None = None) -> dict[str, int]:
    """Pull every missing day for the given seasons. Returns counters."""
    seasons = seasons or [
        s for s in range(config.FIRST_SEASON, config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    sleep_s = config.STATCAST_SLEEP_SECONDS if sleep_s is None else sleep_s
    todo = missing_days(seasons)
    log.info("statcast backfill: %d days to pull for seasons %s", len(todo), seasons)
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
        log.info("statcast %s: %d pitches", day, n)

    for day in todo:
        try:
            attempt(day)
            failed.discard(day.isoformat())
        except Exception as e:  # noqa: BLE001 - log & continue, manifest retries later
            log.warning("statcast %s FAILED: %s", day, e)
            failed.add(day.isoformat())
            counters["failed"] += 1
        _save_manifest(FAILED_MANIFEST, failed)
        time.sleep(sleep_s)

    # end-of-run retry pass over the failure manifest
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
            log.warning("statcast retry %s FAILED again: %s", day, e)
        _save_manifest(FAILED_MANIFEST, failed)
        time.sleep(sleep_s)

    log.info("statcast backfill done: %s (still failed: %s)", counters, sorted(failed))
    return counters


def last_stored_date() -> dt.date | None:
    files = sorted(config.STATCAST_DIR.glob("season=*/date=*.parquet"))
    if not files:
        return None
    return dt.date.fromisoformat(files[-1].stem.split("=")[1])


def update() -> dict[str, int]:
    """Incremental pull: everything after the last stored date, up to yesterday."""
    last = last_stored_date()
    seasons = [
        s for s in range(last.year if last else config.FIRST_SEASON,
                         config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    return backfill(seasons)


@app.command()
def main(
    seasons: list[int] = typer.Option(None, "--season", help="Seasons to backfill (default: all)"),
    update_only: bool = typer.Option(False, "--update", help="Pull only dates after the last stored date"),
    sleep_s: float = typer.Option(None, "--sleep", help="Seconds between requests"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if update_only:
        update()
    else:
        backfill(list(seasons) if seasons else None, sleep_s=sleep_s)


if __name__ == "__main__":
    app()
