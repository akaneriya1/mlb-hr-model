"""Historical batter_home_runs odds ingestion from The Odds API v4.

Two snapshots per game of the ``batter_home_runs`` market (regions=us,
every book the API returns):

- **morning**: 14:00 in the park's local timezone on the game's official
  date — or, for games that start earlier than 15:00 local (day games),
  60 minutes before scheduled first pitch, so the snapshot always
  precedes the game.
- **closing**: 5 minutes before scheduled first pitch (our schedule's
  ``game_datetime_utc``; the checkpoint-(d) fix guarantees this is the
  actual makeup datetime for postponed games).

The historical endpoints return the closest stored snapshot at or before
the requested time; both the requested and returned timestamps are kept.

Endpoints & cost (verified against the v4 docs):
- ``GET /v4/historical/sports/baseball_mlb/events`` — 1 credit/request.
  One per date at 15:00 UTC (books list many games during the US
  morning; a 05:00 UTC snapshot was measured to miss ~19% of games,
  including marquee ones), commence-time-filtered to the official
  date's games; plus one narrow fallback call per still-unmatched game
  at 65 minutes before its first pitch (covers late listings and early
  international starts that have already commenced by 15:00 UTC).
- ``GET /v4/historical/sports/baseball_mlb/events/{id}/odds`` — 10 x
  markets_returned x regions = 10 credits per non-empty snapshot (1
  market, 1 region); empty responses are typically not charged.
  Actual per-request cost is read from the ``x-requests-last`` header
  and logged; the ``pilot`` command reports exact measured costs.

Event <-> game_pk matching: by (home nickname, away nickname) pair on
the official date, tie-broken by closest commence time (handles
doubleheaders); unmatched events on either side are logged and the odds
rows stored with a null game_pk.

Storage: ``data/raw/odds/date=YYYY-MM-DD.parquet``, one row per
(event, game_pk, snapshot, bookmaker, player, side): columns event_id,
game_pk, snapshot ("morning"/"closing"), requested_ts, snapshot_ts,
commence_time, home_team, away_team, book, player_name, side
("Over"/"Under" — Yes/No on the 0.5 line), point, price (american odds).
Resumable via ``_manifest.json`` ({stored, empty, failed}) exactly like
the statcast puller: completed dates are skipped, failures recorded and
retried in an end-of-run pass. Politeness: 0.35 s between requests,
3 retries with exponential backoff on 429/5xx. Aborts cleanly when the
remaining quota would not cover the next date.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import typer

from hrmodel import config
from hrmodel.ingest.parks import park_table
from hrmodel.market import odds_api_key

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

ODDS_DIR = config.RAW_DIR / "odds"
MANIFEST = ODDS_DIR / "_manifest.json"
BASE = "https://api.the-odds-api.com/v4/historical/sports/baseball_mlb"
MARKET = "batter_home_runs"
REGIONS = "us"
SLEEP = 0.35
BACKFILL_START = "2023-05-03"   # historical player props begin 2023-05-03T05:30Z


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"stored": {}, "empty": [], "failed": {}}


def _save_manifest(m: dict) -> None:
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=1))


def odds_path(date: str) -> Path:
    return ODDS_DIR / f"date={date}.parquet"


# ---------------------------------------------------------------------------
# HTTP with retries + credit tracking
# ---------------------------------------------------------------------------
class Credits:
    def __init__(self) -> None:
        self.total = 0
        self.calls = 0
        self.remaining: int | None = None

    def observe(self, resp: requests.Response) -> None:
        self.calls += 1
        last = resp.headers.get("x-requests-last")
        rem = resp.headers.get("x-requests-remaining")
        if last is not None:
            self.total += int(float(last))
        if rem is not None:
            self.remaining = int(float(rem))


def _get(url: str, params: dict, credits: Credits) -> dict | list | None:
    for attempt in range(4):
        try:
            resp = requests.get(url, params={**params, "apiKey": odds_api_key()},
                                timeout=config.REQUEST_TIMEOUT)
        except requests.RequestException as e:
            if attempt == 3:
                raise
            log.warning("request error (%s), retry %d", e, attempt + 1)
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == 3:
                resp.raise_for_status()
            time.sleep(2 ** (attempt + 1))
            continue
        if resp.status_code == 404:
            credits.observe(resp)
            return None
        resp.raise_for_status()
        credits.observe(resp)
        time.sleep(SLEEP)
        return resp.json()
    return None


# ---------------------------------------------------------------------------
# Schedule side
# ---------------------------------------------------------------------------
def _schedule_games(date: str) -> pd.DataFrame:
    season = int(date[:4])
    path = config.SCHEDULE_DIR / f"season={season}"
    if not Path(path).exists():
        return pd.DataFrame()
    g = pd.read_parquet(path)
    g = g[(g["official_date"] == date)
          & (g["game_type"].isin(["R", "F", "D", "L", "W"]))
          & (g["abstract_status"] == "Final")].copy()
    if g.empty:
        return g
    parks = park_table()[["venue_id", "tz"]]
    g = g.merge(parks, on="venue_id", how="left")
    g["tz"] = g["tz"].fillna("America/New_York")
    g["first_pitch"] = pd.to_datetime(g["game_datetime_utc"], utc=True)
    return g


def _nickname(team: str) -> str:
    return team.split()[-1].lower() if isinstance(team, str) else ""


def _snapshot_times(row: pd.Series) -> tuple[dt.datetime, dt.datetime]:
    fp = row["first_pitch"].to_pydatetime()
    local = fp.astimezone(ZoneInfo(row["tz"]))
    morning_local = local.replace(hour=14, minute=0, second=0, microsecond=0)
    morning = morning_local.astimezone(dt.timezone.utc)
    if morning > fp - dt.timedelta(minutes=60):
        morning = fp - dt.timedelta(minutes=60)
    return morning, fp - dt.timedelta(minutes=5)


# ---------------------------------------------------------------------------
# Per-date pull
# ---------------------------------------------------------------------------
def pull_date(date: str, credits: Credits) -> pd.DataFrame:
    games = _schedule_games(date)
    if games.empty:
        return pd.DataFrame()

    d = dt.date.fromisoformat(date)
    ev = _get(f"{BASE}/events", {
        "date": f"{date}T15:00:00Z",
        "commenceTimeFrom": f"{date}T04:00:00Z",
        "commenceTimeTo": f"{(d + dt.timedelta(days=1)).isoformat()}T09:00:00Z",
    }, credits)
    events = (ev or {}).get("data", [])

    def _frame(evts: list) -> pd.DataFrame:
        e = pd.DataFrame(evts)
        e["commence"] = pd.to_datetime(e["commence_time"], utc=True)
        e["hnick"] = e["home_team"].map(_nickname)
        e["anick"] = e["away_team"].map(_nickname)
        return e

    edf = _frame(events) if events else pd.DataFrame(
        columns=["id", "commence_time", "home_team", "away_team",
                 "commence", "hnick", "anick"])
    games = games.assign(hnick=games["home_team"].map(_nickname),
                         anick=games["away_team"].map(_nickname))

    # match events to game_pks: nickname pair, then closest commence time
    used: set[str] = set()
    rows = []
    for _, g in games.iterrows():
        cand = edf[(edf["hnick"] == g["hnick"]) & (edf["anick"] == g["anick"])
                   & (~edf["id"].isin(used))]
        if cand.empty:
            # fallback: the board near this game's first pitch (late
            # listings; early international starts gone from the 15:00 list)
            fp = g["first_pitch"].to_pydatetime()
            ev2 = _get(f"{BASE}/events", {
                "date": (fp - dt.timedelta(minutes=65)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commenceTimeFrom": (fp - dt.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commenceTimeTo": (fp + dt.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }, credits)
            e2 = (ev2 or {}).get("data", [])
            if e2:
                edf2 = _frame(e2)
                cand = edf2[(edf2["hnick"] == g["hnick"])
                            & (edf2["anick"] == g["anick"])
                            & (~edf2["id"].isin(used))]
        if cand.empty:
            log.warning("%s: no odds event for %s @ %s (game %s)",
                        date, g["away_team"], g["home_team"], g["game_pk"])
            continue
        best = cand.iloc[(cand["commence"] - g["first_pitch"]).abs().argsort()].iloc[0]
        used.add(best["id"])
        morning, closing = _snapshot_times(g)
        for label, ts in (("morning", morning), ("closing", closing)):
            od = _get(f"{BASE}/events/{best['id']}/odds", {
                "regions": REGIONS, "markets": MARKET,
                "oddsFormat": "american",
                "date": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }, credits)
            data = (od or {}).get("data") or {}
            for bk in data.get("bookmakers", []):
                for mkt in bk.get("markets", []):
                    if mkt.get("key") != MARKET:
                        continue
                    for o in mkt.get("outcomes", []):
                        rows.append({
                            "event_id": best["id"], "game_pk": g["game_pk"],
                            "official_date": date, "snapshot": label,
                            "requested_ts": ts.isoformat(),
                            "snapshot_ts": (od or {}).get("timestamp"),
                            "commence_time": best["commence_time"],
                            "home_team": best["home_team"],
                            "away_team": best["away_team"],
                            "book": bk["key"],
                            "player_name": o.get("description"),
                            "side": o.get("name"),
                            "point": o.get("point"),
                            "price": o.get("price"),
                        })
    return pd.DataFrame(rows)


def store_date(date: str, credits: Credits, manifest: dict) -> int:
    try:
        df = pull_date(date, credits)
    except Exception as e:  # noqa: BLE001 - recorded and retried
        log.error("%s: FAILED %s", date, e)
        manifest["failed"][date] = str(e)
        _save_manifest(manifest)
        return 0
    if df.empty:
        if date not in manifest["empty"]:
            manifest["empty"].append(date)
    else:
        ODDS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(odds_path(date), index=False)
        manifest["stored"][date] = len(df)
    manifest["failed"].pop(date, None)
    _save_manifest(manifest)
    return len(df)


def _mlb_dates(start: str, end: str) -> list[str]:
    """Official dates with completed MLB games in our schedule."""
    dates: list[str] = []
    for season in range(int(start[:4]), int(end[:4]) + 1):
        p = config.SCHEDULE_DIR / f"season={season}"
        if not Path(p).exists():
            continue
        g = pd.read_parquet(p)
        g = g[(g["game_type"].isin(["R", "F", "D", "L", "W"]))
              & (g["abstract_status"] == "Final")]
        dates += [x for x in g["official_date"].unique() if start <= x <= end]
    return sorted(set(dates))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
@app.command()
def pilot(start: str = typer.Option("2024-06-03", "--start"),
          days: int = typer.Option(7, "--days")) -> None:
    """Pull a small window and report exact measured credit costs."""
    d0 = dt.date.fromisoformat(start)
    window = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(days)]
    manifest = _load_manifest()
    credits = Credits()
    n_games = 0
    per_date = []
    for date in window:
        before = credits.total
        games = _schedule_games(date)
        n = store_date(date, credits, manifest)
        n_games += len(games)
        per_date.append({"date": date, "games": len(games), "rows": n,
                         "credits": credits.total - before})
        log.info("%s: %d games, %d rows, %d credits (remaining %s)",
                 date, len(games), n, credits.total - before, credits.remaining)
    print(json.dumps({
        "window": per_date,
        "total_credits": credits.total, "total_calls": credits.calls,
        "games": n_games,
        "credits_per_game": round(credits.total / max(n_games, 1), 2),
        "quota_remaining": credits.remaining,
    }, indent=1))


@app.command()
def backfill(start: str = typer.Option(BACKFILL_START, "--start"),
             end: str = typer.Option(None, "--end")) -> None:
    """Resumable full pull; skips stored/empty dates, retries failed."""
    end = end or dt.date.today().isoformat()
    manifest = _load_manifest()
    credits = Credits()
    todo = [d for d in _mlb_dates(start, end)
            if d not in manifest["stored"] and d not in manifest["empty"]]
    log.info("backfill: %d dates to pull", len(todo))
    for i, date in enumerate(todo):
        if credits.remaining is not None and credits.remaining < 400:
            log.error("quota nearly exhausted (%s left) — stopping cleanly",
                      credits.remaining)
            break
        n = store_date(date, credits, manifest)
        log.info("[%d/%d] %s: %d rows (%d credits so far, remaining %s)",
                 i + 1, len(todo), date, n, credits.total, credits.remaining)
    for date in list(manifest["failed"]):
        log.info("retrying failed date %s", date)
        store_date(date, credits, manifest)
    log.info("backfill done: %d credits used, %d stored, %d empty, %d failed",
             credits.total, len(manifest["stored"]), len(manifest["empty"]),
             len(manifest["failed"]))


@app.command("pull-date")
def pull_date_cmd(date: str) -> None:
    manifest = _load_manifest()
    credits = Credits()
    n = store_date(date, credits, manifest)
    print(f"{date}: {n} rows, {credits.total} credits, remaining {credits.remaining}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    app()
