"""Daily odds collector: archive catch-up + live snapshot for today.

Two jobs per run (``python -m hrmodel collect-odds [--date D]``):

1. **Archive catch-up** — the exact historical two-snapshot pull
   (morning/closing, see ingest_odds.py) for every completed date not yet
   in the manifest, through yesterday. Same store, same manifest, same
   semantics as the backfill, so the archive stays gap-free no matter how
   irregularly the collector runs. Cost: ~20 credits per game (historical
   10x rate).

2. **Live snapshot for today** — current ``batter_home_runs`` odds for
   today's games from the LIVE endpoints (events list free; odds 1
   credit per game = regions x markets, no historical multiplier).
   Rows are labeled ``snapshot='live'`` with a ``pulled_at`` timestamp,
   de-vigged with the same pipeline (name mapping augmented with today's
   posted lineups from the schedule API, since stored lineups only exist
   for completed games), and written to
   ``data/interim/market/live_date=YYYY-MM-DD.parquet`` (latest pull
   wins). The predict CLI joins this file for its edge columns. Live
   rows are NOT written into the historical archive — the archive gets
   today's exact morning/closing snapshots tomorrow via job 1.

No-side (Under 0.5) prices are stored and surfaced per book wherever any
book posts them, exactly as in the historical pipeline.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd
import typer

from hrmodel import config
from hrmodel.market import odds_api_key  # noqa: F401 - key check at import use
from hrmodel.market.devig import OUT_DIR, devig, map_names, norm_name
from hrmodel.market.ingest_odds import (Credits, _get, _load_manifest,
                                        _mlb_dates, _nickname, store_date)

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

LIVE_BASE = "https://api.the-odds-api.com/v4/sports/baseball_mlb"


def live_path(date: str) -> Path:
    return OUT_DIR / f"live_date={date}.parquet"


def open_path(date: str) -> Path:
    """Night-before "open" snapshot for the date (``collect-odds --for
    tomorrow``). Merge-keep-first store: each (game, batter)'s earliest
    captured line is the open and is never overwritten; re-runs the same
    night only ADD players whose props were posted later."""
    return OUT_DIR / f"open_date={date}.parquet"


def catchup(credits: Credits) -> int:
    """Historical two-snapshot pull for all missing dates through yesterday."""
    manifest = _load_manifest()
    yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    todo = [d for d in _mlb_dates("2023-05-03", yesterday)
            if d not in manifest["stored"] and d not in manifest["empty"]]
    for date in todo:
        n = store_date(date, credits, manifest)
        log.info("catchup %s: %d rows", date, n)
    return len(todo)


def _recent_booksum(n_days: int = 14) -> float:
    """Median two-sided booksum (pYes+pNo) over the most recent archive
    days — the fallback overround for Yes-only live boards. Falls back to
    1.08 (typical HR-prop overround in the archive) with no data."""
    from hrmodel.market.devig import american_to_prob
    from hrmodel.market.ingest_odds import ODDS_DIR

    files = sorted(ODDS_DIR.glob("date=*.parquet"))[-n_days:]
    if not files:
        return 1.08
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df["point"] == 0.5]
    df["p_raw"] = american_to_prob(df["price"])
    piv = df.pivot_table(index=["game_pk", "snapshot", "player_name", "book"],
                         columns="side", values="p_raw", aggfunc="first")
    if "Over" not in piv or "Under" not in piv:
        return 1.08
    s = (piv["Over"] + piv["Under"]).dropna()
    return float(s.median()) if len(s) else 1.08


def live_today(date: str, credits: Credits,
               snapshot: str = "live") -> pd.DataFrame:
    """Current odds for the date's games, labeled ``snapshot`` ('live' for
    today's collector, 'open' for the night-before capture). 'live' writes
    latest-wins; 'open' merges keep-first (see open_path)."""
    from hrmodel.model.predict import fetch_day

    games, posted_lineups = fetch_day(date)
    if games.empty:
        log.info("%s: no games", date)
        return pd.DataFrame()
    games["first_pitch"] = pd.to_datetime(games["game_datetime_utc"], utc=True)
    games["hnick"] = games["home_team"].map(_nickname)
    games["anick"] = games["away_team"].map(_nickname)

    ev = _get(f"{LIVE_BASE}/events", {}, credits) or []
    edf = pd.DataFrame(ev)
    if edf.empty:
        log.warning("%s: live events list empty", date)
        return pd.DataFrame()
    edf["commence"] = pd.to_datetime(edf["commence_time"], utc=True)
    lo = pd.Timestamp(f"{date}T04:00:00Z")
    hi = lo + pd.Timedelta(hours=29)
    edf = edf[(edf["commence"] >= lo) & (edf["commence"] <= hi)]
    edf["hnick"] = edf["home_team"].map(_nickname)
    edf["anick"] = edf["away_team"].map(_nickname)

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    used: set[str] = set()
    rows = []
    for _, g in games.iterrows():
        cand = edf[(edf["hnick"] == g["hnick"]) & (edf["anick"] == g["anick"])
                   & (~edf["id"].isin(used))]
        if cand.empty:
            log.warning("%s: no live odds event for %s @ %s", date,
                        g["away_team"], g["home_team"])
            continue
        best = cand.iloc[(cand["commence"] - g["first_pitch"]).abs().argsort()].iloc[0]
        used.add(best["id"])
        od = _get(f"{LIVE_BASE}/events/{best['id']}/odds", {
            "regions": "us", "markets": "batter_home_runs",
            "oddsFormat": "american"}, credits)
        for bk in (od or {}).get("bookmakers", []):
            for mkt in bk.get("markets", []):
                if mkt.get("key") != "batter_home_runs":
                    continue
                for o in mkt.get("outcomes", []):
                    rows.append({
                        "event_id": best["id"], "game_pk": g["game_pk"],
                        "official_date": date, "snapshot": snapshot,
                        "requested_ts": now, "snapshot_ts": now,
                        "commence_time": best["commence_time"],
                        "home_team": best["home_team"],
                        "away_team": best["away_team"],
                        "book": bk["key"], "player_name": o.get("description"),
                        "side": o.get("name"), "point": o.get("point"),
                        "price": o.get("price"), "pulled_at": now,
                    })
    raw = pd.DataFrame(rows)
    if raw.empty:
        log.info("%s %s: 0/%d games with posted HR props — nothing stored",
                 date, snapshot, len(games))
        return raw

    raw = raw[(raw["point"] == 0.5) & raw["side"].isin(["Over", "Under"])
              & ~raw["player_name"].isin(["No Home Run", "Any Player", "No HR"])]
    mapped, stats = map_names(raw.copy())
    # augment with today's posted lineups (stored lineups lack today)
    unmatched_names = set(raw["player_name"].map(norm_name)) - \
        set(mapped["name_norm"])
    if not posted_lineups.empty and unmatched_names:
        lu = posted_lineups.assign(
            name_norm=posted_lineups["batter_name"].map(norm_name))
        add = raw[raw["player_name"].map(norm_name).isin(unmatched_names)].copy()
        add["name_norm"] = add["player_name"].map(norm_name)
        add = add.merge(lu.drop_duplicates(["game_pk", "name_norm"])[
            ["game_pk", "name_norm", "batter_id"]],
            on=["game_pk", "name_norm"], how="inner")
        mapped = pd.concat([mapped, add], ignore_index=True)
    log.info("%s live: %d raw rows, unmatched rate %.4f", date, len(raw),
             stats["unmatched_rate"])
    out = devig(mapped, fallback_booksum=_recent_booksum())
    # Phase 5C Stage C0 daily anomaly line (always printed): single-book
    # quotes with no No side were never cross-validated; extreme implied
    # values among them are the placeholder-board signature. The model-
    # aware quarantine itself happens at the joins (predict / hybrid),
    # which see p_hr; this line is the collector-side early warning.
    unval = (out["n_books"] <= 1) & (out["n_books_no"].fillna(0) == 0)
    extreme = unval & ((out["implied_prob"] < 0.03)
                       | (out["implied_prob"] > 0.55))
    per_game = (out.loc[extreme].groupby("game_pk").size().to_dict()
                if extreme.any() else {})
    log.info("%s %s anomaly line: %d/%d single-book unvalidated quotes, "
             "%d extreme (implied <0.03 or >0.55)%s", date, snapshot,
             int(unval.sum()), len(out), int(extreme.sum()),
             f" — games {per_game}" if per_game else "")
    out["pulled_at"] = now
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = open_path(date) if snapshot == "open" else live_path(date)
    if snapshot == "open" and path.exists():
        prev = pd.read_parquet(path)
        seen = set(zip(prev["game_pk"], prev["batter_id"]))
        add = out[[t not in seen for t in
                   zip(out["game_pk"], out["batter_id"])]]
        log.info("%s open: %d batters already captured (kept as open), "
                 "%d newly posted added", date, len(prev), len(add))
        out = pd.concat([prev, add], ignore_index=True)
    out.to_parquet(path, index=False)
    log.info("%s %s: %d de-vigged rows, %d/%d games with posted props, "
             "%d batters -> %s", date, snapshot, len(out),
             out["game_pk"].nunique(), len(games), out["batter_id"].nunique(),
             path)
    return out


def collect(date: str | None = None, for_: str | None = None) -> None:
    if for_:
        # nightly open-snapshot mode: capture whatever HR props are posted
        # for a FUTURE date (usually tomorrow) as that date's 'open';
        # no archive catch-up, no live file — just the open store
        target = ((dt.date.today() + dt.timedelta(days=1)).isoformat()
                  if for_.strip().lower() == "tomorrow"
                  else dt.date.fromisoformat(for_.strip()).isoformat())
        credits = Credits()
        opened = live_today(target, credits, snapshot="open")
        log.info("open collect done for %s: %d rows, %d credits "
                 "(remaining %s)", target, len(opened), credits.total,
                 credits.remaining)
        return
    date = date or dt.date.today().isoformat()
    credits = Credits()
    n_catch = catchup(credits)
    live = live_today(date, credits)
    log.info("collect done: %d archive dates caught up, %d live rows, "
             "%d credits (remaining %s)",
             n_catch, len(live), credits.total, credits.remaining)


@app.command()
def main(date: str = typer.Option(None, "--date"),
         for_: str = typer.Option(None, "--for",
                                  help="'tomorrow' (or a future date): "
                                       "capture the night-before 'open' "
                                       "snapshot only")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    collect(date, for_)


if __name__ == "__main__":
    app()
