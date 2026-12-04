"""Daily inference CLI.

``python -m hrmodel.predict --date 2026-07-30 [--refresh]``

1. ``--refresh``: incremental statcast pull through yesterday, rebuild the
   current season's PA table, score new batted balls with the persisted
   xHR model, and force-rebuild the event caches.
2. Pull the date's schedule + probables + posted lineups
   (``hydrate=probablePitcher,lineups``; the hydrated player lists are in
   batting order). Where a lineup is unposted, project the team's most
   common lineup vs the probable starter's hand over the last 30 days and
   flag ``lineup_projected=True``.
3. Weather forecast from the Open-Meteo forecast endpoint (same variable
   derivations as the archive); park monthly climatology (historical
   archive means) as fallback; NaN weather tolerated by the model.
4. Assemble slate rows through the SAME ``slate.assemble`` path as
   training, score with the live model (falls back to "best" if the live
   artifact does not exist), calibrate.
5. Write ``predictions/YYYY-MM-DD.csv`` ranked by p_hr with top-5
   feature contributions per row (LightGBM pred_contrib) and flags;
   print a top-25 table.

Missing-input behavior: no probable pitcher -> bullpen-heavy mixture +
``starter_known=0`` flag; no weather -> climatology/NaN; unknown players ->
league-prior features.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build import slate as slate_mod
from hrmodel.ingest.parks import park_table
from hrmodel.ingest.weather import FORECAST_URL, HOURLY_VARS, _fetch_hourly, derive_features

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)


def resolve_date(date: str | None) -> str:
    """'today'/'yesterday'/None -> real ISO dates; anything else must BE
    an ISO date. (The literal string 'today' used to reach the MLB
    schedule API as startDate=today and 400 — 2026-08-02 ops fix.)"""
    today = dt.date.today()
    if date is None or date.strip().lower() == "today":
        return today.isoformat()
    if date.strip().lower() == "yesterday":
        return (today - dt.timedelta(days=1)).isoformat()
    return dt.date.fromisoformat(date.strip()).isoformat()


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------
def refresh_data() -> None:
    from hrmodel.build import pa as pa_mod
    from hrmodel.ingest import schedule as sched_mod
    from hrmodel.ingest import statcast as sc
    from hrmodel.ingest import weather as wx_mod

    log.info("refresh: incremental statcast pull...")
    sc.update()
    season = config.current_season()
    log.info("refresh: rebuilding season %s schedule + PA table...", season)
    sched_mod.build_season(season, force=True)
    pa_mod.build_season(season, force=True)
    wx_mod.backfill([season])
    _score_new_bbe()
    log.info("refresh: rebuilding event caches...")
    pdy.batter_events(force=True)
    pdy.pitcher_game_events(force=True)
    # Phase 4 (2026-08-05): keep the promoted model's transaction/drag
    # inputs and the p_track2 shadow's AAA store current. Best-effort —
    # a Savant/StatsAPI outage must not kill the daily board (features
    # degrade to slightly stale as-of values, which stay leakage-safe).
    try:
        from hrmodel.ingest import transactions as tx_mod
        tx_mod.build_season(dt.date.today().year, force=True)
    except Exception as e:  # noqa: BLE001
        log.warning("refresh: transactions update skipped: %s", e)
    try:
        from hrmodel.ingest import drag as drag_mod
        drag_mod.build()
    except Exception as e:  # noqa: BLE001
        log.warning("refresh: drag update skipped: %s", e)
    try:
        from hrmodel.ingest import statcast_aaa as aaa_mod
        aaa_mod.backfill([season])
    except Exception as e:  # noqa: BLE001
        log.warning("refresh: AAA statcast update skipped: %s", e)
    # Zone surfaces are NOT rebuilt here (2026-08-02 ops fix: the
    # multi-hour surface rebuild landing inside the daily path made
    # --refresh take 2h40m). They refresh with `rebuild-zones` /
    # `retrain-production`; monthly-design surfaces on a weekly cadence.
    _warn_stale_zones()


ZONE_STALE_DAYS = 45


def _warn_stale_zones() -> None:
    from hrmodel.build import zonefit

    paths = [zonefit.ZONE_DIR / "batter_cells.parquet",
             zonefit.ZONE_DIR / "pitcher_cells.parquet",
             zonefit.ZONE_DIR / "batter_class_games.parquet"]
    missing = [p for p in paths if not p.exists()]
    if missing:
        log.warning("zone surfaces MISSING (%s) — run "
                    "`python -m hrmodel rebuild-zones`",
                    ", ".join(p.name for p in missing))
        return
    age = max((dt.datetime.now()
               - dt.datetime.fromtimestamp(p.stat().st_mtime)).days
              for p in paths)
    if age > ZONE_STALE_DAYS:
        log.warning("zone surfaces are %d days old (> %d) — run "
                    "`python -m hrmodel rebuild-zones` (or the weekly "
                    "retrain-production, which includes it)", age,
                    ZONE_STALE_DAYS)


def _score_new_bbe() -> None:
    """Score batted balls not yet in bbe_scores with the persisted xHR
    model and refresh the batter-game aggregates."""
    import lightgbm as lgb

    from hrmodel.build import xhr as xhr_mod

    scores_path = xhr_mod.XHR_DIR / "bbe_scores.parquet"
    if not scores_path.exists() or not xhr_mod.MODEL_PATH.exists():
        log.warning("xhr artifacts missing; run the full xhr build first")
        return
    old = pd.read_parquet(scores_path)
    bbe = xhr_mod._load_bbe([config.current_season()])
    new = bbe.merge(old[["game_pk", "at_bat_number"]].drop_duplicates(),
                    on=["game_pk", "at_bat_number"], how="left", indicator=True)
    new = new[new["_merge"] == "left_only"].drop(columns="_merge")
    if new.empty:
        log.info("refresh: no new BBE to score")
        return
    m = lgb.Booster(model_file=str(xhr_mod.MODEL_PATH))
    new["xhr"] = np.where(new["tracked"],
                          m.predict(new[xhr_mod.FEATURES]), np.nan)
    new = xhr_mod.impute_untracked(new)
    allbbe = pd.concat([old, new.drop(columns=["tracked"])], ignore_index=True)
    allbbe.to_parquet(scores_path, index=False)
    xhr_mod.aggregate_batter_game(allbbe).to_parquet(
        xhr_mod.XHR_DIR / "batter_game.parquet", index=False)
    log.info("refresh: scored %d new BBE", len(new))


# ---------------------------------------------------------------------------
# Today's games & lineups
# ---------------------------------------------------------------------------
def fetch_day(date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, posted_lineups) for the date, from the live schedule."""
    import statsapi

    data = statsapi.get("schedule", {
        "sportId": 1, "startDate": date, "endDate": date,
        "hydrate": "probablePitcher,lineups"})
    games, lineups = [], []
    for d in data.get("dates", []):
        for g in d.get("games", []):
            if g.get("gameType") not in ("R", "F", "D", "L", "W"):
                continue
            home, away = g["teams"]["home"], g["teams"]["away"]
            games.append({
                "game_pk": g["gamePk"],
                "season": int(g["season"]),
                "game_type": g.get("gameType"),
                "official_date": g.get("officialDate"),
                "game_datetime_utc": g.get("gameDate"),
                "abstract_status": g.get("status", {}).get("abstractGameState"),
                "status": g.get("status", {}).get("detailedState"),
                "home_team_id": home["team"]["id"], "home_team": home["team"]["name"],
                "away_team_id": away["team"]["id"], "away_team": away["team"]["name"],
                "venue_id": g.get("venue", {}).get("id"),
                "day_night": g.get("dayNight"),
                "doubleheader": g.get("doubleHeader"),
                "game_number": g.get("gameNumber"),
                "home_probable_id": (home.get("probablePitcher") or {}).get("id"),
                "home_probable_name": (home.get("probablePitcher") or {}).get("fullName"),
                "away_probable_id": (away.get("probablePitcher") or {}).get("id"),
                "away_probable_name": (away.get("probablePitcher") or {}).get("fullName"),
                "home_starter_id": None, "away_starter_id": None,
            })
            lu = g.get("lineups") or {}
            for side, key, team in (("home", "homePlayers", home), ("away", "awayPlayers", away)):
                for slot, p in enumerate(lu.get(key) or [], start=1):
                    lineups.append({
                        "game_pk": g["gamePk"], "side": side,
                        "team_id": team["team"]["id"],
                        "batter_id": p["id"], "batter_name": p.get("fullName"),
                        "lineup_slot": slot,
                        "position": p.get("primaryPosition", {}).get("abbreviation"),
                    })
    return _coerce_probable_ids(pd.DataFrame(games)), pd.DataFrame(lineups)


PROBABLE_ID_COLS = ("home_probable_id", "away_probable_id",
                    "home_starter_id", "away_starter_id")


def _coerce_probable_ids(games: pd.DataFrame) -> pd.DataFrame:
    """Nullable-Int64 id columns at the source: a night-before slate with
    unannounced probables built these from dicts of None -> object dtype,
    which crashed slate assembly's starter_id merge against int64
    pitcher hands (2026-08-03 bug). Empty/unknown -> pd.NA; the existing
    unknown-starter fallback handles NA downstream."""
    for c in PROBABLE_ID_COLS:
        if c in games.columns:
            games[c] = pd.to_numeric(games[c], errors="coerce").astype("Int64")
    return games


def project_lineups(games: pd.DataFrame, have: pd.DataFrame,
                    pit_hands: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Most-common lineup vs the starter's hand over the last 30 days for
    teams whose lineup is not posted."""
    hist_lu = slate_mod._all_lineups()
    hist_games = pdy.game_index()[["game_pk", "ts", "home_team_id",
                                   "away_team_id", "home_starter_id",
                                   "away_starter_id"]]
    hist = hist_lu.merge(hist_games, on="game_pk")
    hist = hist[(hist["ts"] < asof) & (hist["ts"] >= asof - pd.Timedelta(days=30))]
    opp_starter = np.where(hist["side"] == "home", hist["away_starter_id"],
                           hist["home_starter_id"])
    hist["opp_starter"] = opp_starter
    hist = hist.merge(pit_hands.rename(columns={"pitcher": "opp_starter"}),
                      on="opp_starter", how="left")
    hist["opp_hand"] = hist["throws"].fillna("R")

    posted = set(zip(have["game_pk"], have["side"])) if not have.empty else set()
    out = []
    for _, g in games.iterrows():
        for side in ("home", "away"):
            if (g["game_pk"], side) in posted:
                continue
            team_id = g[f"{side}_team_id"]
            opp_prob = g["away_probable_id" if side == "home" else "home_probable_id"]
            hand_row = pit_hands[pit_hands["pitcher"] == opp_prob]
            hand = hand_row["throws"].iloc[0] if len(hand_row) else "R"
            th = hist[(hist["team_id"] == team_id) & (hist["opp_hand"] == hand)]
            if th.empty:
                th = hist[hist["team_id"] == team_id]
            if th.empty:
                continue
            chosen: set[int] = set()
            for slot in range(1, 10):
                cands = (th[th["lineup_slot"] == slot]["batter_id"]
                         .value_counts())
                pick = next((b for b in cands.index if b not in chosen), None)
                if pick is None:
                    rest = th[~th["batter_id"].isin(chosen)]["batter_id"].value_counts()
                    pick = rest.index[0] if len(rest) else None
                if pick is None:
                    continue
                chosen.add(pick)
                name = th[th["batter_id"] == pick]["batter_name"].iloc[0]
                out.append({"game_pk": g["game_pk"], "side": side,
                            "team_id": team_id, "batter_id": pick,
                            "batter_name": name, "lineup_slot": slot,
                            "position": None, "lineup_projected": True})
    proj = pd.DataFrame(out)
    if not have.empty:
        have = have.copy()
        have["lineup_projected"] = False
    return pd.concat([have, proj], ignore_index=True)


# ---------------------------------------------------------------------------
# Forecast weather
# ---------------------------------------------------------------------------
def forecast_weather(games: pd.DataFrame) -> pd.DataFrame:
    parks = park_table().set_index("venue_id")
    rows = []
    g = games.copy()
    g["ts"] = pd.to_datetime(g["game_datetime_utc"], utc=True)
    for vid, grp in g.groupby("venue_id"):
        if vid not in parks.index:
            continue
        p = parks.loc[vid]
        try:
            wx = _fetch_hourly(FORECAST_URL, {
                "latitude": p["lat"], "longitude": p["lon"],
                "hourly": HOURLY_VARS, "wind_speed_unit": "ms",
                "timezone": "UTC", "forecast_days": 3})
        except Exception as e:  # noqa: BLE001 - fall through to climatology
            log.warning("forecast failed for venue %s: %s", vid, e)
            wx = pd.DataFrame()
        for _, game in grp.iterrows():
            row = {"game_pk": game["game_pk"]}
            if not wx.empty:
                i = (wx["time_utc"] - game["ts"]).abs().idxmin()
                h = wx.loc[i].to_dict()
                row.update({k: h.get(k) for k in
                            ("temp_c", "wind_speed", "wind_dir_from",
                             "humidity_pct", "pressure_hpa", "precip_mm")})
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame({"game_pk": games["game_pk"]})
    out = games[["game_pk", "venue_id"]].merge(out, on="game_pk", how="left")
    out = out.merge(park_table()[["venue_id", "cf_azimuth_deg", "roof_type"]],
                    on="venue_id", how="left")
    for c in ("temp_c", "wind_speed", "wind_dir_from", "humidity_pct",
              "pressure_hpa", "precip_mm"):
        if c not in out.columns:
            out[c] = np.nan
    out = _climatology_fill(out)
    out = derive_features(out)
    keep = ["game_pk", "temp_c", "humidity_pct", "pressure_hpa", "precip_mm",
            "wind_out_mps", "wind_cross_mps", "roof_likely_closed"]
    return out[keep]


def _climatology_fill(out: pd.DataFrame) -> pd.DataFrame:
    """Fill missing temp/humidity/pressure from the venue's historical
    archive means for this month; leave wind missing (-> NaN components)."""
    month = dt.date.today().month
    for i, row in out[out["temp_c"].isna()].iterrows():
        files = sorted((config.WEATHER_DIR / f"venue={int(row['venue_id'])}").glob("*.parquet")) \
            if pd.notna(row["venue_id"]) else []
        if not files:
            continue
        hist = pd.concat([pd.read_parquet(f) for f in files[-3:]])
        hist = hist[pd.to_datetime(hist["time_utc"]).dt.month == month]
        if hist.empty:
            continue
        for c in ("temp_c", "humidity_pct", "pressure_hpa"):
            out.loc[i, c] = hist[c].mean()
        out.loc[i, "precip_mm"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Market join (benchmark layer; never feeds features)
# ---------------------------------------------------------------------------
MARKET_COLS = ["market_implied", "market_edge", "market_best_price",
               "market_best_book", "market_n_books", "market_no_best_price",
               "market_no_best_book", "market_snapshot",
               "market_quarantined"]


def _fmt_prob(v) -> str:
    return "—" if pd.isna(v) else f"{v:.3f}"


def _fmt_move(pp) -> str:
    """Compact open→now arrow with signed pp change; '—' when either
    endpoint was never captured (blank, never imputed)."""
    if pd.isna(pp):
        return "—"
    arrow = "↑" if pp > 0.05 else "↓" if pp < -0.05 else "→"
    return f"{arrow}{pp:+.1f}"


def _join_open_now(feats_df: pd.DataFrame, date: str) -> pd.DataFrame:
    """Market-movement display columns (read-only vs the model): 'open' =
    the night-before captured snapshot where one exists, 'now' = the most
    recent snapshot (live/closing/morning via _join_market, else the open
    itself), move = open→now in pp — defined only when a post-open
    snapshot exists."""
    from hrmodel.market.daily_collect import open_path

    if open_path(date).exists():
        op = (pd.read_parquet(open_path(date),
                              columns=["game_pk", "batter_id", "implied_prob"])
              .rename(columns={"batter_id": "batter",
                               "implied_prob": "market_open"})
              .drop_duplicates(["game_pk", "batter"]))
        feats_df = feats_df.merge(op, on=["game_pk", "batter"], how="left")
    else:
        feats_df["market_open"] = np.nan
    feats_df["market_now"] = feats_df["market_implied"].fillna(
        feats_df["market_open"])
    feats_df["market_move_pp"] = ((feats_df["market_implied"]
                                   - feats_df["market_open"]) * 100).round(2)
    return feats_df


def _join_market(feats_df: pd.DataFrame, date: str) -> pd.DataFrame:
    from hrmodel.market.daily_collect import live_path
    from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH

    imp = None
    if live_path(date).exists():
        imp = pd.read_parquet(live_path(date))
    elif IMPLIED_PATH.exists():
        arch = pd.read_parquet(IMPLIED_PATH)
        arch = arch[arch["official_date"] == date]
        if not arch.empty:
            # prefer closing, fall back to morning per (game, batter)
            arch = (arch.sort_values("snapshot")   # closing < live < morning
                    .drop_duplicates(["game_pk", "batter_id"], keep="first"))
            imp = arch
    if imp is None or imp.empty:
        for c in MARKET_COLS:
            feats_df[c] = np.nan
        return feats_df

    for c in ("n_books_no", "no_best_price", "no_best_book"):
        if c not in imp.columns:
            imp[c] = np.nan
    m = imp.rename(columns={
        "batter_id": "batter", "implied_prob": "market_implied",
        "best_price": "market_best_price", "best_book": "market_best_book",
        "n_books": "market_n_books", "no_best_price": "market_no_best_price",
        "no_best_book": "market_no_best_book", "snapshot": "market_snapshot",
    })[["game_pk", "batter", "market_implied", "market_best_price",
        "market_best_book", "market_n_books", "market_no_best_price",
        "market_no_best_book", "market_snapshot"]]
    feats_df = feats_df.merge(m, on=["game_pk", "batter"], how="left")
    # Phase 5C Stage C0 plausibility quarantine: single-book unvalidated
    # quotes diverging extremely from the model band (placeholder board
    # stubs) are flagged and their implied/edge nulled — the quote's
    # price columns stay visible for transparency, but nothing downstream
    # (edge boards, market_now/move, p_hybrid) ever consumes them.
    from hrmodel.market.devig import quarantine_mask
    q = quarantine_mask(feats_df["market_implied"], feats_df["p_hr"],
                        feats_df["market_n_books"],
                        feats_df["market_no_best_price"].notna())
    feats_df["market_quarantined"] = q.astype(int)
    if q.any():
        for _, r in feats_df.loc[q].iterrows():
            log.warning("market row QUARANTINED: %s (game %s) implied "
                        "%.4f vs model %.4f, %s book(s), no No side",
                        r.get("batter_name", r["batter"]), r["game_pk"],
                        r["market_implied"], r["p_hr"],
                        int(r["market_n_books"]))
        feats_df.loc[q, ["market_implied"]] = np.nan
    # edge vs the DE-VIGGED CONSENSUS (median across books, devig.py) —
    # never vs best price; best_price/best_book stay separate execution
    # columns (the payout you can actually get, vig included)
    feats_df["market_edge"] = feats_df["p_hr"] - feats_df["market_implied"]
    return feats_df


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def _day_percentile(names: pd.Series, ps: pd.Series, date: str,
                    lookback_days: int = 30, min_boards: int = 10) -> list:
    """Today's p_hr as a percentile of the batter's own archived-board
    values over the trailing window (same-day boards excluded; cheap:
    reads only two columns per archive CSV)."""
    import re

    d0 = dt.date.fromisoformat(date)
    lo = d0 - dt.timedelta(days=lookback_days)
    prior: dict[str, list[float]] = {}
    for p in sorted((config.PREDICTIONS_DIR / "archive").glob("*.csv")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})T\d{4}$", p.stem)
        if not m:
            continue
        d = dt.date.fromisoformat(m.group(1))
        if not (lo <= d < d0):
            continue
        try:
            df = pd.read_csv(p, usecols=["batter_name", "p_hr"])
        except Exception:  # noqa: BLE001 - a bad archive never blocks a board
            continue
        for n, v in zip(df["batter_name"], df["p_hr"]):
            prior.setdefault(n, []).append(float(v))
    out = []
    for n, p_now in zip(names, ps):
        vals = prior.get(n, [])
        if len(vals) < min_boards:
            out.append(np.nan)
        else:
            out.append(round(100.0 * float(np.mean([v <= p_now for v in vals])), 1))
    return out


def _print_player_card(feats_df: pd.DataFrame, player: str, date: str,
                       subdir: str) -> None:
    """Single-player card (fuzzy name match) instead of the standard
    tables. Presentation only."""
    import difflib

    names = feats_df["batter_name"].fillna("").tolist()
    low = [n.lower() for n in names]
    q = player.strip().lower()
    if q in low:
        idx = low.index(q)
    else:
        sub = [i for i, n in enumerate(low) if q in n]
        if len(sub) == 1:
            idx = sub[0]
        else:
            close = difflib.get_close_matches(q, low, n=3, cutoff=0.6)
            cand = sub or [low.index(c) for c in close]
            if len(cand) == 1:
                idx = cand[0]
            elif cand:
                raise SystemExit(f"ambiguous --player '{player}': "
                                 + ", ".join(names[i] for i in cand[:5]))
            else:
                raise SystemExit(f"no batter matching '{player}' on the "
                                 f"{date} board")
    r = feats_df.iloc[idx]

    def f(v, spec=".4f"):
        return "—" if pd.isna(v) else format(v, spec)

    roof = " (roof likely closed)" if r.get("roof_likely_closed") else ""
    career = r.get("b_career_pa")
    callup = "  ** CALL-UP (career PA < 150) **" \
        if pd.notna(career) and career < 150 else ""
    lines = [
        f"\n===== {r['batter_name']} — {r['team']} vs {r['opponent']}, "
        f"{date} (model: {subdir}) ====={callup}",
        f"career       : {f(career, '.0f')} PA at prediction time",
        f"p_model      : {f(r['p_hr'])}   E[HR] {f(r.get('e_hr'))}   "
        f"(shadows: p_candidate "
        f"{f(r['p_candidate'])} | p_prev {f(r.get('p_prev'))} | p_track2 "
        f"{f(r.get('p_track2'))} | p_hybrid {f(r.get('p_hybrid'))})",
        f"board ranks  : hit-rate board #{f(r.get('rank_hit'), '.0f')} | "
        f"discovery board #{f(r.get('rank_disc'), '.0f')} | "
        f"hybrid board #{f(r.get('rank_hybrid'), '.0f')}",
        f"p_baseline   : {f(r['p_baseline'])}   vs_norm {f(r['vs_norm'], '+.2f')} pp"
        f"   day_pctile {f(r['day_pctile'], '.1f')}",
        f"lineup       : slot {f(r['lineup_slot'], '.0f')}"
        f"{' (projected)' if r.get('lineup_projected') else ' (posted)'}"
        f"   bats {r.get('b_side', '?')}",
        f"starter      : "
        f"{'UNKNOWN' if pd.isna(r.get('starter_name')) else r['starter_name']} "
        f"({r.get('starter_hand', '?')}HP"
        f"{', unconfirmed' if not r.get('starter_known') else ''})"
        f"   platoon_adv {int(r.get('platoon_adv', 0))}",
        f"park/weather : {r.get('park', '?')} | temp {f(r.get('temp_c'), '.0f')}C"
        f" | RH {f(r.get('humidity_pct'), '.0f')}%"
        f" | wind out {f(r.get('wind_out_mps'), '.1f')} cross "
        f"{f(r.get('wind_cross_mps'), '.1f')} m/s"
        f" | {f(r.get('pressure_hpa'), '.0f')} hPa{roof}",
        "top factors  : " + str(r.get("top_factors", "")),
    ]
    if pd.notna(r.get("market_implied")):
        lines.append(
            f"market       : implied {f(r['market_implied'])} | edge "
            f"{f(r['market_edge'], '+.4f')} | {f(r.get('market_n_books'), '.0f')} books"
            f" | best Yes {f(r.get('market_best_price'), '.0f')}"
            f" @{r.get('market_best_book', '?')} "
            f"(snapshot {r.get('market_snapshot', '?')})")
    else:
        lines.append("market       : no odds joined for this batter")
    lines.append(
        f"market move  : open {_fmt_prob(r.get('market_open'))} → now "
        f"{_fmt_prob(r.get('market_now'))} "
        f"({_fmt_move(r.get('market_move_pp'))})")
    print("\n".join(lines))


BLEND_LAMBDA_DEFAULT = 0.75
# λ=0.75 re-confirmed as the Discovery Board default by the Phase 5A λ
# study (pre-registered rule: largest λ with pooled top-10 hit-rate cost
# vs λ=0 <= 0.010; measured cost 0.0073 [0.0029, 0.0119] —
# data/reports/lambda_study.md). The MAX HIT-RATE board carries the
# pure-accuracy objective at λ=0 by construction.
BLEND_LAMBDA_P10_COST = 0.0073

# Display-only hurdle for the E[HR] column (Phase 5A): E[HR] =
# p_hr * (1 + E[extra HR | HR>=1]), the extra-HR term estimated
# league-level from the 2016-2026 regular-season slate (52,745 HR games)
# by batter power tercile (b_hr_per_pa_750), EB-shrunk k=500 toward the
# league mean 0.0702. No model change; the CSV ranking key stays p_hr.
HURDLE_TERCILE_EDGES = (0.02691, 0.03557)
HURDLE_EXTRA_BY_TERCILE = (0.04657, 0.05810, 0.08912)


def predict_date(date: str, refresh: bool = False,
                 model_subdir: str | None = None,
                 min_prob: float = 0.08, player: str | None = None,
                 radar_baseline_pctile: float = 40.0,
                 lambda_: float = BLEND_LAMBDA_DEFAULT) -> Path:
    date = resolve_date(date)
    if refresh:
        refresh_data()
    games, posted = fetch_day(date)
    if games.empty:
        raise SystemExit(f"no MLB games on {date}")
    games["ts"] = pd.to_datetime(games["game_datetime_utc"], utc=True)
    log.info("%s: %d games, %d posted lineup rows", date, len(games), len(posted))

    ctx = {
        "batter_events": pdy.batter_events(),
        "hands": pdy.player_hands(),
        "expected_pa": slate_mod.build_expected_pa_table(),
        "relief_events": slate_mod.team_relief_events(),
        "xhr_batter_game": None,
    }
    bat_hands, pit_hands = ctx["hands"]
    asof = pd.to_datetime(games["ts"].min())
    lineups = project_lineups(games, posted, pit_hands, asof)
    if lineups.empty:
        raise SystemExit("no lineups available or projectable")
    flags = lineups[["game_pk", "batter_id", "lineup_projected"]].rename(
        columns={"batter_id": "batter"})

    feats_df = slate_mod.assemble(
        lineups.drop(columns=["lineup_projected"]), games, ctx,
        weather_fn=lambda g: forecast_weather(g))
    feats_df = feats_df.merge(flags, on=["game_pk", "batter"], how="left")

    # Phase 4 promoted features (T/G/P2, 2026-08-05): computed live and
    # strictly as-of from the raw stores (transactions, drag, schedule
    # venue sequence, per-pitch arm angles). Best-effort: on failure the
    # 11 columns stay NaN (LightGBM's native missing path) and the board
    # still ships — with a loud warning, since production now trains on
    # them.
    try:
        from hrmodel.build.phase4_track1 import (
            compute_for_slate as _t1_compute,
            live_streams as _t1_streams,
        )
        t1 = _t1_compute(feats_df,
                         **_t1_streams(feats_df["batter"].astype(int)
                                       .tolist()))
        feats_df = feats_df.merge(t1, on=["batter", "game_pk"],
                                  how="left", validate="one_to_one")
    except Exception as e:  # noqa: BLE001
        log.warning("track1 live features FAILED (%s) — T/G/P2 features "
                    "degrade to NaN for this board", e)

    # Phase 5C group S (opportunity decomposition): computed live from
    # the C1/C2 serving artifacts through the same construction
    # functions the builders use (train/serve parity). Best-effort:
    # production does not train on these yet; failures degrade to NaN.
    try:
        from hrmodel.research.group_s import GROUP_S, compute_live
        gs = compute_live(feats_df, date, games)
        feats_df = feats_df.merge(gs, on=["batter", "game_pk"],
                                  how="left", validate="one_to_one")
        log.info("group S live: %d/%d rows with starter exposure",
                 int(feats_df["sx_starter_share"].notna().sum()),
                 len(feats_df))
    except Exception as e:  # noqa: BLE001
        for c in ("pa_e", "pa_var", "pa_p_ge5", "sx_p_pass1",
                  "sx_p_pass2", "sx_p_pass3", "sx_p_pass4", "sx_p_pass5",
                  "sx_starter_share"):
            if c not in feats_df.columns:
                feats_df[c] = np.nan
        log.warning("group S live computation FAILED (%s) — S columns "
                    "degrade to NaN for this board", e)

    # integrity gate (Phase 5A): the board grain is (batter, game_pk) —
    # a duplicate here would double-count a batter across a doubleheader
    # or a rescheduled game and silently corrupt every downstream table
    slate_mod.assert_batter_game_unique(feats_df, f"predict_date({date})")

    if model_subdir:
        subdir = model_subdir
    else:
        subdir = next((s for s in ("production", "live", "best")
                       if (config.MODELS_DIR / "hr_model" / s / "model.txt").exists()),
                      "best")
    from hrmodel.model.train import load_model
    model, iso, feat_cols, meta = load_model(subdir)
    for c in feat_cols:
        if c not in feats_df.columns:
            feats_df[c] = np.nan
    X = feats_df[feat_cols]
    raw = model.predict(X)
    feats_df["p_hr"] = iso.predict(raw)

    # Shadow column (Phase 1 decision, SHELVED candidate): score the
    # research ensemble candidate alongside production so a live daily
    # comparison accumulates automatically. Never used for ranking or
    # market edges; failures degrade to NaN without breaking the CLI.
    feats_df["p_candidate"] = np.nan
    try:
        from hrmodel.research.final_eval import candidate_predict
        _, p_shadow = candidate_predict(feats_df)
        feats_df["p_candidate"] = p_shadow
    except Exception as e:  # noqa: BLE001 - shadow is best-effort
        log.warning("candidate shadow scoring skipped: %s", e)

    # p_prev shadow (Phase 4 promotion, 2026-08-05): the immediately
    # prior production artifact, preserved at production_prev/ by the
    # retrain. Comparison column only.
    feats_df["p_prev"] = np.nan
    try:
        prev_dir = config.MODELS_DIR / "hr_model" / "production_prev"
        if (prev_dir / "model.txt").exists():
            pm_prev, pi_prev, pf_prev, _ = load_model("production_prev")
            for c in pf_prev:
                if c not in feats_df.columns:
                    feats_df[c] = np.nan
            feats_df["p_prev"] = pi_prev.predict(
                pm_prev.predict(feats_df[pf_prev]))
    except Exception as e:  # noqa: BLE001
        log.warning("p_prev shadow scoring skipped: %s", e)

    # p_track2 shadow (Phase 4 Part 2, 2026-08-05): frozen +A3+W2 model
    # (<=2025 vintage), A3/W2 features computed live. Never used for
    # ranking, sleepers, or market edges; postmortem grades it daily
    # (rookie slice is the live question). >= 3 weeks of graded days
    # before any promotion discussion.
    feats_df["p_track2"] = np.nan
    feats_df["career_bbe"] = np.nan
    try:
        from hrmodel.model.p_track2 import track2_predict
        p_t2, career_bbe = track2_predict(feats_df)
        feats_df["p_track2"] = p_t2
        feats_df["career_bbe"] = career_bbe
    except Exception as e:  # noqa: BLE001
        log.warning("p_track2 shadow scoring skipped: %s", e)

    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    order = np.argsort(-np.abs(contrib), axis=1)[:, :5]
    names = np.array(feat_cols)
    feats_df["top_factors"] = [
        "; ".join(f"{names[j]}={contrib[i, j]:+.3f}" for j in order[i])
        for i in range(len(feats_df))
    ]
    feats_df["reason"] = [
        "; ".join(f"{names[j]}={contrib[i, j]:+.3f}" for j in order[i, :3])
        for i in range(len(feats_df))
    ]

    # sleeper/value ranking: model lift over baseline (c) from evaluate.py —
    # shrunk trailing-750-PA HR/PA aggregated over expected PA. Fallbacks
    # mirror evaluate.py's train-year constants (league HR rate ~0.116,
    # mean PA/game ~4.3) for the rare rows missing the as-of features.
    hr_pa = feats_df["b_hr_per_pa_750"].fillna(0.116 / 4.2).to_numpy()
    epa = feats_df["expected_pa"].fillna(4.3).to_numpy()
    feats_df["p_baseline"] = 1 - (1 - hr_pa) ** epa
    pm = np.clip(feats_df["p_hr"].to_numpy(), 0.005, 0.6)
    pb = np.clip(feats_df["p_baseline"].to_numpy(), 0.005, 0.6)
    feats_df["lift"] = np.log(pm / (1 - pm)) - np.log(pb / (1 - pb))
    eligible = feats_df["p_hr"] >= min_prob
    feats_df["sleeper_rank"] = feats_df.loc[eligible, "lift"].rank(
        ascending=False, method="first")
    # blended discovery-board sort key (2026-08-04): probability + elevation
    feats_df["score"] = np.log(pm / (1 - pm)) + lambda_ * feats_df["lift"]

    # E[HR] display column (Phase 5A hurdle, constants documented above)
    power = feats_df["b_hr_per_pa_750"]
    terc = np.digitize(power.fillna(power.median()).to_numpy(),
                       HURDLE_TERCILE_EDGES)
    feats_df["e_hr"] = feats_df["p_hr"] * (
        1 + np.asarray(HURDLE_EXTRA_BY_TERCILE)[terc])
    # both board ranks travel in the CSV so archives and the postmortem
    # grade each board exactly as it stood (Board 1 = rank_hit <= 25,
    # Board 2 = rank_disc <= 25)
    feats_df["rank_hit"] = feats_df["p_hr"].rank(
        ascending=False, method="first").astype(int)
    feats_df["rank_disc"] = feats_df["score"].rank(
        ascending=False, method="first").astype(int)

    # market join (evaluation/benchmark layer only — the model is
    # market-blind): live snapshot from the daily collector if present,
    # else the historical archive (closing, else morning) for past dates
    feats_df = _join_market(feats_df, date)
    feats_df = _join_open_now(feats_df, date)

    # p_hybrid shadow (Phase 5B, deployment gate PASSED 2026-08-05:
    # data/reports/hybrid_eval.md) — Board 5 display + postmortem
    # grading ONLY; it inherits market opinion by construction.
    # EXCLUSIONS ENFORCED HERE IN CODE: every independent-model surface
    # (market-edge tables, sleeper/radar lift, discovery score, board
    # ranks — and the postmortem's drift grading, which reads p_hr)
    # is computed ABOVE this point, before p_hybrid exists on the
    # frame; the asserts make the ordering load-bearing.
    for _c in ("market_edge", "lift", "score", "sleeper_rank",
               "rank_hit", "rank_disc"):
        assert _c in feats_df.columns, \
            f"independent column {_c} must be computed before p_hybrid"
    assert "p_hybrid" not in feats_df.columns
    feats_df["p_hybrid"] = np.nan
    try:
        from hrmodel.model.hybrid import HYBRID_DIR, hybrid_predict
        if (HYBRID_DIR / "model.txt").exists():
            p_hyb, n_hyb = hybrid_predict(feats_df, date, games)
            feats_df["p_hybrid"] = p_hyb
            log.info("p_hybrid: %d/%d rows scored (snapshot joined)",
                     n_hyb, len(feats_df))
    except Exception as e:  # noqa: BLE001 - shadow is best-effort
        log.warning("p_hybrid shadow scoring skipped: %s", e)
    feats_df["rank_hybrid"] = feats_df["p_hybrid"].rank(
        ascending=False, method="first")

    # starter name lookup for output
    import statsapi
    starter_ids = feats_df["starter_id"].dropna().astype(int).unique().tolist()
    id2name = {}
    if starter_ids:
        try:
            people = statsapi.get("people", {"personIds": ",".join(map(str, starter_ids))})
            id2name = {p["id"]: p["fullName"] for p in people.get("people", [])}
        except Exception:  # noqa: BLE001
            pass
    feats_df["starter_name"] = feats_df["starter_id"].map(
        lambda x: id2name.get(int(x)) if pd.notna(x) else None)
    parks = park_table()[["venue_id", "name"]].rename(columns={"name": "park"})
    feats_df = feats_df.merge(parks, on="venue_id", how="left")

    # presentation columns (2026-08-03): model-vs-own-norm in pp, and
    # today's p as a percentile of the batter's trailing-30d archived
    # boards (>= 10 prior boards, else blank)
    feats_df["vs_norm"] = ((feats_df["p_hr"] - feats_df["p_baseline"])
                           * 100).round(2)
    feats_df["day_pctile"] = _day_percentile(feats_df["batter_name"],
                                             feats_df["p_hr"], date)

    out_cols = ["batter_name", "team", "opponent", "starter_name", "park",
                "p_hr", "e_hr", "rank_hit", "rank_disc",
                "p_candidate", "p_prev", "p_track2", "career_bbe",
                "p_hybrid", "rank_hybrid",
                "p_baseline", "vs_norm",
                "day_pctile", "lift", "score",
                "sleeper_rank"] + MARKET_COLS + [
                "market_open", "market_now", "market_move_pp",
                "lineup_slot", "b_side", "starter_hand", "platoon_adv",
                "lineup_projected", "starter_known", "top_factors"]
    result = (feats_df[out_cols + ["reason", "b_career_pa"]]
              .sort_values("p_hr", ascending=False).reset_index(drop=True))
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.PREDICTIONS_DIR / f"{date}.csv"
    result[out_cols].to_csv(out_path, index=False)
    # every run also lands a timestamped archive copy so re-runs never
    # destroy a prior board (2026-08-02 ops fix)
    archive_dir = config.PREDICTIONS_DIR / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%H%M")
    archive_path = archive_dir / f"{date}T{stamp}.csv"
    result[out_cols].to_csv(archive_path, index=False)
    log.info("archived run copy: %s", archive_path)

    if player:
        _print_player_card(feats_df, player, date, subdir)
        print(f"\nwrote {out_path} ({len(result)} batters)")
        return out_path

    # CALL-UP tag: career PA at prediction time < 150 (display-only)
    result["tag"] = np.where(
        pd.to_numeric(result["b_career_pa"], errors="coerce") < 150,
        "CALL-UP", "")

    # open/now market-movement display strings ('—' = never captured)
    result["open"] = result["market_open"].map(_fmt_prob)
    result["now"] = result["market_now"].map(_fmt_prob)
    result["move"] = result["market_move_pp"].map(_fmt_move)

    # 1) MAX HIT-RATE BOARD first (Phase 5A) — pure calibrated p_hr,
    # the accuracy objective; E[HR] is the display-only hurdle
    # expectation (multi-HR games priced by power tercile)
    b1 = result.nlargest(25, "p_hr")[
        ["batter_name", "tag", "team", "opponent", "starter_name",
         "p_hr", "e_hr", "vs_norm", "day_pctile", "open", "now", "move",
         "market_implied", "market_edge", "market_n_books",
         "lineup_projected", "top_factors"]].copy()
    for c, r in (("p_hr", 4), ("e_hr", 4), ("market_implied", 4),
                 ("market_edge", 4)):
        b1[c] = b1[c].round(r)
    b1["why"] = b1.pop("top_factors").map(
        lambda s: "; ".join(str(s).split("; ")[:2]))
    print(f"\n=== 1) MAX HIT-RATE BOARD for {date} — top 25 by pure "
          f"calibrated p_hr (model: {subdir}); E[HR] = hurdle-adjusted "
          f"expected homers ===\n")
    print(b1.reset_index(drop=True).to_string(index=True))

    # 2) DISCOVERY BOARD — blended sort key score = logit(p) + λ·lift
    # (probability + elevation over the batter's own norm); mechanics
    # unchanged from the 2026-08-04 main board, λ default re-confirmed
    # by the Phase 5A study
    main = result.nlargest(25, "score")[
        ["batter_name", "tag", "team", "opponent", "starter_name",
         "score", "p_hr", "vs_norm", "day_pctile", "open", "now", "move",
         "market_implied", "market_edge", "market_n_books",
         "lineup_projected", "top_factors"]].copy()
    for c, r in (("score", 3), ("p_hr", 4), ("market_implied", 4),
                 ("market_edge", 4)):
        main[c] = main[c].round(r)
    main["why"] = main.pop("top_factors").map(
        lambda s: "; ".join(str(s).split("; ")[:2]))
    print(f"\n=== 2) DISCOVERY BOARD (blended) for {date} — "
          f"score = logit(p_model) + {lambda_:g}·lift; measured top-10 "
          f"hit-rate cost vs Board 1 at λ=0.75: ~{BLEND_LAMBDA_P10_COST:.3f} "
          f"(lambda_study.md) ===\n")
    print(main.reset_index(drop=True).to_string(index=True))

    # 3) UNDER-THE-RADAR third (unchanged rules): genuinely non-obvious
    # baselines (<= the slate's radar_baseline_pctile of p_baseline)
    # meaningfully elevated in RATIO terms, with the --min-prob absolute
    # floor so junk can't qualify
    show_cols = ["batter_name", "tag", "team", "starter_name", "p_hr",
                 "p_baseline", "vs_norm", "open", "now", "move", "lift",
                 "reason"]
    base_cut = float(result["p_baseline"].quantile(radar_baseline_pctile
                                                   / 100.0))
    radar_mask = ((result["p_baseline"] <= base_cut)
                  & (result["p_hr"] >= np.maximum(
                      min_prob, 1.5 * result["p_baseline"])))
    radar_all = result[radar_mask].sort_values("lift", ascending=False)
    radar = radar_all.head(10)[show_cols].copy()
    for c in ("p_hr", "p_baseline", "lift"):
        radar[c] = radar[c].round(4)
    print(f"\n=== 3) UNDER-THE-RADAR (radar) — baseline <= slate p"
          f"{radar_baseline_pctile:.0f} ({base_cut:.4f}), p_model >= "
          f"max({min_prob}, 1.5x baseline), lift-ranked ===\n")
    print(f"n qualifying today: {len(radar_all)}")
    if len(radar):
        print(radar.to_string(index=False))
        med_radar = float(radar_all.head(10)["p_hr"].median())
        med_top10 = float(result.head(10)["p_hr"].median())
        print(f"[median p_model: radar {med_radar:.4f} vs top-10 "
              f"{med_top10:.4f} — the probability cost of non-obviousness]")

    # market edge tables — benchmark layer, separate from the model-only
    # tables above; the model never sees market data
    mk = result.dropna(subset=["market_edge"])
    if mk.empty:
        print("\n[market] no odds joined for this date "
              "(run `python -m hrmodel collect-odds` first for live edges)")
    else:
        snap = mk["market_snapshot"].mode().iat[0]
        print(f"\n=== 4) MARKET COMPARISON (snapshot: {snap}; "
              f"{len(mk)} rows joined; model is market-blind) ===")
        up = mk.nlargest(10, "market_edge")[
            ["batter_name", "tag", "team", "p_hr", "market_implied",
             "market_edge", "market_n_books", "market_best_price",
             "market_best_book"]].copy()
        print("\nTop 10 edges vs de-vigged consensus (model ABOVE market — "
              "value on Yes; best price/book = execution only):\n")
        print(up.round(4).to_string(index=False))
        down = mk.nsmallest(10, "market_edge")[
            ["batter_name", "tag", "team", "p_hr", "market_implied",
             "market_edge", "market_n_books", "market_no_best_price",
             "market_no_best_book"]].copy()
        print("\nTop 10 market-overpriced (model BELOW market — fade side, "
              "best No price shown):\n")
        print(down.round(4).to_string(index=False))

    # open→now movement lists (need both an open capture and a later
    # snapshot; purely descriptive, model stays market-blind)
    ov = result.dropna(subset=["market_open", "market_implied"]).copy()
    if ov.empty:
        print("\n[open→now] lists unavailable: no open snapshot joined for "
              "this date (run `collect-odds --for tomorrow` the night "
              "before, then any later snapshot)")
    else:
        ov["gap_shrink_pp"] = (((ov["p_hr"] - ov["market_open"]).abs()
                                - (ov["p_hr"] - ov["market_implied"]).abs())
                               * 100).round(2)
        ov["gap_now_pp"] = ((ov["p_hr"] - ov["market_implied"]) * 100).round(2)
        cols = ["batter_name", "tag", "team", "p_hr", "open", "now", "move",
                "market_n_books"]
        toward = ov[ov["gap_shrink_pp"] > 0].nlargest(8, "gap_shrink_pp")
        print(f"\nMarket moving toward model ({len(ov)} rows with open+now; "
              f"largest open→now moves shrinking the model-market gap):\n")
        print(toward[cols + ["gap_shrink_pp"]].round(4).to_string(index=False)
              if len(toward) else "(none)")
        standing = ov[(ov["gap_now_pp"].abs() >= 3.0)
                      & (ov["market_move_pp"].abs() < 1.0)]
        standing = standing.reindex(
            standing["gap_now_pp"].abs().sort_values(ascending=False).index
        ).head(8)
        print("\nStanding disagreements (|model - now| >= 3pp, "
              "|open→now| < 1pp):\n")
        print(standing[cols + ["gap_now_pp"]].round(4).to_string(index=False)
              if len(standing) else "(none)")

    # 5) MAX ACCURACY (MARKET-HYBRID) board — Phase 5B shadow display.
    # This board INHERITS MARKET OPINION by construction (the hybrid is
    # anchored on the de-vigged consensus); it never appears in, or
    # influences, the market-edge tables, drift grading, or
    # sleeper/radar logic — those measure the independent model by
    # definition (exclusion asserted above, before p_hybrid exists).
    hyb = result.dropna(subset=["p_hybrid"])
    print(f"\n=== 5) MAX ACCURACY BOARD (MARKET-HYBRID) for {date} — "
          f"top 25 by p_hybrid; INHERITS MARKET OPINION (consensus-"
          f"anchored residual model) ===")
    print(f"[coverage: {len(hyb)}/{len(result)} rows with a joined "
          f"snapshot; rows without one show '—' and cannot make this "
          f"board]\n")
    if hyb.empty:
        print("[no market snapshot joined for this date — p_hybrid "
              "unavailable; run `python -m hrmodel collect-odds` first]")
    else:
        b5 = hyb.nlargest(25, "p_hybrid")[
            ["batter_name", "tag", "team", "opponent", "starter_name",
             "p_hybrid", "p_hr", "market_implied",
             "lineup_projected"]].copy()
        for c in ("p_hybrid", "p_hr", "market_implied"):
            b5[c] = b5[c].round(4)
        print(b5.reset_index(drop=True).to_string(index=True))

    print(f"\nwrote {out_path} ({len(result)} batters)")
    return out_path


def require_predict_data() -> None:
    """CLI-entry guard (fresh clone): predict needs the built feature store
    and a model artifact. Not called by predict_date itself (watch/tests)."""
    config.require_data(
        "predict", config.INTERIM_DIR / "pa", config.FEATURES_DIR / "slate",
        any_of=tuple(config.MODELS_DIR / "hr_model" / s / "model.txt"
                     for s in ("production", "live", "best")),
        hint="Rebuild with ingest -> build -> retrain-production first.")


@app.command()
def main(
    date: str = typer.Option(None, "--date", help="YYYY-MM-DD (default today)"),
    refresh: bool = typer.Option(False, "--refresh"),
    model_subdir: str = typer.Option(None, "--model", help="production | best | ablation_alpha1 | live"),
    min_prob: float = typer.Option(0.08, "--min-prob",
                                   help="p_hr floor for the sleeper ranking"),
    player: str = typer.Option(None, "--player",
                               help="print a single-player card (fuzzy "
                                    "name match) instead of the tables"),
    radar_baseline_pctile: float = typer.Option(
        40.0, "--radar-baseline-pctile",
        help="baseline percentile cap for the under-the-radar table"),
    lambda_: float = typer.Option(
        BLEND_LAMBDA_DEFAULT, "--lambda",
        help="main-board blend weight: score = logit(p_model) + λ·lift"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    require_predict_data()
    predict_date(date or dt.date.today().isoformat(), refresh=refresh,
                 model_subdir=model_subdir, min_prob=min_prob, player=player,
                 radar_baseline_pctile=radar_baseline_pctile,
                 lambda_=lambda_)


if __name__ == "__main__":
    app()
