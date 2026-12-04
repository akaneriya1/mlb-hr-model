"""Phase 4 Track 1 side-tables — groups T (transactions recency),
G (age), P2 (probes bundle). One parquet per season at
``data/features/research/phase4/track1/season=YYYY.parquet``, keyed
(batter, game_pk), joined onto the slate in study code only. Nothing
upstream of the feature store is touched.

Group T (backtestable 2016+; transactions data begins 2016-01-01):
- ``t_days_since_callup``: days from the batter's most recent MLB
  recall/select (transaction date <= official_date — roster moves are
  announced before first pitch, so a same-day debut reads 0) to the
  game date, capped at 60; NaN if no call-up on record.
- ``t_days_since_il_return``: same for IL activations, capped 30.
- ``t_is_debut_window``: career MLB PA (strictly before first pitch)
  < 150 AND an UNCAPPED call-up within 14 days.
- ``t_callup_x_careerpa``: max(0, (60 - days)/60) * log1p(career PA)
  (0 when no call-up on record — recency-scaled experience).

Group G:
- ``g_batter_age`` = (official_date - birth_date)/365.25 and
  ``g_batter_age_sq`` = age^2 (birthdates cache refreshed for new ids).

Group P2 (one bundle):
- ``p2t_opp_east_flag`` / ``p2t_opp_tz_shift_h``: the PITCHING (batter's
  opponent) team's timezone change vs its previous game venue (hours,
  positive = eastward); NaN for the team's first game of a season.
- ``p2t_opp_days_since_travel``: days since the pitching team's last
  game at a DIFFERENT venue, capped 10; NaN before any venue change.
- ``p2t_drag_cd``: trailing-to-date season mean of the league daily
  drag coefficient, strictly before official_date; the first game
  date(s) of a season fall back to the previous season's full mean
  (strictly historical either way).
- ``p2t_starter_arm_angle``: opposing starter's trailing-365-day mean
  release arm angle strictly before first pitch (raw statcast
  ``arm_angle``, ~100% populated 2022+, 59% in 2020, absent before —
  rows with no measured pitches in the window are NaN).
"""

from __future__ import annotations

import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.research.phase2_features import birthdates
from hrmodel.build.slate import slate_path
from hrmodel.ingest.parks import park_table
from hrmodel.ingest.transactions import load_all as load_transactions

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

TRACK1_DIR = config.FEATURES_DIR / "research" / "phase4" / "track1"
DRAG_PATH = config.RAW_DIR / "drag" / "drag_daily.parquet"

T_COLS = ["t_days_since_callup", "t_days_since_il_return",
          "t_is_debut_window", "t_callup_x_careerpa"]
G_COLS = ["g_batter_age", "g_batter_age_sq"]
P2_COLS = ["p2t_opp_east_flag", "p2t_opp_tz_shift_h",
           "p2t_opp_days_since_travel", "p2t_drag_cd",
           "p2t_starter_arm_angle"]
FEATURE_COLS = T_COLS + G_COLS + P2_COLS

CALLUP_CAP = 60
IL_CAP = 30
DEBUT_PA = 150
DEBUT_DAYS = 14
TRAVEL_CAP = 10


def track1_path(season: int) -> Path:
    return TRACK1_DIR / f"season={season}.parquet"


# ---------------------------------------------------------------------------
# Shared as-of lookups
# ---------------------------------------------------------------------------
def _career_pa_asof(slate: pd.DataFrame) -> np.ndarray:
    """Career MLB PA strictly before each slate row's first pitch."""
    ev = pd.read_parquet(config.FEATURES_DIR / "events" /
                         "batter_events.parquet", columns=["batter", "ts"])
    ev = ev.sort_values(["batter", "ts"], kind="mergesort")
    ev["_career"] = ev.groupby("batter").cumcount() + 1
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)
    q = slate[["batter", "ts"]].copy()
    q["ts"] = pd.to_datetime(q["ts"], utc=True)
    q["batter"] = q["batter"].astype(np.int64)
    q["_qorder"] = np.arange(len(q))
    m = pd.merge_asof(
        q.sort_values("ts", kind="mergesort"),
        ev.rename(columns={"ts": "ts"}).sort_values("ts", kind="mergesort"),
        on="ts", by="batter", allow_exact_matches=False,
    ).sort_values("_qorder")
    return m["_career"].fillna(0).to_numpy(np.int64)


def _days_since_move(slate: pd.DataFrame, tx: pd.DataFrame,
                     moves: tuple[str, ...]) -> np.ndarray:
    """Days since the batter's most recent transaction of the given moves,
    with transaction date <= official_date. NaN if none on record."""
    t = tx[tx["move"].isin(moves)][["player_id", "date"]].copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t.rename(columns={"player_id": "batter", "date": "_txdate"})
    t["batter"] = t["batter"].astype(np.int64)
    t = t.sort_values("_txdate", kind="mergesort")
    q = slate[["batter"]].copy()
    q["batter"] = q["batter"].astype(np.int64)
    q["_gdate"] = pd.to_datetime(slate["official_date"])
    q["_qorder"] = np.arange(len(q))
    m = pd.merge_asof(
        q.sort_values("_gdate", kind="mergesort"), t,
        left_on="_gdate", right_on="_txdate", by="batter",
        allow_exact_matches=True,
    ).sort_values("_qorder")
    return (m["_gdate"] - m["_txdate"]).dt.days.to_numpy(np.float64)


# ---------------------------------------------------------------------------
# Group P2 pieces
# ---------------------------------------------------------------------------
def _tz_offset_hours(tz_name: str, when: pd.Timestamp) -> float:
    return ZoneInfo(tz_name).utcoffset(when.to_pydatetime()).total_seconds() / 3600.0


def _team_travel_table() -> pd.DataFrame:
    """Per (team, game_pk): tz shift vs previous game venue + days since
    last venue change. Both teams of every scheduled game are covered."""
    frames = []
    for d in sorted(config.SCHEDULE_DIR.glob("season=*/games.parquet")):
        frames.append(pd.read_parquet(d, columns=[
            "game_pk", "season", "official_date", "venue_id",
            "home_team_id", "away_team_id", "abstract_status"]))
    g = pd.concat(frames, ignore_index=True).drop_duplicates("game_pk")
    parks = park_table()[["venue_id", "tz"]]
    g = g.merge(parks, on="venue_id", how="left")
    # tz offsets vary by DST; noon local on the game date is representative
    tz_cache: dict[tuple[str, str], float] = {}

    def off(tz: str | None, date: str) -> float:
        if not isinstance(tz, str):
            return np.nan
        key = (tz, date)
        if key not in tz_cache:
            tz_cache[key] = _tz_offset_hours(
                tz, pd.Timestamp(f"{date} 12:00"))
        return tz_cache[key]

    g["_off"] = [off(t, d) for t, d in zip(g["tz"], g["official_date"])]
    rows = []
    for side in ("home_team_id", "away_team_id"):
        part = g[["game_pk", "season", "official_date", "venue_id",
                  "_off"]].copy()
        part["team_id"] = g[side]
        rows.append(part)
    t = pd.concat(rows, ignore_index=True)
    t["official_date"] = pd.to_datetime(t["official_date"])
    t = t.sort_values(["team_id", "official_date", "game_pk"],
                      kind="mergesort").reset_index(drop=True)
    grp = t.groupby(["team_id", "season"], sort=False)
    t["_prev_off"] = grp["_off"].shift(1)
    t["_prev_venue"] = grp["venue_id"].shift(1)
    t["tz_shift_h"] = t["_off"] - t["_prev_off"]
    # date of the most recent game at a different venue than the current one
    t["_moved"] = t["venue_id"] != t["_prev_venue"]
    t["_arrival"] = t["official_date"].where(t["_moved"])
    t["_arrival"] = grp["_arrival"].ffill()
    # carry the shift measured AT arrival for the whole stay at this venue
    t["_shift_at_arrival"] = pd.Series(
        t["tz_shift_h"].where(t["_moved"]), index=t.index)
    t["_shift_at_arrival"] = grp["_shift_at_arrival"].ffill()
    t["days_since_travel"] = (
        (t["official_date"] - t["_arrival"]).dt.days.clip(upper=TRAVEL_CAP))
    return t[["team_id", "game_pk", "tz_shift_h", "_shift_at_arrival",
              "days_since_travel"]]


def _arm_angle_per_game() -> pd.DataFrame:
    """Per (pitcher, game): sum/count of measured arm angles, stamped with
    the game's first pitch. Built once over all raw statcast days."""
    import duckdb

    from hrmodel.build.player_day import game_index
    paths = sorted(str(p) for p in
                   config.STATCAST_DIR.glob("season=*/date=*.parquet"))
    con = duckdb.connect()
    per_game = con.execute(
        f"""
        SELECT pitcher, game_pk,
               SUM(arm_angle) AS arm_sum,
               COUNT(arm_angle) AS arm_n
        FROM read_parquet({paths}, union_by_name=true)
        WHERE arm_angle IS NOT NULL
        GROUP BY pitcher, game_pk
        """
    ).df()
    games = game_index()[["game_pk", "ts"]]
    per_game = per_game.merge(games, on="game_pk", how="inner")
    per_game["ts"] = pd.to_datetime(per_game["ts"], utc=True)
    return per_game


def _starter_arm_angle(slate: pd.DataFrame,
                       per_game: pd.DataFrame) -> np.ndarray:
    """Opposing starter's trailing-365d mean arm angle strictly before ts."""
    from hrmodel.build.asof import asof_day_window
    q = slate[["starter_id", "ts"]].copy()
    q["ts"] = pd.to_datetime(q["ts"], utc=True)
    q = q.rename(columns={"starter_id": "pitcher"})
    # starter_id can be nullable/float (unknown starters); align dtypes
    q["pitcher"] = pd.to_numeric(q["pitcher"], errors="coerce").astype(float)
    pg = per_game.copy()
    pg["pitcher"] = pg["pitcher"].astype(float)
    out = asof_day_window(pg, q, "pitcher", ["arm_sum", "arm_n"],
                          365, "aa_")
    n = out["aa_arm_n_365d"].to_numpy(np.float64)
    s = out["aa_arm_sum_365d"].to_numpy(np.float64)
    return np.where(n > 0, s / np.where(n > 0, n, 1.0), np.nan)


def _load_drag() -> pd.DataFrame:
    d = pd.read_parquet(DRAG_PATH)
    d["_date"] = pd.to_datetime(d["game_date"])
    d["_season"] = d["year"]
    return d.sort_values("_date").reset_index(drop=True)


def _drag_asof(slate: pd.DataFrame, d: pd.DataFrame) -> np.ndarray:
    """Trailing within-season mean of mean_cd strictly before each game
    date; opening days fall back to previous season's full mean."""
    season_full = d.groupby("_season")["mean_cd"].mean()
    out = np.full(len(slate), np.nan)
    dates = pd.to_datetime(slate["official_date"]).to_numpy()
    seasons = slate["season"].to_numpy()
    for s in np.unique(seasons):
        ds = d[d["_season"] == s]
        if len(ds) == 0:
            continue
        drag_dates = ds["_date"].to_numpy()
        cumsum = np.concatenate([[0.0], ds["mean_cd"].cumsum().to_numpy()])
        mask = seasons == s
        idx = np.searchsorted(drag_dates, dates[mask], side="left")
        vals = np.where(idx > 0, cumsum[idx] / np.maximum(idx, 1), np.nan)
        prev = season_full.get(s - 1, np.nan)
        vals = np.where(np.isnan(vals), prev, vals)
        out[mask] = vals
    return out


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def compute_for_slate(slate: pd.DataFrame, tx: pd.DataFrame,
                      travel: pd.DataFrame, bd: pd.DataFrame,
                      drag: pd.DataFrame,
                      arm_per_game: pd.DataFrame) -> pd.DataFrame:
    """T/G/P2 features for an arbitrary slate-shaped frame (needs batter,
    game_pk, ts, official_date, season, opp_team_id, starter_id). Used by
    the season builders AND the live predict path (the promoted
    production model consumes these at prediction time)."""
    out = slate[["batter", "game_pk"]].copy()

    # --- Group T ---
    career_pa = _career_pa_asof(slate)
    ds_callup = _days_since_move(slate, tx, ("recall", "select"))
    ds_il = _days_since_move(slate, tx, ("il_activate",))
    out["t_days_since_callup"] = np.minimum(ds_callup, CALLUP_CAP)
    out["t_days_since_il_return"] = np.minimum(ds_il, IL_CAP)
    out["t_is_debut_window"] = ((career_pa < DEBUT_PA)
                                & (ds_callup <= DEBUT_DAYS)).astype(float)
    recency = np.clip((CALLUP_CAP - ds_callup) / CALLUP_CAP, 0.0, 1.0)
    recency = np.nan_to_num(recency, nan=0.0)
    out["t_callup_x_careerpa"] = recency * np.log1p(career_pa)

    # --- Group G ---
    bdm = slate[["batter"]].merge(bd, on="batter", how="left")
    age = ((pd.to_datetime(slate["official_date"]).to_numpy()
            - pd.to_datetime(bdm["birth_date"]).to_numpy())
           / np.timedelta64(1, "D")) / 365.25
    out["g_batter_age"] = age
    out["g_batter_age_sq"] = age ** 2

    # --- Group P2 ---
    j = slate[["opp_team_id", "game_pk"]].rename(
        columns={"opp_team_id": "team_id"}).merge(
        travel, on=["team_id", "game_pk"], how="left")
    out["p2t_opp_tz_shift_h"] = j["_shift_at_arrival"].to_numpy()
    out["p2t_opp_east_flag"] = (
        j["_shift_at_arrival"] > 0).astype(float).where(
        j["_shift_at_arrival"].notna())
    out["p2t_opp_days_since_travel"] = j["days_since_travel"].to_numpy()
    out["p2t_drag_cd"] = _drag_asof(slate, drag)
    out["p2t_starter_arm_angle"] = _starter_arm_angle(slate, arm_per_game)
    return out


def build_season(season: int, tx: pd.DataFrame, travel: pd.DataFrame,
                 bd: pd.DataFrame, drag: pd.DataFrame,
                 arm_per_game: pd.DataFrame) -> pd.DataFrame:
    return compute_for_slate(pd.read_parquet(slate_path(season)), tx,
                             travel, bd, drag, arm_per_game)


def live_streams(batters: list[int]) -> dict:
    """All shared inputs for compute_for_slate, current as of the stored
    raw data. ``batters``: ids needing birthdates (cache-refreshing)."""
    return {"tx": load_transactions(), "travel": _team_travel_table(),
            "bd": birthdates(sorted(set(batters))), "drag": _load_drag(),
            "arm_per_game": _arm_angle_per_game()}


def build_all(seasons: list[int] | None = None) -> None:
    seasons = seasons or [s for s in range(config.SLATE_FIRST_SEASON,
                                           config.current_season() + 1)
                          if slate_path(s).exists()]
    tx = load_transactions()
    travel = _team_travel_table()
    # refresh birthdates for any new slate batters
    all_batters: set[int] = set()
    for s in seasons:
        all_batters |= set(pd.read_parquet(
            slate_path(s), columns=["batter"])["batter"].unique())
    bd = birthdates(sorted(all_batters))
    drag = _load_drag()
    arm_per_game = _arm_angle_per_game()
    TRACK1_DIR.mkdir(parents=True, exist_ok=True)
    for s in seasons:
        df = build_season(s, tx, travel, bd, drag, arm_per_game)
        assert not df.duplicated(["batter", "game_pk"]).any()
        df.to_parquet(track1_path(s), index=False)
        log.info("track1 season %s: %d rows -> %s", s, len(df),
                 track1_path(s))


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build_all(list(seasons) if seasons else None)


if __name__ == "__main__":
    app()
