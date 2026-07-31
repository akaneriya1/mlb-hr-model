"""Pitch -> plate-appearance table.

Inputs:  raw statcast parquet partitions (all pitches, all game types).
Outputs: ``data/interim/pa/season=YYYY.parquet`` — one row per completed
plate appearance, regular season + postseason (game types R,F,D,L,W).

Row contents
------------
- Keys: game_pk, at_bat_number, batter, pitcher, inning, stand, p_throws,
  batting_team, home_flag, game_date, game_datetime_utc (from schedule at
  slate time), season, game_type.
- Outcome: raw ``events`` plus mapped ``outcome`` in
  {HR, hit, out, BB, HBP, K, other}.
- Contact (NULL when no batted ball): launch_speed, launch_angle, bb_type,
  hc_x, hc_y, hit_distance_sc, estimated_woba_using_speedangle,
  launch_speed_angle.
- Derived: is_bbe (ball in play), is_tracked_bbe (has EV/LA — 2015-16
  tracking is patchy, so EV-based rate denominators use tracked BBE),
  is_barrel, is_hard_hit, is_sweet_spot, is_fb,
  spray_angle (raw, negative = left field), spray_signed (positive =
  pull side for both hands), is_pulled, is_pulled_barrel.
- Per-PA pitch aggregates: n_pitches, n_swings, n_whiffs, avg_bat_speed,
  avg_swing_length (bat tracking exists only post-2023 ASB; NULL before).

Invariants
----------
- One row per (game_pk, at_bat_number); the terminal pitch (max
  pitch_number) carries the event and contact data.
- Non-PA terminal events (caught stealing / pickoffs ending an inning
  mid-AB, game advisories) are excluded.
- Validation: regular-season league HR totals from this table must match
  official MLB totals (StatsAPI team season stats) within 1% per season.
- All heavy computation in DuckDB SQL; no Python row loops.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import duckdb
import pandas as pd
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

PA_DIR = config.INTERIM_DIR / "pa"
HR_TOTALS_CACHE = config.INTERIM_DIR / "official_hr_totals.json"

KEEP_GAME_TYPES = ("R", "F", "D", "L", "W")

# Terminal events that complete a plate appearance, mapped to outcome class.
EVENT_OUTCOME: dict[str, str] = {
    "home_run": "HR",
    "single": "hit",
    "double": "hit",
    "triple": "hit",
    "walk": "BB",
    "intent_walk": "BB",
    "intentional_walk": "BB",
    "hit_by_pitch": "HBP",
    "strikeout": "K",
    "strikeout_double_play": "K",
    "strikeout_triple_play": "K",
    "field_out": "out",
    "force_out": "out",
    "grounded_into_double_play": "out",
    "double_play": "out",
    "triple_play": "out",
    "sac_fly": "out",
    "sac_bunt": "out",
    "sac_fly_double_play": "out",
    "sac_bunt_double_play": "out",
    "fielders_choice": "out",
    "fielders_choice_out": "out",
    "field_error": "out",
    "catcher_interf": "other",
    "batter_interference": "other",
    "truncated_pa": "other",
}

SWING_DESCRIPTIONS = (
    "foul", "foul_tip", "hit_into_play", "swinging_strike",
    "swinging_strike_blocked", "foul_bunt", "missed_bunt", "bunt_foul_tip",
    "hit_into_play_no_out", "hit_into_play_score",  # pre-2020 variants
)
WHIFF_DESCRIPTIONS = ("swinging_strike", "swinging_strike_blocked")

# Spray-angle transform constants (standard Statcast hc_x/hc_y mapping).
SPRAY_X0, SPRAY_Y0 = 125.42, 198.27
PULL_THIRD_DEG = 15.0  # fair territory is +-45deg; thirds split at +-15deg


def season_glob(season: int) -> str:
    return str(config.STATCAST_DIR / f"season={season}" / "date=*.parquet")


def pa_path(season: int) -> Path:
    return PA_DIR / f"season={season}.parquet"


def _available_columns(con: duckdb.DuckDBPyConnection, glob: str) -> set[str]:
    rel = con.execute(
        "SELECT * FROM read_parquet(?, union_by_name=true) LIMIT 0", [glob]
    )
    return {d[0] for d in rel.description}


def build_season(season: int, force: bool = False) -> Path | None:
    """Build the PA table for one season from raw statcast partitions."""
    out = pa_path(season)
    if out.exists() and not force:
        return out
    # Guard against the stale-artifact failure mode: building from a raw
    # partition that is still mid-backfill silently undercounts everything.
    from hrmodel.ingest.statcast import missing_days

    n_missing = len(missing_days([season])) if season in config.SEASON_DATE_RANGES else 0
    if n_missing:
        log.warning("PA season %s: raw statcast partition is INCOMPLETE "
                    "(%d days missing) — table will undercount until rebuilt "
                    "with force=True after the backfill", season, n_missing)
    glob = season_glob(season)
    con = duckdb.connect()
    try:
        cols = _available_columns(con, glob)
    except duckdb.IOException:
        log.warning("no statcast files for season %s", season)
        return None

    def col(name: str, cast: str = "DOUBLE") -> str:
        return name if name in cols else f"CAST(NULL AS {cast}) AS {name}"

    events_case = "CASE events " + " ".join(
        f"WHEN '{k}' THEN '{v}'" for k, v in EVENT_OUTCOME.items()
    ) + " ELSE NULL END"
    swings = ", ".join(f"'{d}'" for d in SWING_DESCRIPTIONS)
    whiffs = ", ".join(f"'{d}'" for d in WHIFF_DESCRIPTIONS)
    types = ", ".join(f"'{t}'" for t in KEEP_GAME_TYPES)

    sql = f"""
    WITH pitches AS (
        SELECT game_pk, at_bat_number, pitch_number, batter, pitcher, inning,
               inning_topbot, stand, p_throws, home_team, away_team, events,
               description, game_date, game_type,
               launch_speed, launch_angle, bb_type, hc_x, hc_y,
               {col('hit_distance_sc')},
               {col('estimated_woba_using_speedangle')},
               {col('launch_speed_angle')},
               {col('bat_speed')}, {col('swing_length')}
        FROM read_parquet('{glob}', union_by_name=true)
        WHERE game_type IN ({types})
    ),
    agg AS (
        SELECT game_pk, at_bat_number,
               COUNT(*) AS n_pitches,
               SUM(CASE WHEN description IN ({swings}) THEN 1 ELSE 0 END) AS n_swings,
               SUM(CASE WHEN description IN ({whiffs}) THEN 1 ELSE 0 END) AS n_whiffs,
               AVG(bat_speed) AS avg_bat_speed,
               AVG(swing_length) AS avg_swing_length
        FROM pitches GROUP BY 1, 2
    ),
    terminal AS (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY game_pk, at_bat_number ORDER BY pitch_number DESC
        ) AS rn
        FROM pitches
    )
    SELECT
        t.game_pk, t.at_bat_number, t.batter, t.pitcher, t.inning,
        t.stand, t.p_throws,
        CASE WHEN t.inning_topbot = 'Bot' THEN t.home_team ELSE t.away_team END AS batting_team,
        CASE WHEN t.inning_topbot = 'Bot' THEN t.away_team ELSE t.home_team END AS fielding_team,
        (t.inning_topbot = 'Bot') AS home_flag,
        CAST(t.game_date AS DATE) AS game_date,
        {season} AS season,
        t.game_type,
        t.events,
        {events_case} AS outcome,
        t.launch_speed, t.launch_angle, t.bb_type, t.hc_x, t.hc_y,
        t.hit_distance_sc, t.estimated_woba_using_speedangle, t.launch_speed_angle,
        (t.bb_type IS NOT NULL) AS is_bbe,
        (t.bb_type IS NOT NULL AND t.launch_speed IS NOT NULL) AS is_tracked_bbe,
        COALESCE(t.launch_speed_angle = 6, FALSE) AS is_barrel,
        COALESCE(t.launch_speed >= 95, FALSE) AS is_hard_hit,
        COALESCE(t.launch_angle BETWEEN 8 AND 32, FALSE) AS is_sweet_spot,
        COALESCE(t.bb_type = 'fly_ball', FALSE) AS is_fb,
        CASE WHEN t.hc_x IS NOT NULL AND t.hc_y IS NOT NULL AND t.hc_y < {SPRAY_Y0}
             THEN degrees(atan((t.hc_x - {SPRAY_X0}) / ({SPRAY_Y0} - t.hc_y)))
             ELSE NULL END AS spray_angle,
        CASE WHEN t.hc_x IS NOT NULL AND t.hc_y IS NOT NULL AND t.hc_y < {SPRAY_Y0}
             THEN degrees(atan((t.hc_x - {SPRAY_X0}) / ({SPRAY_Y0} - t.hc_y)))
                  * (CASE WHEN t.stand = 'R' THEN -1 ELSE 1 END)
             ELSE NULL END AS spray_signed,
        a.n_pitches, a.n_swings, a.n_whiffs, a.avg_bat_speed, a.avg_swing_length
    FROM terminal t
    JOIN agg a USING (game_pk, at_bat_number)
    WHERE t.rn = 1 AND ({events_case}) IS NOT NULL
    ORDER BY t.game_pk, t.at_bat_number
    """
    df = con.execute(sql).df()
    # pull flags need spray_signed
    df["is_pulled"] = (df["spray_signed"] > PULL_THIRD_DEG).fillna(False)
    df["is_pulled_barrel"] = (
        df["is_pulled"]
        & df["is_barrel"].astype(bool)
        & df["bb_type"].isin(["fly_ball", "line_drive"])
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info(
        "PA season %s: %d PAs, %d BBE, %d HR",
        season, len(df), int(df["is_bbe"].sum()), int((df["outcome"] == "HR").sum()),
    )
    return out


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.FIRST_SEASON, config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    for season in seasons:
        build_season(season, force=force)


# ---------------------------------------------------------------------------
# Validation against official totals
# ---------------------------------------------------------------------------
def official_hr_total(season: int) -> int | None:
    """Official league regular-season HR total, from MLB StatsAPI team season
    stats (independent of statcast pitch data). Cached to JSON."""
    cache: dict[str, int] = {}
    if HR_TOTALS_CACHE.exists():
        cache = json.loads(HR_TOTALS_CACHE.read_text())
    key = str(season)
    if key in cache:
        return cache[key]
    try:
        import statsapi

        data = statsapi.get(
            "teams_stats",
            {"season": season, "sportIds": 1, "group": "hitting",
             "stats": "season", "gameType": "R"},
        )
        splits = data["stats"][0]["splits"]
        total = sum(int(s["stat"]["homeRuns"]) for s in splits)
    except Exception as e:  # noqa: BLE001
        log.warning("could not fetch official HR total for %s: %s", season, e)
        return None
    cache[key] = total
    HR_TOTALS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    HR_TOTALS_CACHE.write_text(json.dumps(cache, indent=0))
    return total


def validate_hr_totals(seasons: list[int] | None = None, tol: float = 0.01) -> pd.DataFrame:
    """Compare regular-season HR counts in the PA table vs official totals."""
    seasons = seasons or [s for s in range(config.FIRST_SEASON, config.current_season() + 1)]
    rows = []
    for season in seasons:
        path = pa_path(season)
        if not path.exists():
            continue
        con = duckdb.connect()
        ours = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{path}') "
            "WHERE outcome = 'HR' AND game_type = 'R'"
        ).fetchone()[0]
        official = official_hr_total(season)
        rel = abs(ours - official) / official if official else None
        rows.append({"season": season, "pa_table_hr": ours, "official_hr": official,
                     "rel_err": rel, "ok": rel is not None and rel <= tol})
    return pd.DataFrame(rows)


@app.command()
def main(
    seasons: list[int] = typer.Option(None, "--season"),
    force: bool = typer.Option(False, "--force"),
    validate: bool = typer.Option(False, "--validate"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(list(seasons) if seasons else None, force=force)
    if validate:
        print(validate_hr_totals(list(seasons) if seasons else None).to_string(index=False))


if __name__ == "__main__":
    app()
