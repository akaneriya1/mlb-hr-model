"""Schedule, probable pitchers, starting lineups, and pitcher appearances
from the MLB StatsAPI (via the ``statsapi`` package; free, no key).

Outputs (per season, under ``data/raw/schedule/season=YYYY/``):
- ``games.parquet``: one row per game_pk — teams, venue, UTC + local start
  time, day/night, doubleheader flag, game type, probable pitcher ids, and
  actual starting pitcher ids (from the boxscore, used to validate/fallback
  probables).
- ``lineups.parquet``: one row per (game_pk, side, batting-order slot) for
  the STARTING lineup only (battingOrder divisible by 100), with position.
- ``pitcher_appearances.parquet``: one row per (game_pk, pitcher) with
  batters faced, outs recorded, appearance order (1 = starter).

Invariants
----------
- Boxscore JSON is cached per game_pk under ``boxscores/`` — fully resumable.
- Only game types R, F, D, L, W (regular + postseason) are kept, matching
  the HR-total validation on the statcast side.
- Historical probables may be missing; training-slate assembly falls back to
  the actual starting pitcher (documented approximation: that is the info a
  bettor had near game time).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

KEEP_GAME_TYPES = ("R", "F", "D", "L", "W")
BOX_CACHE = config.SCHEDULE_DIR / "boxscores"


def season_dir(season: int) -> Path:
    return config.SCHEDULE_DIR / f"season={season}"


# ---------------------------------------------------------------------------
# Schedule (games + probables)
# ---------------------------------------------------------------------------
def fetch_games(season: int) -> pd.DataFrame:
    """One row per game_pk for a season (month-chunked schedule calls)."""
    import statsapi

    start_s, end_s = config.SEASON_DATE_RANGES[season]
    start = dt.date.fromisoformat(start_s)
    end = min(dt.date.fromisoformat(end_s), dt.date.today())
    rows: list[dict] = []
    cur = start
    while cur <= end:
        chunk_end = min(end, (cur.replace(day=1) + dt.timedelta(days=40)).replace(day=1) - dt.timedelta(days=1))
        data = statsapi.get(
            "schedule",
            {
                "sportId": 1,
                "startDate": cur.isoformat(),
                "endDate": chunk_end.isoformat(),
                "gameTypes": ",".join(KEEP_GAME_TYPES),
                "hydrate": "probablePitcher",
            },
        )
        for d in data.get("dates", []):
            for g in d.get("games", []):
                home, away = g["teams"]["home"], g["teams"]["away"]
                rows.append(
                    {
                        "game_pk": g["gamePk"],
                        "season": season,
                        "game_type": g.get("gameType"),
                        "official_date": g.get("officialDate"),
                        "game_datetime_utc": g.get("gameDate"),
                        "status": g.get("status", {}).get("detailedState"),
                        "abstract_status": g.get("status", {}).get("abstractGameState"),
                        "home_team_id": home["team"]["id"],
                        "home_team": home["team"]["name"],
                        "away_team_id": away["team"]["id"],
                        "away_team": away["team"]["name"],
                        "venue_id": g.get("venue", {}).get("id"),
                        "venue_name": g.get("venue", {}).get("name"),
                        "day_night": g.get("dayNight"),
                        "doubleheader": g.get("doubleHeader"),
                        "game_number": g.get("gameNumber"),
                        "home_probable_id": (home.get("probablePitcher") or {}).get("id"),
                        "home_probable_name": (home.get("probablePitcher") or {}).get("fullName"),
                        "away_probable_id": (away.get("probablePitcher") or {}).get("id"),
                        "away_probable_name": (away.get("probablePitcher") or {}).get("fullName"),
                    }
                )
        cur = chunk_end + dt.timedelta(days=1)
    df = pd.DataFrame(rows)
    # A postponed game appears on BOTH its original date (stale gameDate,
    # status Postponed) and its makeup date (updated gameDate, Final).
    # Keep the Final record — preferring the latest — so game timestamps
    # reflect when the game was actually played. (Suspended games keep
    # their original gameDate on the Final record, which is correct: play
    # genuinely began then; the resumed-portion PAs are re-stamped by
    # player_day.adjust_event_ts.)
    df["_final"] = (df["abstract_status"] == "Final").astype(int)
    df["_ord"] = range(len(df))
    df = (df.sort_values(["_final", "_ord"])
          .drop_duplicates(subset=["game_pk"], keep="last")
          .sort_values("_ord")
          .drop(columns=["_final", "_ord"])
          .reset_index(drop=True))
    return df


# ---------------------------------------------------------------------------
# Boxscores (lineups + pitcher appearances), JSON-cached per game
# ---------------------------------------------------------------------------
def _box_path(game_pk: int) -> Path:
    return BOX_CACHE / f"{game_pk}.json"


def fetch_boxscore(game_pk: int) -> dict:
    path = _box_path(game_pk)
    if path.exists():
        return json.loads(path.read_text())
    import statsapi
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
    def _go() -> dict:
        return statsapi.get("game_boxscore", {"gamePk": game_pk})

    box = _go()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(box))
    return box


def parse_boxscore(game_pk: int, box: dict) -> tuple[list[dict], list[dict], dict]:
    """Return (lineup rows, pitcher-appearance rows, {side: starter_id})."""
    lineups: list[dict] = []
    pitching: list[dict] = []
    starters: dict[str, int | None] = {}
    for side in ("home", "away"):
        team = box.get("teams", {}).get(side, {})
        team_id = team.get("team", {}).get("id")
        players = team.get("players", {})
        for pid_key, p in players.items():
            order = p.get("battingOrder")
            if order and int(order) % 100 == 0:
                lineups.append(
                    {
                        "game_pk": game_pk,
                        "side": side,
                        "team_id": team_id,
                        "batter_id": p["person"]["id"],
                        "batter_name": p["person"].get("fullName"),
                        "lineup_slot": int(order) // 100,
                        "position": p.get("position", {}).get("abbreviation"),
                    }
                )
        pitcher_ids = team.get("pitchers", [])
        starters[side] = pitcher_ids[0] if pitcher_ids else None
        for i, pid in enumerate(pitcher_ids):
            p = players.get(f"ID{pid}", {})
            stats = p.get("stats", {}).get("pitching", {})
            pitching.append(
                {
                    "game_pk": game_pk,
                    "side": side,
                    "team_id": team_id,
                    "pitcher_id": pid,
                    "pitcher_name": p.get("person", {}).get("fullName"),
                    "appearance_order": i + 1,
                    "is_starter": i == 0,
                    "batters_faced": stats.get("battersFaced"),
                    "outs": stats.get("outs"),
                }
            )
    return lineups, pitching, starters


def build_season(season: int, workers: int = 8, force: bool = False) -> None:
    """Fetch + persist games, lineups, pitcher_appearances for one season."""
    out_dir = season_dir(season)
    games_path = out_dir / "games.parquet"
    done_marker = out_dir / "_complete"
    if done_marker.exists() and not force:
        log.info("schedule season %s already complete, skipping", season)
        return

    games = fetch_games(season)
    log.info("season %s: %d scheduled games", season, len(games))

    final_pks = games.loc[games["abstract_status"] == "Final", "game_pk"].tolist()
    all_lineups: list[dict] = []
    all_pitching: list[dict] = []
    starter_map: dict[int, dict] = {}

    def work(pk: int) -> tuple[int, list[dict], list[dict], dict]:
        box = fetch_boxscore(pk)
        lu, pi, st = parse_boxscore(pk, box)
        return pk, lu, pi, st

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(work, pk): pk for pk in final_pks}
        n_done = 0
        for fut in as_completed(futures):
            pk = futures[fut]
            try:
                _, lu, pi, st = fut.result()
                all_lineups.extend(lu)
                all_pitching.extend(pi)
                starter_map[pk] = st
            except Exception as e:  # noqa: BLE001
                log.warning("boxscore %s failed: %s", pk, e)
            n_done += 1
            if n_done % 500 == 0:
                log.info("season %s boxscores: %d/%d", season, n_done, len(final_pks))

    games["home_starter_id"] = games["game_pk"].map(lambda pk: starter_map.get(pk, {}).get("home"))
    games["away_starter_id"] = games["game_pk"].map(lambda pk: starter_map.get(pk, {}).get("away"))

    out_dir.mkdir(parents=True, exist_ok=True)
    games.to_parquet(games_path, index=False)
    pd.DataFrame(all_lineups).to_parquet(out_dir / "lineups.parquet", index=False)
    pd.DataFrame(all_pitching).to_parquet(out_dir / "pitcher_appearances.parquet", index=False)
    log.info(
        "season %s: wrote %d games, %d lineup rows, %d pitcher appearances",
        season, len(games), len(all_lineups), len(all_pitching),
    )
    # A season is "complete" (never re-fetched) once it is safely in the past.
    if dt.date.today() > dt.date.fromisoformat(config.SEASON_DATE_RANGES[season][1]) + dt.timedelta(days=14):
        done_marker.write_text(dt.date.today().isoformat())


def backfill(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.FIRST_SEASON, config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    for season in seasons:
        build_season(season, force=force)


@app.command()
def main(
    seasons: list[int] = typer.Option(None, "--season"),
    force: bool = typer.Option(False, "--force", help="Re-fetch even completed seasons"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    backfill(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
