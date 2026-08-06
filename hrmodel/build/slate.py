"""Final training-slate assembly: one row per (starting batter, game_pk).

Grain: (batter_id, game_pk) — never (batter, date); doubleheaders are two
distinct rows with different first-pitch timestamps.

Blocks
------
- Identity/context: lineup slot, home/away, batter side vs starter (switch
  hitters take the platoon-advantage side via their historical stand vs
  that hand), expected_pa (empirical mean PA by slot x home/away, built on
  TRAIN years only and frozen), park features (PF by batter side,
  elevation, roof), weather (temp, wind out/cross, humidity, pressure,
  roof-closed), day/night, month.
- Batter block: player_day batter features (overall + split vs starter
  hand) + sample sizes + career_pa.
- Starter block: player_day pitcher features (overall + split vs batter
  side) + game-stream features (rest, expected_bf, velo trend, usage).
- Bullpen block (design choice, documented): rather than materializing the
  opposing pen's roster per game, we compute as-of count-window stats over
  the opposing TEAM's relief PAs (entity = team). A window of the last
  200/600 relief batters faced is inherently PA-weighted toward the
  relievers who actually pitched recently — the same availability-weighted
  signal as the spec's roster construction, computed with the same
  leakage-safe engine. Plus ``pen_outs_3d`` = relief outs in the last 3
  days (usage load).
- Mixture: starter_pa_share = clip(expected_bf / 38, 0.4, 0.85); blended
  starter/pen versions of the core contact stats are emitted alongside the
  raw blocks.
- Matchup: arsenal_fit_* (batter class stats x starter usage), zone_fit,
  platoon advantage flag.
- Labels: hr_binary, n_hr, game_xhr (park-neutral deserved-HR probability
  from the xHR sub-model); y_blend is computed at training time from alpha.

Missing-input behavior: unknown starter -> pen-only blend + flag; rookies
get league-prior features with n=0 and career_pa says so.

Output: ``data/features/slate/season=YYYY.parquet``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build import zonefit
from hrmodel.build.asof import StatDef, asof_day_window, asof_window_features
from hrmodel.ingest.parks import park_table
from hrmodel.ingest.weather import game_weather

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

SLATE_DIR = config.FEATURES_DIR / "slate"
EXPECTED_PA_PATH = config.FEATURES_DIR / "expected_pa.parquet"

PEN_WINDOWS = (200, 600)
PEN_BLEND_WINDOW = 600
STARTER_BLEND_WINDOW = 400
BLEND_STATS = [
    "barrel_rate_allowed", "hard_hit_allowed", "fb_rate_allowed",
    "xwobacon_allowed", "xhr_per_bbe_allowed", "hr_per_pa_allowed", "k_rate",
]


def slate_path(season: int) -> Path:
    return SLATE_DIR / f"season={season}.parquet"


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------
def build_expected_pa_table(force: bool = False) -> pd.DataFrame:
    """Empirical mean PA per (lineup_slot, is_home), training years only."""
    if EXPECTED_PA_PATH.exists() and not force:
        return pd.read_parquet(EXPECTED_PA_PATH)
    ev = pdy.batter_events()
    ev = ev[(ev["season"] >= config.SLATE_FIRST_SEASON)
            & (ev["season"] <= config.TRAIN_END_SEASON)]
    pa_per_game = (ev.groupby(["batter", "game_pk"])
                   .agg(n_pa=("one", "sum")).reset_index())
    lineups = _all_lineups()
    games = pdy.game_index()[["game_pk", "home_team_id"]]
    m = (lineups.merge(pa_per_game, left_on=["batter_id", "game_pk"],
                       right_on=["batter", "game_pk"])
         .merge(games, on="game_pk"))
    m["is_home"] = (m["team_id"] == m["home_team_id"]).astype(int)
    tbl = (m.groupby(["lineup_slot", "is_home"])["n_pa"].mean()
           .rename("expected_pa").reset_index())
    EXPECTED_PA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tbl.to_parquet(EXPECTED_PA_PATH, index=False)
    return tbl


def _all_lineups() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in
         sorted(config.SCHEDULE_DIR.glob("season=*/lineups.parquet"))],
        ignore_index=True)


def _all_appearances() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in
         sorted(config.SCHEDULE_DIR.glob("season=*/pitcher_appearances.parquet"))],
        ignore_index=True)


# ---------------------------------------------------------------------------
# Bullpen team-relief stream
# ---------------------------------------------------------------------------
def team_relief_events() -> pd.DataFrame:
    """Relief PAs keyed by the fielding TEAM (for pen as-of windows).

    The pitching team is the away team when the batter is home. ``outs`` is
    the reliever's per-appearance outs total (from the boxscore), attached
    to each PA row for the 3-day workload window.
    """
    ev = pdy.batter_events()
    apps = _all_appearances()[["game_pk", "pitcher_id", "is_starter", "outs"]]
    ev = ev.merge(apps, left_on=["game_pk", "pitcher"],
                  right_on=["game_pk", "pitcher_id"], how="left")
    ev["is_starter"] = ev["is_starter"].fillna(True)  # unknown -> assume starter
    relief = ev[~ev["is_starter"].astype(bool)].copy()
    games = pdy.game_index()[["game_pk", "home_team_id", "away_team_id"]]
    relief = relief.merge(games, on="game_pk", how="inner")
    relief["team_id"] = np.where(relief["home_flag"].astype(bool),
                                 relief["away_team_id"], relief["home_team_id"])
    return relief


def pen_features(queries: pd.DataFrame, relief_ev: pd.DataFrame) -> pd.DataFrame:
    """Pen block for queries [team_id, ts]: windowed relief-allowed stats +
    3-day relief workload."""
    ev = relief_ev.rename(columns={"team_id": "ent"})
    q = queries.rename(columns={"team_id": "ent"})
    f = asof_window_features(ev, q, "ent", pdy.PITCHER_STATS, PEN_WINDOWS,
                             "pen_", seq_col="seq")
    per_game = (ev.drop_duplicates(["ent", "game_pk", "pitcher"])
                .groupby(["ent", "game_pk"])
                .agg(ts=("ts", "first"), outs_sum=("outs", "sum")).reset_index())
    load = asof_day_window(per_game, q, "ent", ["outs_sum"],
                           config.BULLPEN_LOAD_DAYS, "pen_")
    f[f"pen_outs_{config.BULLPEN_LOAD_DAYS}d"] = load.iloc[:, 0].to_numpy()
    return f


# ---------------------------------------------------------------------------
# Slate assembly
# ---------------------------------------------------------------------------
def build_season(season: int, ctx: dict, force: bool = False) -> Path | None:
    out = slate_path(season)
    if out.exists() and not force:
        return out
    games = pd.read_parquet(config.SCHEDULE_DIR / f"season={season}" / "games.parquet")
    games = games[games["abstract_status"] == "Final"].copy()
    games["ts"] = pd.to_datetime(games["game_datetime_utc"], utc=True)
    lineups = pd.read_parquet(config.SCHEDULE_DIR / f"season={season}" / "lineups.parquet")

    slate = assemble(lineups, games, ctx, weather_fn=game_weather)
    labels = _labels(slate, ctx)
    slate = pd.concat([slate, labels], axis=1)
    assert_batter_game_unique(slate, f"build_season({season})")
    out.parent.mkdir(parents=True, exist_ok=True)
    slate.to_parquet(out, index=False)
    log.info("slate season %s: %d rows, %.3f hr_binary rate",
             season, len(slate), slate["hr_binary"].mean())
    return out


def assemble(lineups: pd.DataFrame, games: pd.DataFrame, ctx: dict,
             weather_fn=None) -> pd.DataFrame:
    """Assemble the full feature matrix (no labels) for lineup rows x games.

    Used identically by the training-slate builder and the daily predict
    CLI — the single code path is what guarantees train/serve parity.
    ``weather_fn(games) -> per-game weather`` lets predict swap in the
    forecast endpoint.
    """
    rows = lineups.merge(
        games[["game_pk", "ts", "season", "game_type", "venue_id", "day_night",
               "home_team_id", "away_team_id", "home_team", "away_team",
               "home_probable_id", "away_probable_id",
               "home_starter_id", "away_starter_id", "doubleheader",
               "game_number", "official_date"]],
        on="game_pk", how="inner")
    rows["is_home"] = (rows["side"] == "home").astype(int)
    rows["opp_team_id"] = np.where(rows["is_home"] == 1,
                                   rows["away_team_id"], rows["home_team_id"])
    rows["team"] = np.where(rows["is_home"] == 1, rows["home_team"], rows["away_team"])
    rows["opponent"] = np.where(rows["is_home"] == 1, rows["away_team"], rows["home_team"])
    # opposing starter: probable, fall back to actual starter (documented:
    # the info a bettor had near game time for historical games)
    # dtype-preserving selection (np.where degrades nullable ints to
    # object, which broke the starter_id merge on an all-projected
    # night-before slate, 2026-08-03 bug); Int64 keeps the merge
    # type-stable whether ids arrive as float64 (historical parquet)
    # or Int64/NA (live schedule with unannounced probables)
    prob = rows["away_probable_id"].where(rows["is_home"] == 1,
                                          rows["home_probable_id"])
    actual = rows["away_starter_id"].where(rows["is_home"] == 1,
                                           rows["home_starter_id"])
    rows["starter_id"] = pd.to_numeric(prob.fillna(actual),
                                       errors="coerce").astype("Int64")
    rows["starter_known"] = rows["starter_id"].notna().astype(int)
    rows = rows.rename(columns={"batter_id": "batter"})

    # hands
    bat_hands, pit_hands = ctx["hands"]
    rows = rows.merge(bat_hands, on="batter", how="left")
    rows = rows.merge(pit_hands.rename(columns={"pitcher": "starter_id",
                                                "throws": "starter_hand"}),
                      on="starter_id", how="left")
    rows["starter_hand"] = rows["starter_hand"].fillna("R")
    rows["b_side"] = np.where(rows["starter_hand"] == "L",
                              rows.get("side_vs_L", pd.Series("R", index=rows.index)),
                              rows.get("side_vs_R", pd.Series("R", index=rows.index)))
    rows["b_side"] = rows["b_side"].fillna("R")
    rows["platoon_adv"] = (rows["b_side"] != rows["starter_hand"]).astype(int)

    # context: expected PA, park, weather, month
    epa = ctx["expected_pa"]
    rows = rows.merge(epa, left_on=["lineup_slot", "is_home"],
                      right_on=["lineup_slot", "is_home"], how="left")
    parks = park_table()
    rows = rows.merge(parks[["venue_id", "elevation_m", "roof_type",
                             "hr_pf_overall", "hr_pf_lhb", "hr_pf_rhb"]],
                      on="venue_id", how="left")
    rows["hr_pf_side"] = np.where(rows["b_side"] == "L",
                                  rows["hr_pf_lhb"], rows["hr_pf_rhb"])
    wfn = weather_fn or game_weather
    wx = wfn(games[["game_pk", "venue_id", "game_datetime_utc", "season"]])
    rows = rows.merge(wx, on="game_pk", how="left")
    rows["month"] = rows["ts"].dt.month
    rows["is_night"] = (rows["day_night"] == "night").astype(int)
    rows["is_doubleheader"] = (rows["doubleheader"].isin(["Y", "S"])).astype(int)

    # ---------------- feature blocks ----------------
    bq = rows[["batter", "ts", "season"]].copy()
    bq["opp_hand"] = rows["starter_hand"]
    bat_block = pdy.batter_features(bq, events=ctx["batter_events"])

    sq_unique = (rows.dropna(subset=["starter_id"])
                 [["starter_id", "ts", "season", "b_side", "game_pk"]]
                 .drop_duplicates(["starter_id", "game_pk", "b_side"]))
    sq = sq_unique.rename(columns={"starter_id": "pitcher", "b_side": "opp_side"})
    sq["pitcher"] = sq["pitcher"].astype("int64")
    sp_block = pdy.pitcher_features(sq, events=ctx["batter_events"])
    spg_block = pdy.pitcher_game_features(sq)
    starter_feats = pd.concat(
        [sq[["pitcher", "game_pk", "opp_side"]].reset_index(drop=True),
         sp_block.reset_index(drop=True), spg_block.reset_index(drop=True)],
        axis=1)
    rows_key = rows[["starter_id", "game_pk", "b_side"]].copy()
    rows_key.columns = ["pitcher", "game_pk", "opp_side"]
    starter_joined = rows_key.merge(starter_feats, on=["pitcher", "game_pk", "opp_side"],
                                    how="left").drop(columns=["pitcher", "game_pk", "opp_side"])
    starter_joined.index = rows.index

    penq = rows[["opp_team_id", "ts"]].rename(columns={"opp_team_id": "team_id"})
    pen_block = pen_features(penq, ctx["relief_events"])
    pen_block.index = rows.index

    # matchup block
    zq = rows[["batter", "starter_id", "ts", "b_side", "starter_hand"]].rename(
        columns={"starter_id": "pitcher", "starter_hand": "p_hand"})
    zone = zonefit.zone_fit_features(zq)
    cls = zonefit.batter_class_features(rows[["batter", "ts"]])
    usage3 = pd.DataFrame({
        "u_fast": starter_joined.get("pg_usage_ff", 0)
                  + starter_joined.get("pg_usage_si", 0)
                  + starter_joined.get("pg_usage_ct", 0),
        "u_break": starter_joined.get("pg_usage_sl", 0)
                   + starter_joined.get("pg_usage_cb", 0),
        "u_off": starter_joined.get("pg_usage_ch", 0)
                 + starter_joined.get("pg_usage_sp", 0),
    }, index=rows.index)
    tot = usage3.sum(axis=1).replace(0, np.nan)
    usage3 = usage3.div(tot, axis=0).fillna(1 / 3)
    ars = zonefit.arsenal_fit(cls, usage3)

    # mixture weighting
    share = (starter_joined["pg_expected_bf"] / config.STARTER_BF_NORM).clip(
        *config.STARTER_SHARE_CLIP)
    share = share.where(rows["starter_known"] == 1, config.STARTER_SHARE_CLIP[0])
    blend = pd.DataFrame(index=rows.index)
    blend["starter_pa_share"] = share.fillna(config.STARTER_SHARE_CLIP[0])
    for stat in BLEND_STATS:
        s_col = f"p_{stat}_{STARTER_BLEND_WINDOW}"
        pen_col = f"pen_{stat}_{PEN_BLEND_WINDOW}"
        s_val = starter_joined[s_col]
        p_val = pen_block[pen_col]
        s_filled = s_val.fillna(p_val)
        blend[f"blended_{stat}"] = (blend["starter_pa_share"] * s_filled
                                    + (1 - blend["starter_pa_share"]) * p_val)

    keep_ctx = rows[[
        "batter", "batter_name", "game_pk", "season", "game_type", "ts",
        "official_date", "team", "opponent", "team_id", "opp_team_id",
        "venue_id", "starter_id", "starter_known", "starter_hand", "b_side",
        "platoon_adv", "lineup_slot", "is_home", "expected_pa", "elevation_m",
        "hr_pf_overall", "hr_pf_side", "temp_c", "humidity_pct",
        "pressure_hpa", "wind_out_mps", "wind_cross_mps", "roof_likely_closed",
        "month", "is_night", "is_doubleheader", "game_number",
    ]].copy()

    slate = pd.concat([keep_ctx, bat_block, starter_joined, pen_block,
                       zone, cls, ars, blend], axis=1)
    slate = slate.reset_index(drop=True)
    assert_batter_game_unique(slate, "slate.assemble")
    return slate


def assert_batter_game_unique(df: pd.DataFrame, where: str) -> None:
    """Hard integrity gate: the row grain is (batter, game_pk), so any
    duplication (doubleheader mishandling, a rescheduled game ingested
    under two game records, a fan-out join) must fail loudly rather than
    double-count a batter."""
    dup = df.duplicated(subset=["batter", "game_pk"])
    if dup.any():
        sample = (df.loc[dup, ["batter", "game_pk"]]
                  .drop_duplicates().head(5).to_dict("records"))
        raise AssertionError(
            f"{where}: {int(dup.sum())} duplicate (batter, game_pk) rows; "
            f"examples: {sample}")


def _labels(rows: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    ev = ctx["batter_events"]
    per_game = (ev.groupby(["batter", "game_pk"])
                .agg(n_hr=("is_hr", "sum"), n_pa=("one", "sum")).reset_index())
    m = rows[["batter", "game_pk"]].merge(per_game, on=["batter", "game_pk"],
                                          how="left")
    xhr_bg = ctx["xhr_batter_game"]
    if xhr_bg is not None:
        m = m.merge(xhr_bg[["batter", "game_pk", "game_xhr", "max_xhr",
                            "max_hit_distance", "n_bbe"]],
                    on=["batter", "game_pk"], how="left")
    else:
        m["game_xhr"] = np.nan
    out = pd.DataFrame(index=rows.index)
    out["n_hr"] = m["n_hr"].fillna(0).to_numpy()
    out["hr_binary"] = (out["n_hr"] > 0).astype(int)
    out["actual_pa"] = m["n_pa"].fillna(0).to_numpy()
    out["game_xhr"] = m["game_xhr"].fillna(0).to_numpy()
    return out


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    log.info("loading shared context (events, hands, expected PA)...")
    batter_ev = pdy.batter_events()
    xhr_bg_path = config.INTERIM_DIR / "xhr" / "batter_game.parquet"
    ctx = {
        "batter_events": batter_ev,
        "hands": pdy.player_hands(),
        "expected_pa": build_expected_pa_table(),
        "relief_events": team_relief_events(),
        "xhr_batter_game": (pd.read_parquet(xhr_bg_path)
                            if xhr_bg_path.exists() else None),
    }
    for season in seasons:
        build_season(season, ctx, force=force)


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
