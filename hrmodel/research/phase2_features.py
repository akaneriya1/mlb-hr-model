"""Phase 2 feature batch (group P) — one switchable research group.

Side-tables at ``data/features/research/phase2/season=YYYY.parquet`` keyed
(batter, game_pk), joined onto the slate inside the study code only.
Nothing upstream of the feature store is modified. Columns (pre-registered
in OVERNIGHT_REPORT.md):

- ``p2_park_xhr_{100,400}`` / ``p2_park_gain_{100,400}``: as-of shrunk
  mean of the park-conditioned xHR score (build/park_xhr.py) under
  TONIGHT'S venue over the batter's trailing 100/400 tracked BBE, and its
  differential vs the park-neutral xhr mean over the same windows (both
  streams tracked-BBE-only, k=60, league prior = trailing-365d league
  mean of the same venue-conditioned score). Unknown venue -> NaN.
- ``p2_pull_air_{30,100,400}`` (+ ``p2h_`` platoon at 2x k, chosen by the
  opposing starter's hand): pulled FB+LD per BBE, k=40.
- ``p2_fb_ev_{100,400}`` / ``p2_fb_ev_p90_{100,400}`` (+ ``_n``): shrunk
  mean and two-moment normal-approx p90 of EV on tracked fly balls
  within the last 100/400 BBE, k=40.
- ``p2_squp_{100,400}`` (+ ``_n``): squared-up per tracked swing over the
  last 100/400 tracked swings (bat tracking; rows before
  BAT_TRACKING_START are NaN), k=100. Squared-up = in-play contact with
  launch_speed >= 0.8 * (1.23*bat_speed + 0.23*0.92*release_speed);
  whiffs and fouls count in the denominator as not squared up.
- ``p2_batter_age``: (official_date - birthDate)/365.25, birthdates from
  MLB StatsAPI cached at ``data/raw/players/birthdates.parquet``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.asof import StatDef, asof_window_features
from hrmodel.build.pa import pa_path
from hrmodel.research.park_xhr import MODEL_DIR as PARK_MODEL_DIR
from hrmodel.research.park_xhr import SCORES_PATH as PARK_SCORES_PATH
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

PHASE2_DIR = config.FEATURES_DIR / "research" / "phase2"
BIRTHDATES_PATH = config.RAW_DIR / "players" / "birthdates.parquet"

KEY_COLS = ["batter", "game_pk"]
Z90 = 1.2816
K_PARK = 60.0      # xhr_per_bbe shrinkage constant
K_PULL_AIR = 40.0  # fb_rate-family constant
K_FB_EV = 40.0
K_SQUP = 100.0
PARK_WINDOWS = (100, 400)
PULL_AIR_WINDOWS = (30, 100, 400)
FB_EV_WINDOWS = (100, 400)
SQUP_WINDOWS = (100, 400)
BAT_TRACKING_TS = pd.Timestamp(config.BAT_TRACKING_START, tz="UTC")

FEATURE_COLS = (
    [f"p2_park_xhr_{w}" for w in PARK_WINDOWS]
    + [f"p2_park_gain_{w}" for w in PARK_WINDOWS]
    + [f"p2_pull_air_{w}" for w in PULL_AIR_WINDOWS]
    + [f"p2h_pull_air_{w}" for w in PULL_AIR_WINDOWS]
    + [f"p2_fb_ev_{w}" for w in FB_EV_WINDOWS]
    + [f"p2_fb_ev_{w}_n" for w in FB_EV_WINDOWS]
    + [f"p2_fb_ev_p90_{w}" for w in FB_EV_WINDOWS]
    + [f"p2_squp_{w}" for w in SQUP_WINDOWS]
    + [f"p2_squp_{w}_n" for w in SQUP_WINDOWS]
    + ["p2_batter_age"]
)


def phase2_path(season: int) -> Path:
    return PHASE2_DIR / f"season={season}.parquet"


# ---------------------------------------------------------------------------
# Event streams (leak-adjusted timestamps, same protocol as player_day)
# ---------------------------------------------------------------------------
def _attach_ts(df: pd.DataFrame) -> pd.DataFrame:
    games = pdy.game_index()[["game_pk", "ts"]]
    df = df.merge(games, on="game_pk", how="inner")
    df = pdy.adjust_event_ts(df, df["game_date"])
    return df


def park_stream() -> tuple[pd.DataFrame, list[int]]:
    """Tracked-BBE stream with per-venue park scores + neutral xhr."""
    venues = json.loads((PARK_MODEL_DIR / "meta.json").read_text())["venues"]
    df = pd.read_parquet(PARK_SCORES_PATH)
    df = _attach_ts(df)
    df = df.rename(columns={"at_bat_number": "seq"})
    df["one"] = 1.0
    df["nx"] = df["xhr_neutral"].astype(np.float64).fillna(0.0)
    for v in venues:
        df[f"s_{v}"] = df[f"pv_{v}"].astype(np.float64)
    keep = ["batter", "ts", "seq", "one", "nx"] + [f"s_{v}" for v in venues]
    return df[keep], venues


def bbe_stream() -> pd.DataFrame:
    """Per-BBE stream with pull-air and fly-ball-EV atoms."""
    seasons = [s for s in range(config.FIRST_SEASON, config.current_season() + 1)
               if pa_path(s).exists()]
    paths = [str(pa_path(s)) for s in seasons]
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT batter, game_pk, at_bat_number AS seq, game_date, p_throws,
               CAST(is_pulled AND bb_type IN ('fly_ball', 'line_drive')
                    AS DOUBLE) AS pull_air,
               CAST(is_fb AND launch_speed IS NOT NULL AS DOUBLE)
                   AS fb_tracked,
               CASE WHEN is_fb AND launch_speed IS NOT NULL
                    THEN launch_speed ELSE 0.0 END AS fb_ev_v
        FROM read_parquet({paths})
        WHERE is_bbe
        """
    ).df()
    df["fb_ev_sq"] = df["fb_ev_v"] ** 2
    df["one"] = 1.0
    return _attach_ts(df).drop(columns=["game_date"])


def swing_stream() -> pd.DataFrame:
    """Per tracked swing (bat_speed non-null), 2023 ASB+ raw pitches."""
    from hrmodel.build.zonefit import SWING_DESCRIPTIONS

    seasons = [s for s in range(2023, config.current_season() + 1)
               if pa_path(s).exists()]
    globs = [str(config.STATCAST_DIR / f"season={s}" / "date=*.parquet")
             for s in seasons]
    swings = ", ".join(repr(d) for d in SWING_DESCRIPTIONS)
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT batter, game_pk,
               (at_bat_number * 32 + pitch_number)::INTEGER AS seq,
               CAST(game_date AS DATE) AS game_date,
               CAST(description = 'hit_into_play'
                    AND launch_speed IS NOT NULL
                    AND launch_speed >=
                        0.8 * (1.23 * bat_speed + 0.23 * 0.92 * release_speed)
                    AS DOUBLE) AS squp
        FROM read_parquet({globs}, union_by_name=true)
        WHERE game_type IN ('R','F','D','L','W')
          AND description IN ({swings})
          AND bat_speed IS NOT NULL
        """
    ).df()
    df["one"] = 1.0
    return _attach_ts(df).drop(columns=["game_date"])


# ---------------------------------------------------------------------------
# Birthdates (static identity data, like player_hands: full-sample is fine)
# ---------------------------------------------------------------------------
def birthdates(batters: list[int] | None = None,
               refresh: bool = False) -> pd.DataFrame:
    if BIRTHDATES_PATH.exists() and not refresh:
        cached = pd.read_parquet(BIRTHDATES_PATH)
        if batters is None or set(batters) <= set(cached["batter"]):
            return cached
        known = cached
        need = sorted(set(batters) - set(cached["batter"]))
    else:
        known = pd.DataFrame(columns=["batter", "birth_date"])
        need = sorted(set(batters or []))
    if not need:
        return known
    import statsapi

    rows = []
    for lo in range(0, len(need), 100):
        chunk = need[lo:lo + 100]
        data = statsapi.get(
            "people", {"personIds": ",".join(str(b) for b in chunk)})
        for p in data.get("people", []):
            rows.append({"batter": int(p["id"]),
                         "birth_date": p.get("birthDate")})
        time.sleep(0.5)
    fetched = pd.DataFrame(rows)
    missing = set(need) - set(fetched["batter"]) if len(fetched) else set(need)
    if missing:
        log.warning("birthdates: %d ids returned nothing: %s",
                    len(missing), sorted(missing)[:10])
    out = pd.concat([known, fetched], ignore_index=True).drop_duplicates(
        "batter")
    BIRTHDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(BIRTHDATES_PATH, index=False)
    log.info("birthdates: %d cached (%d fetched)", len(out), len(fetched))
    return out


# ---------------------------------------------------------------------------
# Per-season side-table
# ---------------------------------------------------------------------------
def _pick_venue_cols(block: pd.DataFrame, venue: np.ndarray,
                     venues: list[int], w: int) -> np.ndarray:
    """Row-wise select the trailing park mean for tonight's venue."""
    mat = block[[f"s_{v}_{w}" for v in venues]].to_numpy()
    vidx = {v: i for i, v in enumerate(venues)}
    col = np.array([vidx.get(v, -1) for v in venue])
    out = np.where(col >= 0, mat[np.arange(len(mat)), np.clip(col, 0, None)],
                   np.nan)
    return out


def build_season(season: int, streams: dict, force: bool = False) -> Path | None:
    out_path = phase2_path(season)
    if out_path.exists() and not force:
        return out_path
    sp = slate_path(season)
    if not sp.exists():
        return None
    slate = pd.read_parquet(sp, columns=[
        "batter", "game_pk", "ts", "official_date", "venue_id",
        "starter_hand"])
    slate["ts"] = pd.to_datetime(slate["ts"], utc=True)
    q = slate[["batter", "ts"]].copy()
    out = slate[KEY_COLS].copy()

    # (a) park-spray xHR under tonight's venue + park gain
    pev, venues = streams["park"]
    park_stats = ([StatDef(f"s_{v}", f"s_{v}", "one", K_PARK) for v in venues]
                  + [StatDef("nx", "nx", "one", K_PARK)])
    blk = asof_window_features(pev, q, "batter", park_stats, PARK_WINDOWS,
                               "", seq_col="seq")
    venue = slate["venue_id"].fillna(-1).astype(int).to_numpy()
    for w in PARK_WINDOWS:
        park_mean = _pick_venue_cols(blk, venue, venues, w)
        out[f"p2_park_xhr_{w}"] = park_mean
        out[f"p2_park_gain_{w}"] = park_mean - blk[f"nx_{w}"].to_numpy()

    # (b) pull-air per BBE, overall + platoon by starter hand
    bev = streams["bbe"]
    pa_stats = [StatDef("pull_air", "pull_air", "one", K_PULL_AIR)]
    blk = asof_window_features(bev, q, "batter", pa_stats, PULL_AIR_WINDOWS,
                               "p2_", seq_col="seq")
    for w in PULL_AIR_WINDOWS:
        out[f"p2_pull_air_{w}"] = blk[f"p2_pull_air_{w}"].to_numpy()
    split = {}
    for hand in ("L", "R"):
        sub = bev[bev["p_throws"] == hand]
        split[hand] = asof_window_features(
            sub, q, "batter", pa_stats, PULL_AIR_WINDOWS, "p2h_",
            seq_col="seq", k_multiplier=config.PLATOON_K_MULTIPLIER)
    is_l = (slate["starter_hand"] == "L").to_numpy()
    for w in PULL_AIR_WINDOWS:
        out[f"p2h_pull_air_{w}"] = np.where(
            is_l, split["L"][f"p2h_pull_air_{w}"].to_numpy(),
            split["R"][f"p2h_pull_air_{w}"].to_numpy())

    # (c) fly-ball EV mean + p90 within BBE windows
    ev_stats = [StatDef("fb_ev", "fb_ev_v", "fb_tracked", K_FB_EV),
                StatDef("fb_ev_sq", "fb_ev_sq", "fb_tracked", K_FB_EV)]
    blk = asof_window_features(bev, q, "batter", ev_stats, FB_EV_WINDOWS,
                               "p2_", seq_col="seq")
    for w in FB_EV_WINDOWS:
        m = blk[f"p2_fb_ev_{w}"].to_numpy()
        m2 = blk[f"p2_fb_ev_sq_{w}"].to_numpy()
        out[f"p2_fb_ev_{w}"] = m
        out[f"p2_fb_ev_{w}_n"] = blk[f"p2_fb_ev_{w}_n"].to_numpy()
        out[f"p2_fb_ev_p90_{w}"] = m + Z90 * np.sqrt(np.maximum(m2 - m * m, 0.0))

    # (d) squared-up per tracked swing (NaN before bat tracking)
    sev = streams["swing"]
    if sev is not None and len(sev):
        squp_stats = [StatDef("squp", "squp", "one", K_SQUP)]
        blk = asof_window_features(sev, q, "batter", squp_stats, SQUP_WINDOWS,
                                   "p2_", seq_col="seq")
        pre_bt = (slate["ts"] < BAT_TRACKING_TS).to_numpy()
        for w in SQUP_WINDOWS:
            out[f"p2_squp_{w}"] = np.where(pre_bt, np.nan,
                                           blk[f"p2_squp_{w}"].to_numpy())
            out[f"p2_squp_{w}_n"] = np.where(pre_bt, np.nan,
                                             blk[f"p2_squp_{w}_n"].to_numpy())
    else:
        for w in SQUP_WINDOWS:
            out[f"p2_squp_{w}"] = np.nan
            out[f"p2_squp_{w}_n"] = np.nan

    # (e) batter age
    bd = streams["birthdates"]
    m = slate[["batter", "official_date"]].merge(bd, on="batter", how="left")
    age = ((pd.to_datetime(m["official_date"])
            - pd.to_datetime(m["birth_date"])).dt.days / 365.25)
    out["p2_batter_age"] = age.to_numpy()

    assert set(out.columns) == set(KEY_COLS + FEATURE_COLS)
    out = out[KEY_COLS + FEATURE_COLS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    log.info("phase2 season %s: %d rows x %d feature cols", season, len(out),
             len(FEATURE_COLS))
    return out_path


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
        if slate_path(s).exists()
    ]
    all_batters: set[int] = set()
    for s in seasons:
        all_batters |= set(pd.read_parquet(
            slate_path(s), columns=["batter"])["batter"].unique().tolist())
    streams = {
        "park": park_stream(),
        "bbe": bbe_stream(),
        "swing": swing_stream(),
        "birthdates": birthdates(sorted(all_batters)),
    }
    log.info("phase2 streams: park %d BBE, bbe %d, swings %d, birthdates %d",
             len(streams["park"][0]), len(streams["bbe"]),
             len(streams["swing"]), len(streams["birthdates"]))
    for season in seasons:
        build_season(season, streams, force=force)


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
