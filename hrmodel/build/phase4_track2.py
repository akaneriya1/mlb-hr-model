"""Phase 4 Track 2 side-tables — groups W2 (wave-2 bat tracking) and
A3 (AAA priors for thin-history batters). One parquet per season at
``data/features/research/phase4/track2/season=YYYY.parquet``, keyed
(batter, game_pk). Joined onto the slate in study code only.

Group W2 (values from 2024 slate season on; wave-2 fields begin
2024-04-02 in raw statcast — all-NaN before):
- Per-swing event stream: every pitch with a measured ``attack_angle``
  (~all competitive swings), stamped at the game's first pitch (same
  convention as the batter PA stream), windows of the last {100, 400}
  TRACKED SWINGS strictly before first pitch, shrunk toward the
  trailing-365d league mean with k=100:
  ``w2_attack_angle_{100,400}`` (mean), ``w2_ideal_aa_{100,400}``
  (share of swings with attack angle in [5, 20] deg — Savant's ideal
  attack angle definition), ``w2_tilt_{100,400}`` (swing path tilt
  mean), ``w2_attack_dir_{100,400}`` (attack direction mean — verified
  batter-relative in raw data: positive = opposite field for BOTH
  hands, so no mirroring), plus ``_n`` counts.
- ``w2_aa_x_arm``: w2_attack_angle_400 x the opposing starter's
  trailing-365d mean arm angle (same construction as Track 1's
  ``p2t_starter_arm_angle``); NaN if either side missing.

Group A3 (values from 2023 slate season on; AAA statcast begins
2023-03-31):
- AAA BBE stream per batter from ``data/raw/statcast_aaa``; each AAA
  event is stamped game_date + 36h (next-day noon UTC, the repo's
  conservative convention for date-only events), so an AAA game is
  visible only from the following day.
- Windows of the last {100, 400} AAA BBE, shrunk toward the
  trailing-365d AAA league mean: ``a3_barrel_{W}`` (launch_speed_angle
  == 6, k=40), ``a3_hard_hit_{W}`` (EV >= 95, k=40), ``a3_pull_air_{W}``
  (pulled FB+LD share of BBE, pull = spray_signed > 15 deg, k=40),
  ``a3_ev_mean_{W}`` (k=40), ``a3_ev_p90_{W}`` (two-moment normal
  approx, mean + 1.2816 sd), ``a3_hr_bbe_{W}`` (HR per BBE, k=60).
- Thin-history gate: ``a3_mlb_bbe_n`` = career MLB BBE strictly before
  first pitch; ``a3_weight`` = clip(1 - mlb_bbe/200, 0, 1). All a3_
  stat columns are masked to NaN where a3_weight == 0 (the group
  enters the model only for batters with < 200 MLB BBE, weight
  decaying with MLB sample); ``a3_aaa_bbe_n`` = career AAA BBE.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build.asof import StatDef, asof_window_features
from hrmodel.build.pa import PULL_THIRD_DEG, SPRAY_X0, SPRAY_Y0
from hrmodel.build.phase4_track1 import (
    _arm_angle_per_game,
    _starter_arm_angle,
)
from hrmodel.build.player_day import game_index
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

TRACK2_DIR = config.FEATURES_DIR / "research" / "phase4" / "track2"
AAA_DIR = config.RAW_DIR / "statcast_aaa"

W2_FIRST_SEASON = 2024   # wave-2 fields begin 2024-04-02
A3_FIRST_SEASON = 2023   # AAA statcast begins 2023-03-31
SWING_WINDOWS = (100, 400)
AAA_WINDOWS = (100, 400)
MLB_BBE_GATE = 200.0
P90_Z = 1.2816

W2_STATS = ["attack_angle", "ideal_aa", "tilt", "attack_dir"]
A3_STATS = ["barrel", "hard_hit", "pull_air", "ev_mean", "ev_sq", "hr_bbe"]

W2_COLS = ([f"w2_{s}_{w}" for s in W2_STATS for w in SWING_WINDOWS]
           + [f"w2_{s}_{w}_n" for s in W2_STATS for w in SWING_WINDOWS]
           + ["w2_aa_x_arm"])
A3_COLS = ([f"a3_{s}_{w}" for s in
            ("barrel", "hard_hit", "pull_air", "ev_mean", "ev_p90", "hr_bbe")
            for w in AAA_WINDOWS]
           + [f"a3_{s}_{w}_n" for s in ("barrel", "hr_bbe")
              for w in AAA_WINDOWS]
           + ["a3_weight", "a3_mlb_bbe_n", "a3_aaa_bbe_n"])
FEATURE_COLS = W2_COLS + A3_COLS


def track2_path(season: int) -> Path:
    return TRACK2_DIR / f"season={season}.parquet"


# ---------------------------------------------------------------------------
# W2: swing event stream from raw MLB statcast
# ---------------------------------------------------------------------------
def _swing_stream() -> pd.DataFrame:
    import duckdb

    paths = sorted(str(p) for p in
                   config.STATCAST_DIR.glob("season=2*/date=*.parquet")
                   if int(p.parent.name.split("=")[1]) >= W2_FIRST_SEASON)
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT batter, game_pk, at_bat_number, pitch_number,
               attack_angle, swing_path_tilt, attack_direction
        FROM read_parquet({paths}, union_by_name=true)
        WHERE attack_angle IS NOT NULL
        """
    ).df()
    games = game_index()[["game_pk", "ts"]]
    df = df.merge(games, on="game_pk", how="inner")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["seq"] = df["at_bat_number"] * 20 + df["pitch_number"]
    df["one"] = 1.0
    df["aa_v"] = df["attack_angle"].astype(float)
    df["ideal_v"] = df["attack_angle"].between(5, 20).astype(float)
    df["tilt_v"] = df["swing_path_tilt"].astype(float)
    df["ad_v"] = df["attack_direction"].astype(float)
    return df[["batter", "ts", "seq", "one", "aa_v", "ideal_v",
               "tilt_v", "ad_v"]]


W2_STATDEFS = [
    StatDef("attack_angle", "aa_v", "one", 100.0),
    StatDef("ideal_aa", "ideal_v", "one", 100.0),
    StatDef("tilt", "tilt_v", "one", 100.0),
    StatDef("attack_dir", "ad_v", "one", 100.0),
]


# ---------------------------------------------------------------------------
# A3: AAA BBE stream
# ---------------------------------------------------------------------------
def _aaa_bbe_stream() -> pd.DataFrame:
    import duckdb

    paths = sorted(str(p) for p in AAA_DIR.glob("season=*/date=*.parquet"))
    if not paths:
        raise FileNotFoundError("no AAA statcast data stored")
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT batter, game_pk, game_date, at_bat_number, stand,
               launch_speed, launch_angle, launch_speed_angle, bb_type,
               hc_x, hc_y, events
        FROM read_parquet({paths}, union_by_name=true)
        WHERE bb_type IS NOT NULL
        """
    ).df()
    df["ts"] = (pd.to_datetime(df["game_date"]).dt.tz_localize("UTC")
                + pd.Timedelta(hours=36))
    df["seq"] = df["at_bat_number"].fillna(0).astype(int)
    df["one"] = 1.0
    df["tracked"] = df["launch_speed"].notna().astype(float)
    df["is_barrel"] = (df["launch_speed_angle"] == 6).astype(float)
    df["is_hard_hit"] = (df["launch_speed"] >= 95).fillna(False).astype(float)
    spray = np.degrees(np.arctan(
        (df["hc_x"] - SPRAY_X0) / (SPRAY_Y0 - df["hc_y"])))
    spray = spray.where(df["hc_y"] < SPRAY_Y0)
    signed = spray * np.where(df["stand"] == "R", -1.0, 1.0)
    df["is_pull_air"] = ((signed > PULL_THIRD_DEG)
                         & df["bb_type"].isin(["fly_ball", "line_drive"])
                         ).astype(float)
    df["ev_v"] = np.where(df["tracked"] > 0, df["launch_speed"], 0.0)
    df["ev_sq"] = df["ev_v"] ** 2
    df["is_hr"] = (df["events"] == "home_run").astype(float)
    return df[["batter", "ts", "seq", "one", "tracked", "is_barrel",
               "is_hard_hit", "is_pull_air", "ev_v", "ev_sq", "is_hr"]]


A3_STATDEFS = [
    StatDef("barrel", "is_barrel", "tracked", 40.0),
    StatDef("hard_hit", "is_hard_hit", "tracked", 40.0),
    StatDef("pull_air", "is_pull_air", "one", 40.0),
    StatDef("ev_mean", "ev_v", "tracked", 40.0),
    StatDef("ev_sq", "ev_sq", "tracked", 40.0),
    StatDef("hr_bbe", "is_hr", "one", 60.0),
]


def _career_bbe_asof(slate: pd.DataFrame, ev: pd.DataFrame,
                     flag_col: str) -> np.ndarray:
    """Career count of flagged events strictly before each row's ts."""
    e = ev[ev[flag_col] > 0][["batter", "ts"]].copy()
    e["ts"] = pd.to_datetime(e["ts"], utc=True)
    e = e.sort_values(["batter", "ts"], kind="mergesort")
    e["_career"] = e.groupby("batter").cumcount() + 1
    q = slate[["batter"]].copy()
    q["batter"] = q["batter"].astype(np.int64)
    q["ts"] = pd.to_datetime(slate["ts"], utc=True)
    q["_qorder"] = np.arange(len(q))
    m = pd.merge_asof(
        q.sort_values("ts", kind="mergesort"),
        e.sort_values("ts", kind="mergesort"),
        on="ts", by="batter", allow_exact_matches=False,
    ).sort_values("_qorder")
    return m["_career"].fillna(0).to_numpy(np.float64)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def compute_for_slate(slate: pd.DataFrame, swings: pd.DataFrame | None,
                      aaa: pd.DataFrame | None,
                      mlb_ev: pd.DataFrame | None,
                      arm_per_game: pd.DataFrame | None) -> pd.DataFrame:
    """W2+A3 features for an arbitrary slate-shaped frame (needs batter,
    game_pk, ts, starter_id). Used by both the season builders and the
    live predict path (frozen p_track2 shadow). Groups whose input
    streams are None come back all-NaN."""
    out = slate[["batter", "game_pk"]].copy()
    q = slate[["batter", "ts"]].copy()
    q["batter"] = q["batter"].astype(np.int64)
    q["ts"] = pd.to_datetime(q["ts"], utc=True)

    # --- W2 ---
    if swings is not None:
        f = asof_window_features(swings, q, "batter", W2_STATDEFS,
                                 SWING_WINDOWS, "w2_", seq_col="seq")
        for c in f.columns:
            out[c] = f[c].to_numpy()
        # rows with zero tracked swings carry no signal: mask to NaN
        for s in W2_STATS:
            for w in SWING_WINDOWS:
                n = out[f"w2_{s}_{w}_n"].to_numpy()
                out.loc[n == 0, f"w2_{s}_{w}"] = np.nan
        arm = _starter_arm_angle(slate, arm_per_game)
        out["w2_aa_x_arm"] = out["w2_attack_angle_400"].to_numpy() * arm
    else:
        for c in W2_COLS:
            out[c] = np.nan

    # --- A3 ---
    if aaa is not None:
        f = asof_window_features(aaa, q, "batter", A3_STATDEFS,
                                 AAA_WINDOWS, "a3_", seq_col="seq")
        mlb_bbe = _career_bbe_asof(slate, mlb_ev, "is_bbe")
        weight = np.clip(1.0 - mlb_bbe / MLB_BBE_GATE, 0.0, 1.0)
        aaa_career = _career_bbe_asof(slate, aaa.assign(is_bbe=1.0),
                                      "is_bbe")
        gate = weight > 0
        for w in AAA_WINDOWS:
            # two-moment p90 from shrunk mean / mean-of-squares
            mu = f[f"a3_ev_mean_{w}"].to_numpy(np.float64)
            m2 = f[f"a3_ev_sq_{w}"].to_numpy(np.float64)
            sd = np.sqrt(np.maximum(m2 - mu ** 2, 0.0))
            f[f"a3_ev_p90_{w}"] = mu + P90_Z * sd
        for s in ("barrel", "hard_hit", "pull_air", "ev_mean", "ev_p90",
                  "hr_bbe"):
            for w in AAA_WINDOWS:
                v = f[f"a3_{s}_{w}"].to_numpy(np.float64)
                # no AAA history -> no prior; masked outside the gate
                n_aaa = f[f"a3_barrel_{w}_n"].to_numpy(np.float64)
                v = np.where(gate & (n_aaa > 0), v, np.nan)
                out[f"a3_{s}_{w}"] = v
        for s in ("barrel", "hr_bbe"):
            for w in AAA_WINDOWS:
                out[f"a3_{s}_{w}_n"] = np.where(
                    gate, f[f"a3_{s}_{w}_n"].to_numpy(np.float64), np.nan)
        out["a3_weight"] = weight
        out["a3_mlb_bbe_n"] = mlb_bbe
        out["a3_aaa_bbe_n"] = aaa_career
    else:
        for c in A3_COLS:
            out[c] = np.nan
    return out


def build_season(season: int, swings: pd.DataFrame | None,
                 aaa: pd.DataFrame | None, mlb_ev: pd.DataFrame | None,
                 arm_per_game: pd.DataFrame | None) -> pd.DataFrame:
    slate = pd.read_parquet(slate_path(season))
    return compute_for_slate(
        slate,
        swings if season >= W2_FIRST_SEASON else None,
        aaa if season >= A3_FIRST_SEASON else None,
        mlb_ev, arm_per_game)


def build_all(seasons: list[int] | None = None,
              skip_a3: bool = False) -> None:
    seasons = seasons or [s for s in range(config.SLATE_FIRST_SEASON,
                                           config.current_season() + 1)
                          if slate_path(s).exists()]
    need_w2 = any(s >= W2_FIRST_SEASON for s in seasons)
    need_a3 = (not skip_a3) and any(s >= A3_FIRST_SEASON for s in seasons)
    swings = _swing_stream() if need_w2 else None
    aaa = _aaa_bbe_stream() if need_a3 else None
    mlb_ev = pd.read_parquet(
        config.FEATURES_DIR / "events" / "batter_events.parquet",
        columns=["batter", "ts", "is_bbe"]) if need_a3 else None
    arm_per_game = _arm_angle_per_game() if need_w2 else None
    if swings is not None:
        log.info("W2 swing stream: %d tracked swings, %d batters",
                 len(swings), swings["batter"].nunique())
    if aaa is not None:
        log.info("A3 AAA BBE stream: %d BBE, %d batters",
                 len(aaa), aaa["batter"].nunique())
    TRACK2_DIR.mkdir(parents=True, exist_ok=True)
    for s in seasons:
        df = build_season(s, swings, aaa if not skip_a3 else None,
                          mlb_ev, arm_per_game)
        assert not df.duplicated(["batter", "game_pk"]).any()
        df.to_parquet(track2_path(s), index=False)
        log.info("track2 season %s: %d rows -> %s", s, len(df),
                 track2_path(s))


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         skip_a3: bool = typer.Option(False, "--skip-a3")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build_all(list(seasons) if seasons else None, skip_a3=skip_a3)


if __name__ == "__main__":
    app()
