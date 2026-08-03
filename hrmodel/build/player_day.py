"""As-of batter & pitcher feature store.

Builds event streams from the PA table (+ xHR scores + schedule game times)
and computes strictly-before-first-pitch rolling features via the generic
engine in :mod:`hrmodel.build.asof`.

Event timestamp = the game's scheduled first pitch (UTC) from the MLB
schedule. Every PA of a game carries that game's timestamp, and feature
queries use the same timestamp with strict inequality — so a row can never
see its own game, while game 1 of a doubleheader (earlier first pitch) is
visible to game 2.

Outputs are computed on demand for a query set (batter, ts) / (pitcher, ts)
and cached by the slate builder; the event frames themselves are cached to
``data/features/``.

Feature families (see config for windows & shrinkage constants):
- Batter PA-window stats (last 100/250/750 PA): hr_per_pa, iso, bb_rate,
  k_rate, swing_rate, swstr_rate, avg_bat_speed, fast_swing_rate.
- Batter BBE-window stats (last 30/100/400 BBE): barrel_rate,
  pulled_barrel_rate, hard_hit_rate, sweet_spot_rate, fb_rate,
  avg_launch_angle, avg_ev, ev_p90 (normal approx from shrunk first two
  moments — exact rolling quantiles are not cumsum-able; documented),
  xwobacon, xhr_per_bbe.
- Platoon splits: same stats vs LHP / vs RHP with doubled shrinkage k;
  the slate joins the split matching the opposing starter's hand.
- Pitcher BF-window stats (last 100/400/1200 BF): k, bb, swstr,
  hr_per_pa_allowed (k=500), gb_rate, barrel/hard-hit/fb/xwobacon/xhr
  allowed (BBE-denominated within the BF window), splits vs batter side.
- Pitcher game-stream: days_rest, expected_bf (shrunk mean BF over last 10
  starts), is_starter_role, fastball velo last 3 starts vs last 30 days +
  decline, arsenal usage fractions over trailing 365 days.
- Previous-season values for every rate.

Bat-tracking stats exist only from 2023 ASB; earlier queries get NaN-free
league-shrunk values with n=0 (the model sees the n columns).
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from hrmodel import config
from hrmodel.build.asof import (
    StatDef,
    asof_day_window,
    asof_window_features,
    prev_season_rates,
)
from hrmodel.build.pa import pa_path

log = logging.getLogger(__name__)

EVENTS_DIR = config.FEATURES_DIR / "events"
Z90 = 1.2816  # 90th-percentile z under normal approx

K = config.SHRINKAGE_K

BATTER_PA_STATS = [
    StatDef("hr_per_pa", "is_hr", "one", K["hr_per_pa"]),
    StatDef("iso", "iso_tb", "is_ab", K["iso"]),
    StatDef("bb_rate", "is_bb", "one", K["bb_rate"]),
    StatDef("k_rate", "is_k", "one", K["k_rate"]),
    StatDef("swing_rate", "n_swings", "n_pitches", K["swing_rate"]),
    StatDef("swstr_rate", "n_whiffs", "n_swings", K["swstr_rate"]),
    StatDef("avg_bat_speed", "bat_speed_v", "has_bat_speed", K["fast_swing_rate"]),
    StatDef("fast_swing_rate", "is_fast_swing", "has_bat_speed", K["fast_swing_rate"]),
]

BATTER_BBE_STATS = [
    StatDef("barrel_rate", "is_barrel", "tracked", K["barrel_rate"]),
    StatDef("pulled_barrel_rate", "is_pulled_barrel", "tracked", K["pulled_barrel_rate"]),
    StatDef("hard_hit_rate", "is_hard_hit", "tracked", K["hard_hit_rate"]),
    StatDef("sweet_spot_rate", "is_sweet_spot", "tracked", K["sweet_spot_rate"]),
    StatDef("fb_rate", "is_fb", "one", K["fb_rate"]),
    StatDef("avg_launch_angle", "la_v", "tracked_la", K["barrel_rate"]),
    StatDef("avg_ev", "ev_v", "tracked", K["barrel_rate"]),
    StatDef("avg_ev_sq", "ev_sq", "tracked", K["barrel_rate"]),
    StatDef("xwobacon", "xwoba_v", "has_xwoba", K["xwobacon"]),
    StatDef("xhr_per_bbe", "xhr_v", "one", K["xhr_per_bbe"]),
]

PITCHER_STATS = [
    StatDef("k_rate", "is_k", "one", K["k_rate"]),
    StatDef("bb_rate", "is_bb", "one", K["bb_rate"]),
    StatDef("swstr_rate", "n_whiffs", "n_swings", K["swstr_rate"]),
    StatDef("hr_per_pa_allowed", "is_hr", "one", K["hr_per_pa_allowed"]),
    StatDef("gb_rate", "is_gb", "is_bbe", K["gb_rate"]),
    StatDef("barrel_rate_allowed", "is_barrel", "tracked", K["barrel_rate"]),
    StatDef("hard_hit_allowed", "is_hard_hit", "tracked", K["hard_hit_rate"]),
    StatDef("fb_rate_allowed", "is_fb", "is_bbe", K["fb_rate"]),
    StatDef("xwobacon_allowed", "xwoba_v", "has_xwoba", K["xwobacon"]),
    StatDef("xhr_per_bbe_allowed", "xhr_v", "is_bbe", K["xhr_per_bbe"]),
]

PITCH_CLASSES = {
    "ff": ("FF", "FA"),
    "si": ("SI", "FT"),
    "ct": ("FC",),
    "sl": ("SL", "ST", "SV"),
    "cb": ("CU", "KC", "CS", "SC"),
    "ch": ("CH", "EP"),
    "sp": ("FS", "FO"),
}
CLASS3 = {  # 3-way grouping for batter damage-by-class (Savant-style)
    "fast": ("FF", "FA", "SI", "FT", "FC"),
    "break": ("SL", "ST", "SV", "CU", "KC", "CS", "SC"),
    "off": ("CH", "FS", "FO", "EP", "KN"),
}


# ---------------------------------------------------------------------------
# Shared inputs
# ---------------------------------------------------------------------------
def _seasons_with_pa() -> list[int]:
    return [s for s in range(config.FIRST_SEASON, config.current_season() + 1)
            if pa_path(s).exists()]


def game_index() -> pd.DataFrame:
    """game_pk -> ts (UTC first pitch), season, venue, teams, starters."""
    frames = []
    for d in sorted(config.SCHEDULE_DIR.glob("season=*/games.parquet")):
        frames.append(pd.read_parquet(d))
    g = pd.concat(frames, ignore_index=True).drop_duplicates("game_pk")
    g["ts"] = pd.to_datetime(g["game_datetime_utc"], utc=True)
    return g


def load_pa_with_xhr(columns: list[str] | None = None) -> pd.DataFrame:
    """PA table for all built seasons, joined with per-BBE xhr scores and
    the game timestamp."""
    paths = [str(pa_path(s)) for s in _seasons_with_pa()]
    con = duckdb.connect()
    xhr_path = config.INTERIM_DIR / "xhr" / "bbe_scores.parquet"
    xhr_join = (
        f"LEFT JOIN read_parquet('{xhr_path}') x USING (game_pk, at_bat_number)"
        if xhr_path.exists() else ""
    )
    xhr_col = "x.xhr" if xhr_join else "CAST(NULL AS DOUBLE)"
    df = con.execute(
        f"""
        SELECT p.*, {xhr_col} AS xhr
        FROM read_parquet({paths}) p
        {xhr_join}
        """
    ).df()
    games = game_index()[["game_pk", "ts"]]
    df = df.merge(games, on="game_pk", how="inner")
    return df


def _add_atoms(pa: pd.DataFrame) -> pd.DataFrame:
    """Attach numerator/denominator atom columns used by the stat defs."""
    df = pa
    df["one"] = 1.0
    df["is_hr"] = (df["outcome"] == "HR").astype(float)
    df["is_bb"] = (df["outcome"] == "BB").astype(float)
    df["is_k"] = (df["outcome"] == "K").astype(float)
    # AB approx: exclude walks/HBP/other and sacrifices
    sac = df["events"].isin(["sac_fly", "sac_bunt", "sac_fly_double_play",
                             "sac_bunt_double_play"])
    df["is_ab"] = (df["outcome"].isin(["hit", "HR", "K", "out"]) & ~sac).astype(float)
    tb_extra = df["events"].map({"double": 1.0, "triple": 2.0, "home_run": 3.0})
    df["iso_tb"] = tb_extra.fillna(0.0)
    df["is_bbe"] = df["is_bbe"].astype(float)
    df["tracked"] = df["is_tracked_bbe"].astype(float)
    df["is_gb"] = (df["bb_type"] == "ground_ball").astype(float)
    for flag in ("is_barrel", "is_hard_hit", "is_sweet_spot", "is_fb",
                 "is_pulled_barrel"):
        df[flag] = df[flag].astype(float)
    df["has_bat_speed"] = df["avg_bat_speed"].notna().astype(float)
    df["bat_speed_v"] = df["avg_bat_speed"].fillna(0.0)
    df["is_fast_swing"] = ((df["avg_bat_speed"] >= 75).fillna(False)).astype(float)
    df["tracked_la"] = df["launch_angle"].notna().astype(float) * df["is_bbe"]
    df["la_v"] = np.where(df["is_bbe"] > 0, df["launch_angle"], np.nan)
    df["la_v"] = df["la_v"].fillna(0.0)
    df["ev_v"] = np.where(df["tracked"] > 0, df["launch_speed"], 0.0)
    df["ev_sq"] = df["ev_v"] ** 2
    df["has_xwoba"] = (df["estimated_woba_using_speedangle"].notna()
                       & (df["is_bbe"] > 0)).astype(float)
    df["xwoba_v"] = np.where(df["has_xwoba"] > 0,
                             df["estimated_woba_using_speedangle"], 0.0)
    df["xhr_v"] = np.where(df["is_bbe"] > 0, df["xhr"], 0.0)
    df["xhr_v"] = df["xhr_v"].astype(float)
    # if xhr scores are not built yet, xhr_v is NaN -> zero-fill (stat will
    # be pure league prior until Stage 4 runs)
    df["xhr_v"] = df["xhr_v"].fillna(0.0)
    return df


_ATOM_COLS = [
    "one", "is_hr", "is_bb", "is_k", "is_ab", "iso_tb", "is_bbe", "tracked",
    "is_gb", "is_barrel", "is_hard_hit", "is_sweet_spot", "is_fb",
    "is_pulled_barrel", "has_bat_speed", "bat_speed_v", "is_fast_swing",
    "tracked_la", "la_v", "ev_v", "ev_sq", "has_xwoba", "xwoba_v", "xhr_v",
    "n_swings", "n_whiffs", "n_pitches",
]


def adjust_event_ts(df: pd.DataFrame, actual_date: pd.Series) -> pd.DataFrame:
    """Re-stamp events whose ACTUAL play date is after the scheduled UTC
    day (suspended/postponed games keep their original gameDate in the
    schedule API). Such events get ts = actual_date + 36h (next-day noon
    UTC): conservative — visible only from the following day — closing
    the leak where a makeup game's PAs, stamped at the original date,
    entered windows of games played in between.
    """
    actual = pd.to_datetime(actual_date).dt.tz_localize("UTC")
    late = actual > df["ts"].dt.normalize()
    if late.any():
        df = df.copy()
        df.loc[late, "ts"] = actual[late] + pd.Timedelta(hours=36)
        log.info("adjust_event_ts: re-stamped %d events from %d "
                 "suspended/postponed games", int(late.sum()),
                 df.loc[late, "game_pk"].nunique())
    return df


def game_actual_max_date() -> pd.DataFrame:
    """game_pk -> max actual statcast play date, from the PA tables."""
    paths = [str(pa_path(s)) for s in _seasons_with_pa()]
    con = duckdb.connect()
    return con.execute(
        f"SELECT game_pk, MAX(game_date) AS actual_date "
        f"FROM read_parquet({paths}) GROUP BY 1"
    ).df()


def batter_events(force: bool = False) -> pd.DataFrame:
    """Cached per-PA batter event stream with atoms (ts leak-adjusted).

    Rebuilds SEASON-BY-SEASON with incremental parquet writes: the old
    all-seasons-at-once materialization peaked at several GB and swapped
    the machine under memory pressure (2026-08-02 ops fix). The stream is
    written to a ``.tmp`` file and atomically renamed, so a killed rebuild
    can never leave a partial cache behind.
    """
    import os

    import pyarrow as pyar
    import pyarrow.parquet as pq

    path = EVENTS_DIR / "batter_events.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    seasons = _seasons_with_pa()
    games = game_index()[["game_pk", "ts"]]
    xhr_path = config.INTERIM_DIR / "xhr" / "bbe_scores.parquet"
    keep = ["batter", "pitcher", "game_pk", "at_bat_number", "ts", "season",
            "stand", "p_throws", "home_flag"] + _ATOM_COLS
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    con = duckdb.connect()
    writer, schema, total = None, None, 0
    try:
        for i, season in enumerate(seasons, 1):
            if xhr_path.exists():
                df = con.execute(
                    f"""
                    SELECT p.*, x.xhr
                    FROM read_parquet('{pa_path(season)}') p
                    LEFT JOIN read_parquet('{xhr_path}') x
                      USING (game_pk, at_bat_number)
                    """).df()
            else:
                df = con.execute(
                    f"SELECT p.*, CAST(NULL AS DOUBLE) AS xhr "
                    f"FROM read_parquet('{pa_path(season)}') p").df()
            df = df.merge(games, on="game_pk", how="inner")
            df = _add_atoms(df)
            df = adjust_event_ts(df, df["game_date"])
            df = df[keep].rename(columns={"at_bat_number": "seq"})
            tbl = pyar.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                schema = tbl.schema
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            else:
                tbl = tbl.cast(schema)
            writer.write_table(tbl)
            total += len(df)
            log.info("batter_events rebuild: season %s written "
                     "(%d PAs; %d total; %d/%d seasons)", season, len(df),
                     total, i, len(seasons))
            del df, tbl
    finally:
        if writer is not None:
            writer.close()
    os.replace(tmp, path)
    log.info("batter_events rebuild: %d PAs -> %s", total, path)
    return pd.read_parquet(path)


def _ev_p90(out: pd.DataFrame, prefix: str, windows: tuple[int, ...]) -> None:
    """Replace avg_ev_sq columns with a normal-approx rolling EV p90."""
    for w in windows:
        m = out[f"{prefix}avg_ev_{w}"]
        m2 = out[f"{prefix}avg_ev_sq_{w}"]
        sd = np.sqrt(np.maximum(m2 - m * m, 0.0))
        out[f"{prefix}ev_p90_{w}"] = m + Z90 * sd
        out.drop(columns=[f"{prefix}avg_ev_sq_{w}", f"{prefix}avg_ev_sq_{w}_n"],
                 inplace=True)
    if f"{prefix}avg_ev_sq_prev" in out.columns:
        m = out[f"{prefix}avg_ev_prev"]
        m2 = out[f"{prefix}avg_ev_sq_prev"]
        out[f"{prefix}ev_p90_prev"] = m + Z90 * np.sqrt(np.maximum(m2 - m * m, 0.0))
        out.drop(columns=[c for c in (f"{prefix}avg_ev_sq_prev",
                                      f"{prefix}avg_ev_sq_prev_n") if c in out],
                 inplace=True)


def batter_features(queries: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full batter block for queries [batter, ts, season, opp_hand].

    Emits overall features (``b_``) and the platoon split vs the opposing
    starter's hand (``bh_``, chosen per-row from vsL/vsR runs; doubled k).
    """
    ev = events if events is not None else batter_events()
    q = queries.rename(columns={"batter": "ent"})
    ev = ev.rename(columns={"batter": "ent"})
    bbe_ev = ev[ev["is_bbe"] > 0]

    blocks = [
        asof_window_features(ev, q, "ent", BATTER_PA_STATS,
                             config.BATTER_PA_WINDOWS, "b_", seq_col="seq",
                             emit_career="career_pa"),
        asof_window_features(bbe_ev, q, "ent", BATTER_BBE_STATS,
                             config.BATTER_BBE_WINDOWS, "b_", seq_col="seq",
                             emit_career="career_bbe"),
        prev_season_rates(ev, q, "ent", BATTER_PA_STATS, "b_"),
        prev_season_rates(bbe_ev, q, "ent", BATTER_BBE_STATS, "b_"),
    ]
    # platoon splits, selected by opp hand per row
    split_blocks: dict[str, list[pd.DataFrame]] = {}
    for hand in ("L", "R"):
        sub = ev[ev["p_throws"] == hand]
        sub_bbe = sub[sub["is_bbe"] > 0]
        split_blocks[hand] = [
            asof_window_features(sub, q, "ent", BATTER_PA_STATS,
                                 config.BATTER_PA_WINDOWS, "bh_", seq_col="seq",
                                 k_multiplier=config.PLATOON_K_MULTIPLIER),
            asof_window_features(sub_bbe, q, "ent", BATTER_BBE_STATS,
                                 config.BATTER_BBE_WINDOWS, "bh_", seq_col="seq",
                                 k_multiplier=config.PLATOON_K_MULTIPLIER),
        ]
    vsl = pd.concat(split_blocks["L"], axis=1)
    vsr = pd.concat(split_blocks["R"], axis=1)
    is_l = (queries["opp_hand"] == "L").to_numpy()
    picked = pd.DataFrame(
        np.where(is_l[:, None], vsl.to_numpy(), vsr.to_numpy()),
        columns=vsl.columns, index=queries.index,
    )
    out = pd.concat(blocks + [picked], axis=1)
    _ev_p90(out, "b_", config.BATTER_BBE_WINDOWS)
    _ev_p90(out, "bh_", config.BATTER_BBE_WINDOWS)
    return out


def pitcher_features(queries: pd.DataFrame, events: pd.DataFrame | None = None,
                     prefix: str = "p_") -> pd.DataFrame:
    """Pitcher block for queries [pitcher, ts, season, opp_side].

    ``opp_side`` ('L'/'R') selects the split vs batter side (``{prefix}h_``).
    Pass opp_side='X' to skip split selection cheaply (bullpen aggregates).
    """
    ev = events if events is not None else batter_events()
    ev = ev.rename(columns={"pitcher": "ent"})
    q = queries.rename(columns={"pitcher": "ent"})
    blocks = [
        asof_window_features(ev, q, "ent", PITCHER_STATS,
                             config.PITCHER_BF_WINDOWS, prefix, seq_col="seq",
                             emit_career="career_bf"),
        prev_season_rates(ev, q, "ent", PITCHER_STATS, prefix),
    ]
    if (queries.get("opp_side") is not None) and (queries["opp_side"] != "X").any():
        split = {}
        for side in ("L", "R"):
            sub = ev[ev["stand"] == side]
            split[side] = asof_window_features(
                sub, q, "ent", PITCHER_STATS, config.PITCHER_BF_WINDOWS,
                f"{prefix}h_", seq_col="seq",
                k_multiplier=config.PLATOON_K_MULTIPLIER)
        is_l = (queries["opp_side"] == "L").to_numpy()
        picked = pd.DataFrame(
            np.where(is_l[:, None], split["L"].to_numpy(), split["R"].to_numpy()),
            columns=split["L"].columns, index=queries.index)
        blocks.append(picked)
    return pd.concat(blocks, axis=1)


# ---------------------------------------------------------------------------
# Pitcher game-level stream (velo, rest, expected BF, arsenal usage)
# ---------------------------------------------------------------------------
def pitcher_game_events(force: bool = False) -> pd.DataFrame:
    """Per (pitcher, game): pitch counts by class, FF velo, BF, is_start.

    Two-level cache: the expensive raw-pitch aggregation is cached
    separately (``_raw``) from the final artifact, so schedule/timestamp
    changes only re-run the cheap merge step, not the multi-hour scan.
    ``force`` rebuilds the merge; delete the raw file to force a re-scan.
    """
    path = EVENTS_DIR / "pitcher_games.parquet"
    raw_path = EVENTS_DIR / "pitcher_games_raw.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    if raw_path.exists():
        df = pd.read_parquet(raw_path)
        return _finish_pitcher_games(df, path)
    if path.exists():
        # migrate: derive the raw layer from a previously built artifact
        old = pd.read_parquet(path)
        raw = old.drop(columns=[c for c in ("is_start", "bf", "ts", "season",
                                            "one_g") if c in old.columns])
        raw.to_parquet(raw_path, index=False)
        return _finish_pitcher_games(raw, path)
    con = duckdb.connect()
    class_sql = ", ".join(
        f"SUM(CASE WHEN pitch_type IN ({', '.join(repr(t) for t in types)}) "
        f"THEN 1 ELSE 0 END)::DOUBLE AS n_{name}"
        for name, types in PITCH_CLASSES.items()
    )
    globs = [str(config.STATCAST_DIR / f"season={s}" / "date=*.parquet")
             for s in _seasons_with_pa()]
    df = con.execute(
        f"""
        SELECT pitcher, game_pk,
               COUNT(*)::DOUBLE AS n_pitches_g,
               {class_sql},
               SUM(CASE WHEN pitch_type IN ('FF','FA','SI','FT')
                        THEN release_speed ELSE 0 END)::DOUBLE AS fb_velo_sum,
               SUM(CASE WHEN pitch_type IN ('FF','FA','SI','FT')
                        AND release_speed IS NOT NULL
                        THEN 1 ELSE 0 END)::DOUBLE AS fb_velo_n
        FROM read_parquet({globs}, union_by_name=true)
        WHERE game_type IN ('R','F','D','L','W')
        GROUP BY pitcher, game_pk
        """
    ).df()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    return _finish_pitcher_games(df, path)


def _finish_pitcher_games(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Cheap merge layer: boxscore BF/starter flags + game ts + leak fix."""
    apps = pd.concat(
        [pd.read_parquet(p) for p in
         sorted(config.SCHEDULE_DIR.glob("season=*/pitcher_appearances.parquet"))],
        ignore_index=True,
    )[["game_pk", "pitcher_id", "is_starter", "batters_faced"]]
    df = df.merge(apps, left_on=["pitcher", "game_pk"],
                  right_on=["pitcher_id", "game_pk"], how="left")
    df["is_start"] = df["is_starter"].fillna(False).astype(float)
    df["bf"] = df["batters_faced"].astype(float)
    df["bf"] = df["bf"].fillna(0.0)
    games = game_index()[["game_pk", "ts", "season"]]
    df = df.merge(games, on="game_pk", how="inner")
    df["one_g"] = 1.0
    df = df.drop(columns=["pitcher_id", "is_starter", "batters_faced"])
    # leak fix for suspended/postponed games (per-game max actual date)
    df = df.merge(game_actual_max_date(), on="game_pk", how="left")
    df = adjust_event_ts(df, df["actual_date"].fillna(df["ts"].dt.date))
    df = df.drop(columns=["actual_date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


LEAGUE_BF_PER_START = 22.0  # shrink target for expected_bf


def pitcher_game_features(queries: pd.DataFrame) -> pd.DataFrame:
    """days_rest, expected_bf, is_starter_role, velo trend, arsenal usage."""
    ev = pitcher_game_events().rename(columns={"pitcher": "ent"})
    q = queries.rename(columns={"pitcher": "ent"})
    starts = ev[ev["is_start"] > 0]

    # last-10-starts BF (shrunk), last-10-appearances start share
    bf_stat = [StatDef("bf_per_start", "bf", "one_g", 3.0)]
    role_stat = [StatDef("start_share", "is_start", "one_g", 2.0)]
    velo_stat = [StatDef("fb_velo", "fb_velo_sum", "fb_velo_n", 20.0)]
    f_bf = asof_window_features(starts, q, "ent", bf_stat, (10,), "pg_",
                                seq_col=None, emit_career="career_starts")
    f_role = asof_window_features(ev, q, "ent", role_stat, (10,), "pg_")
    f_v3 = asof_window_features(starts, q, "ent", velo_stat, (3,), "pg_l3_")
    f_v30 = asof_day_window(ev, q, "ent", ["fb_velo_sum", "fb_velo_n"], 30, "pg_")

    usage_cols = [f"n_{c}" for c in PITCH_CLASSES] + ["n_pitches_g"]
    f_usage = asof_day_window(ev, q, "ent", usage_cols, 365, "pg_")

    # days rest: time since previous appearance
    lookup = ev.sort_values(["ent", "ts"])[["ent", "ts"]].copy()
    lookup["prev_ts"] = lookup["ts"]
    qq = q[["ent", "ts"]].copy()
    qq["_qorder"] = np.arange(len(qq))
    m = pd.merge_asof(qq.sort_values("ts"), lookup.sort_values("ts"),
                      on="ts", by="ent", allow_exact_matches=False,
                      ).sort_values("_qorder")
    prev = pd.to_datetime(m["prev_ts"], utc=True, errors="coerce")
    qts = pd.to_datetime(pd.Series(q["ts"].to_numpy()), utc=True)
    days_rest = ((qts.to_numpy() - prev.to_numpy())
                 / np.timedelta64(1, "D")).astype(float)

    out = pd.concat([f_bf, f_role, f_v3, f_v30, f_usage], axis=1)
    out.index = queries.index
    out["pg_days_rest"] = np.clip(np.nan_to_num(days_rest, nan=30.0), 0, 30)
    out["pg_expected_bf"] = out.pop("pg_bf_per_start_10")
    out["pg_is_starter_role"] = (out.pop("pg_start_share_10") >= 0.6).astype(int)
    out["pg_velo_l3"] = out.pop("pg_l3_fb_velo_3")
    v30 = out.pop("pg_fb_velo_sum_30d") / out.pop("pg_fb_velo_n_30d").replace(0, np.nan)
    out["pg_velo_30d"] = v30.fillna(out["pg_velo_l3"])
    out["pg_velo_decline"] = out["pg_velo_l3"] - out["pg_velo_30d"]
    tot = out.pop("pg_n_pitches_g_365d").replace(0, np.nan)
    for c in PITCH_CLASSES:
        out[f"pg_usage_{c}"] = (out.pop(f"pg_n_{c}_365d") / tot).fillna(0.0)
    drop = [c for c in out.columns if c.endswith("_n") and c.startswith(("pg_l3_", "pg_bf", "pg_start"))]
    out = out.drop(columns=drop, errors="ignore")
    return out


# ---------------------------------------------------------------------------
# Handedness lookups
# ---------------------------------------------------------------------------
def player_hands() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(batter side vs L/R pitchers, pitcher throwing hand), from PA data.

    Uses each player's full history (mode). Handedness is static identity
    information, not performance — using the full sample is not leakage.
    """
    ev = batter_events()[["batter", "pitcher", "stand", "p_throws"]]
    bat = (ev.groupby(["batter", "p_throws"])["stand"]
           .agg(lambda s: s.mode().iat[0]).unstack())
    bat.columns = [f"side_vs_{c}" for c in bat.columns]
    bat = bat.reset_index()
    pit = (ev.groupby("pitcher")["p_throws"]
           .agg(lambda s: s.mode().iat[0]).rename("throws").reset_index())
    return bat, pit
