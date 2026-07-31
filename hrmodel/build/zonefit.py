"""Zone fit & arsenal fit matchup features.

Arsenal fit
-----------
Batter's shrunk damage/whiff profile BY PITCH CLASS (fastball / breaking /
offspeed) dot-producted with the opposing starter's usage vector:
``arsenal_fit_xwobacon = sum_c usage_c * batter_xwobacon_c`` and likewise
for whiff rate. Batter per-class stats are as-of count-windows over the
batter's last N game-class aggregates (engine from :mod:`asof`; window of
150 game-rows per class ~ one season — a count-window stand-in for the
spec's "trailing 750 PA", chosen so the same leakage-safe engine applies;
documented deviation). Usage comes from the pitcher game stream (trailing
365 days, computed in player_day).

Zone fit
--------
7x7 grid over the extended zone: ``plate_x`` in [-1.5, 1.5] ft,
``z_norm = (plate_z - sz_bot)/(sz_top - sz_bot)`` in [-0.5, 1.5], values
clipped into edge cells. For each calendar month M:

- Batter damage surface (per pitcher hand): shrunk mean xHR **per swing**
  per cell over the trailing 24 months ENDING AT MONTH M-1 (never the
  current month — surfaces are refreshed monthly, so using data through
  the previous month end is what makes the monthly precompute leakage-free;
  staleness of up to ~4 weeks is the documented tradeoff). Non-contact
  swings contribute 0 damage. Cells are shrunk toward the league per-cell
  mean (same trailing window), then Gaussian-smoothed (sigma ~0.9 cells) —
  raw cell means are noise.
- Pitcher location distribution (per batter side): fraction of pitches per
  cell over the trailing 12 months ending at M-1.
- ``zone_fit = sum_cells(pitcher_freq * batter_damage)``.

Inputs: raw statcast pitches + xHR BBE scores. Cell tables cached to
``data/features/zone/``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from hrmodel import config
from hrmodel.build.asof import StatDef, asof_window_features
from hrmodel.build.pa import pa_path

log = logging.getLogger(__name__)

ZONE_DIR = config.FEATURES_DIR / "zone"
N = config.ZONE_GRID_N
N_CELLS = N * N
DAMAGE_K = 25.0          # swings of shrinkage per cell
BATTER_WINDOW_MONTHS = 24
PITCHER_WINDOW_MONTHS = 12
MIN_SWINGS = 0           # rookies fall back to league surface via shrinkage

SWING_DESCRIPTIONS = (
    "foul", "foul_tip", "hit_into_play", "swinging_strike",
    "swinging_strike_blocked", "foul_bunt", "missed_bunt", "bunt_foul_tip",
    "hit_into_play_no_out", "hit_into_play_score",
)

CLASS3_SQL = {
    "fast": ("FF", "FA", "SI", "FT", "FC"),
    "break": ("SL", "ST", "SV", "CU", "KC", "CS", "SC"),
    "off": ("CH", "FS", "FO", "EP", "KN"),
}


def _seasons() -> list[int]:
    return [s for s in range(config.FIRST_SEASON, config.current_season() + 1)
            if pa_path(s).exists()]


def _globs() -> list[str]:
    return [str(config.STATCAST_DIR / f"season={s}" / "date=*.parquet")
            for s in _seasons()]


def _ym_expr(col: str = "game_date") -> str:
    return (f"(year(CAST({col} AS DATE)) * 12 "
            f"+ month(CAST({col} AS DATE)) - 1)")


def _cell_sql() -> str:
    x0, x1 = config.ZONE_X_RANGE
    z0, z1 = config.ZONE_Z_RANGE
    return f"""
      (LEAST({N - 1}, GREATEST(0, CAST(floor((
          (plate_z - sz_bot) / NULLIF(sz_top - sz_bot, 0) - {z0}
        ) / {(z1 - z0)} * {N}) AS INT))) * {N}
       + LEAST({N - 1}, GREATEST(0, CAST(floor(
          (plate_x - {x0}) / {(x1 - x0)} * {N}) AS INT))))
    """


# ---------------------------------------------------------------------------
# Cell tables (cached)
# ---------------------------------------------------------------------------
def build_cell_tables(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(batter_cells, pitcher_cells) monthly sparse tables."""
    b_path = ZONE_DIR / "batter_cells.parquet"
    p_path = ZONE_DIR / "pitcher_cells.parquet"
    if b_path.exists() and p_path.exists() and not force:
        return pd.read_parquet(b_path), pd.read_parquet(p_path)
    xhr_path = config.INTERIM_DIR / "xhr" / "bbe_scores.parquet"
    con = duckdb.connect()
    swings = ", ".join(repr(d) for d in SWING_DESCRIPTIONS)
    xhr_select = (
        f"COALESCE(x.xhr, 0.0)" if xhr_path.exists() else "0.0"
    )
    xhr_join = (
        f"LEFT JOIN read_parquet('{xhr_path}') x "
        "ON p.game_pk = x.game_pk AND p.at_bat_number = x.at_bat_number "
        "AND p.description = 'hit_into_play'"
        if xhr_path.exists() else ""
    )
    base = f"""
        FROM read_parquet({_globs()}, union_by_name=true) p
        WHERE p.game_type IN ('R','F','D','L','W')
          AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL
          AND p.sz_top IS NOT NULL AND p.sz_bot IS NOT NULL
          AND p.sz_top > p.sz_bot
    """
    bat = con.execute(f"""
        SELECT p.batter, p.p_throws AS hand, {_ym_expr('p.game_date')} AS ym,
               {_cell_sql()} AS cell,
               COUNT(*)::DOUBLE AS swings,
               SUM({xhr_select})::DOUBLE AS xhr_sum
        {base.replace('WHERE', f'{xhr_join} WHERE')}
          AND p.description IN ({swings})
        GROUP BY 1, 2, 3, 4
    """).df()
    pit = con.execute(f"""
        SELECT p.pitcher, p.stand AS side, {_ym_expr('p.game_date')} AS ym,
               {_cell_sql()} AS cell,
               COUNT(*)::DOUBLE AS pitches
        {base}
        GROUP BY 1, 2, 3, 4
    """).df()
    ZONE_DIR.mkdir(parents=True, exist_ok=True)
    bat.to_parquet(b_path, index=False)
    pit.to_parquet(p_path, index=False)
    log.info("zone cell tables: %d batter rows, %d pitcher rows", len(bat), len(pit))
    return bat, pit


def _surface_for_month(cells: pd.DataFrame, ym: int, months: int,
                       entity: str, val: str, cnt: str) -> pd.DataFrame:
    """Trailing-window per-entity-hand-cell sums for window ending at ym-1."""
    w = cells[(cells["ym"] < ym) & (cells["ym"] >= ym - months)]
    hand_col = "hand" if "hand" in cells.columns else "side"
    g = (w.groupby([entity, hand_col, "cell"])[[cnt] + ([val] if val else [])]
         .sum().reset_index())
    return g


def _smooth_grids(arr: np.ndarray) -> np.ndarray:
    """Gaussian-smooth the last dimension (N_CELLS) as an NxN grid."""
    shp = arr.shape
    grids = arr.reshape(*shp[:-1], N, N)
    sig = [0.0] * (grids.ndim - 2) + [config.ZONE_GAUSS_SIGMA] * 2
    return gaussian_filter(grids, sigma=sig, mode="nearest").reshape(shp)


def zone_fit_features(queries: pd.DataFrame) -> pd.DataFrame:
    """``zone_fit`` for each query row.

    queries: [batter, pitcher, ts, b_side, p_hand] — b_side is the batter's
    side vs this pitcher, p_hand the pitcher's throwing hand.
    """
    bat_cells, pit_cells = build_cell_tables()
    q = queries.copy()
    ts = pd.to_datetime(q["ts"], utc=True)
    q["_ym"] = ts.dt.year * 12 + ts.dt.month - 1
    out = np.full(len(q), np.nan)
    qpos = {qi: i for i, qi in enumerate(q.index)}

    for ym, grp in q.groupby("_ym"):
        bsurf = _surface_for_month(bat_cells, ym, BATTER_WINDOW_MONTHS,
                                   "batter", "xhr_sum", "swings")
        psurf = _surface_for_month(pit_cells, ym, PITCHER_WINDOW_MONTHS,
                                   "pitcher", "", "pitches")
        if bsurf.empty or psurf.empty:
            continue
        for hand in ("L", "R"):
            bh = bsurf[bsurf["hand"] == hand]
            lg_num = np.zeros(N_CELLS)
            lg_den = np.zeros(N_CELLS)
            np.add.at(lg_num, bh["cell"].to_numpy(int), bh["xhr_sum"].to_numpy())
            np.add.at(lg_den, bh["cell"].to_numpy(int), bh["swings"].to_numpy())
            lg_rate = lg_num / np.maximum(lg_den, 1.0)

            sub = grp[grp["p_hand"] == hand]
            if sub.empty:
                continue
            batters = sub["batter"].unique()
            b_idx = {b: i for i, b in enumerate(batters)}
            dmg_num = np.zeros((len(batters), N_CELLS))
            dmg_den = np.zeros((len(batters), N_CELLS))
            bh_own = bh[bh["batter"].isin(b_idx)]
            rows = bh_own["batter"].map(b_idx).to_numpy(int)
            colc = bh_own["cell"].to_numpy(int)
            np.add.at(dmg_num, (rows, colc), bh_own["xhr_sum"].to_numpy())
            np.add.at(dmg_den, (rows, colc), bh_own["swings"].to_numpy())
            damage = (dmg_num + DAMAGE_K * lg_rate[None, :]) / (dmg_den + DAMAGE_K)
            damage = _smooth_grids(damage)

            for side in ("L", "R"):
                ss = sub[sub["b_side"] == side]
                if ss.empty:
                    continue
                ph = psurf[psurf["side"] == side]
                pitchers = ss["pitcher"].unique()
                p_idx = {p: i for i, p in enumerate(pitchers)}
                freq = np.zeros((len(pitchers), N_CELLS))
                ph_own = ph[ph["pitcher"].isin(p_idx)]
                rows = ph_own["pitcher"].map(p_idx).to_numpy(int)
                colc = ph_own["cell"].to_numpy(int)
                np.add.at(freq, (rows, colc), ph_own["pitches"].to_numpy())
                tot = freq.sum(axis=1, keepdims=True)
                # pitchers with no location history: league-average location
                lg_freq = freq.sum(axis=0)
                lg_freq = lg_freq / max(lg_freq.sum(), 1.0)
                freq = np.where(tot > 0, freq / np.maximum(tot, 1.0), lg_freq[None, :])

                bi = ss["batter"].map(b_idx).to_numpy(int)
                pi = ss["pitcher"].map(p_idx).to_numpy(int)
                fit = np.einsum("ij,ij->i", damage[bi], freq[pi])
                for qi, v in zip(ss.index, fit):
                    out[qpos[qi]] = v
    return pd.DataFrame({"zone_fit": out}, index=queries.index)


# ---------------------------------------------------------------------------
# Batter per-class stats (for arsenal fit)
# ---------------------------------------------------------------------------
def batter_class_events(force: bool = False) -> pd.DataFrame:
    """Per (batter, game, class3): swings, whiffs, BBE xwoba/xhr sums.

    Two-level cache like pitcher_game_events: the raw-pitch aggregation
    (``_raw``) is kept separate from the ts-merged artifact so timestamp
    fixes never force the multi-hour scan.
    """
    path = ZONE_DIR / "batter_class_games.parquet"
    raw_path = ZONE_DIR / "batter_class_games_raw.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    if raw_path.exists():
        return _finish_class_events(pd.read_parquet(raw_path), path)
    if path.exists():
        old = pd.read_parquet(path)
        raw = old.drop(columns=[c for c in ("ts", "season") if c in old.columns])
        raw.to_parquet(raw_path, index=False)
        return _finish_class_events(raw, path)
    con = duckdb.connect()
    swings = ", ".join(repr(d) for d in SWING_DESCRIPTIONS)
    cls_case = "CASE " + " ".join(
        f"WHEN pitch_type IN ({', '.join(repr(t) for t in types)}) THEN '{name}'"
        for name, types in CLASS3_SQL.items()
    ) + " ELSE NULL END"
    xhr_path = config.INTERIM_DIR / "xhr" / "bbe_scores.parquet"
    xhr_join = (
        f"LEFT JOIN read_parquet('{xhr_path}') x "
        "ON p.game_pk = x.game_pk AND p.at_bat_number = x.at_bat_number "
        "AND p.description = 'hit_into_play'"
        if xhr_path.exists() else ""
    )
    xhr_val = "COALESCE(x.xhr, 0.0)" if xhr_path.exists() else "0.0"
    df = con.execute(f"""
        SELECT p.batter, p.game_pk, {cls_case} AS cls,
               MIN(p.game_date) AS game_date,
               SUM(CASE WHEN p.description IN ({swings}) THEN 1 ELSE 0 END)::DOUBLE AS swings,
               SUM(CASE WHEN p.description IN ('swinging_strike','swinging_strike_blocked')
                        THEN 1 ELSE 0 END)::DOUBLE AS whiffs,
               SUM(CASE WHEN p.description = 'hit_into_play'
                        AND p.estimated_woba_using_speedangle IS NOT NULL
                        THEN p.estimated_woba_using_speedangle ELSE 0 END)::DOUBLE AS xwoba_sum,
               SUM(CASE WHEN p.description = 'hit_into_play'
                        AND p.estimated_woba_using_speedangle IS NOT NULL
                        THEN 1 ELSE 0 END)::DOUBLE AS xwoba_n,
               SUM({xhr_val})::DOUBLE AS xhr_sum,
               SUM(CASE WHEN p.description = 'hit_into_play' THEN 1 ELSE 0 END)::DOUBLE AS bbe
        FROM read_parquet({_globs()}, union_by_name=true) p
        {xhr_join}
        WHERE p.game_type IN ('R','F','D','L','W') AND ({cls_case}) IS NOT NULL
        GROUP BY 1, 2, 3
    """).df()
    ZONE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    return _finish_class_events(df, path)


def _finish_class_events(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    from hrmodel.build.player_day import (
        adjust_event_ts,
        game_actual_max_date,
        game_index,
    )

    df = df.drop(columns=[c for c in ("ts", "season") if c in df.columns])
    df = df.merge(game_index()[["game_pk", "ts", "season"]], on="game_pk", how="inner")
    # leak fix for suspended/postponed games (per-game max actual date)
    df = df.merge(game_actual_max_date(), on="game_pk", how="left")
    df = adjust_event_ts(df, df["actual_date"].fillna(df["ts"].dt.date))
    df = df.drop(columns=["actual_date", "game_date"], errors="ignore")
    ZONE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


CLASS_WINDOW = 150  # game-class rows ~ one season of games

CLASS_STATS = [
    StatDef("whiff", "whiffs", "swings", 150.0),
    StatDef("xwobacon", "xwoba_sum", "xwoba_n", 60.0),
    StatDef("xhr_bbe", "xhr_sum", "bbe", 40.0),
]


def batter_class_features(queries: pd.DataFrame) -> pd.DataFrame:
    """bcls_{cls}_{stat} as-of features per query [batter, ts]."""
    ev = batter_class_events()
    ev = ev.rename(columns={"batter": "ent"})
    q = queries.rename(columns={"batter": "ent"})
    blocks = []
    for cls in CLASS3_SQL:
        sub = ev[ev["cls"] == cls]
        f = asof_window_features(sub, q, "ent", CLASS_STATS, (CLASS_WINDOW,),
                                 f"bcls_{cls}_", seq_col=None)
        f.columns = [c.replace(f"_{CLASS_WINDOW}", "") for c in f.columns]
        blocks.append(f)
    return pd.concat(blocks, axis=1)


def arsenal_fit(class_feats: pd.DataFrame, usage3: pd.DataFrame) -> pd.DataFrame:
    """Dot-product batter class stats with pitcher 3-class usage.

    usage3: columns u_fast, u_break, u_off aligned to the same index.
    """
    out = pd.DataFrame(index=class_feats.index)
    for stat in ("xwobacon", "whiff", "xhr_bbe"):
        total = np.zeros(len(class_feats))
        for cls in CLASS3_SQL:
            total = total + (usage3[f"u_{cls}"].to_numpy()
                             * class_feats[f"bcls_{cls}_{stat}"].to_numpy())
        out[f"arsenal_fit_{stat}"] = total
    return out
