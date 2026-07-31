"""Generic as-of rolling-window feature engine.

Given an event stream (one row per event: entity id, event timestamp,
within-timestamp sequence, numerator/denominator "atom" columns) and a set
of queries (entity id, as-of timestamp), computes count-window aggregates
over the last N events STRICTLY BEFORE the query timestamp, plus
empirical-Bayes-shrunk rates against a trailing-365-day league mean.

This is the leakage-critical primitive: all events at ``ts >= query ts``
are excluded (``merge_asof(..., allow_exact_matches=False)``), so a game's
own PAs (which carry the game's first-pitch timestamp) can never enter the
features of a row for that game, while game 1 of a doubleheader (earlier
first pitch) IS visible to game 2.

No Python loops over events; everything is groupby-cumsum + merge_asof +
numpy indexing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StatDef:
    """A rate stat: ``sum(num_col) / sum(den_col)`` over a window, shrunk
    with constant ``k`` toward the trailing-365d league rate."""

    name: str
    num_col: str
    den_col: str
    k: float


def league_daily_rates(
    events: pd.DataFrame, stats: list[StatDef], ts_col: str = "ts"
) -> pd.DataFrame:
    """Trailing-365-day league rate per stat, per calendar date.

    The window is (date - 365, date - 1]: the query date's own games are
    excluded entirely, which is conservative and avoids intra-day ordering.
    Early dates with < 365 days of history use an expanding window; dates
    before any data fall back to the first available value.
    """
    df = events.copy()
    df["_date"] = pd.to_datetime(df[ts_col]).dt.normalize()
    cols: list[str] = []
    for s in stats:
        cols.extend([s.num_col, s.den_col])
    cols = list(dict.fromkeys(cols))
    daily = df.groupby("_date")[cols].sum()
    full_idx = pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(days=1))
    daily = daily.reindex(full_idx, fill_value=0.0)
    cum = daily.cumsum()
    lag1 = cum.shift(1, fill_value=0.0)
    lag366 = cum.shift(366, fill_value=0.0)
    win = lag1 - lag366
    out = pd.DataFrame(index=full_idx)
    for s in stats:
        denom = win[s.den_col].replace(0.0, np.nan)
        rate = (win[s.num_col] / denom).bfill().ffill()
        out[f"lg_{s.name}"] = rate
    out.index.name = "_date"
    return out.reset_index()


def asof_window_features(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    entity_col: str,
    stats: list[StatDef],
    windows: tuple[int, ...],
    prefix: str,
    ts_col: str = "ts",
    seq_col: str | None = None,
    league: pd.DataFrame | None = None,
    emit_career: str | None = None,
    k_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Compute windowed shrunk rates for each query row.

    Returns a DataFrame aligned to ``queries.index`` with columns
    ``{prefix}{stat}_{W}`` (shrunk rate), ``{prefix}{stat}_{W}_n``
    (denominator count), and optionally ``{prefix}{emit_career}`` (total
    prior events).

    ``queries`` must have ``entity_col`` and ``ts_col``. Rows whose entity
    has no prior events get the league rate and n = 0.
    """
    if league is None:
        league = league_daily_rates(events, stats, ts_col)

    atom_cols: list[str] = []
    for s in stats:
        for c in (s.num_col, s.den_col):
            if c not in atom_cols:
                atom_cols.append(c)

    sort_cols = [entity_col, ts_col] + ([seq_col] if seq_col else [])
    ev = events.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    grouped = ev.groupby(entity_col, sort=False)
    pos = (grouped.cumcount() + 1).to_numpy(np.int64)
    cums = {c: grouped[c].cumsum().to_numpy(np.float64) for c in atom_cols}

    lookup = ev[[entity_col, ts_col]].copy()
    lookup["_gidx"] = np.arange(len(ev), dtype=np.int64)
    lookup["_pos"] = pos

    q = queries[[entity_col, ts_col]].copy()
    q["_qorder"] = np.arange(len(q))
    q = q.sort_values(ts_col, kind="mergesort")
    lookup = lookup.sort_values(ts_col, kind="mergesort")
    matched = pd.merge_asof(
        q, lookup, on=ts_col, by=entity_col, allow_exact_matches=False
    ).sort_values("_qorder")

    pos_end = matched["_pos"].fillna(0).to_numpy(np.int64)
    gidx_end = matched["_gidx"].fillna(0).to_numpy(np.int64)
    block_start = gidx_end - pos_end + 1  # global idx of entity's first event
    has_hist = pos_end > 0

    # league rates as of query date
    qdate = pd.to_datetime(queries[ts_col]).dt.normalize().rename("_date").to_frame()
    qdate["_qorder"] = np.arange(len(qdate))
    lg = qdate.merge(league, on="_date", how="left").sort_values("_qorder")
    # dates outside league table range: fill from edges
    for s in stats:
        col = f"lg_{s.name}"
        if lg[col].isna().any():
            filler = league.sort_values("_date")[col]
            lg[col] = lg[col].fillna(filler.iloc[-1] if len(filler) else np.nan)

    out = pd.DataFrame(index=queries.index)

    def cum_at(col: str, local_pos: np.ndarray) -> np.ndarray:
        """Cumulative value of ``col`` at 1-based local position (0 -> 0)."""
        gi = np.clip(block_start + local_pos - 1, 0, len(ev) - 1)
        vals = cums[col][gi]
        return np.where(local_pos > 0, vals, 0.0)

    for w in windows:
        pos_start = np.maximum(pos_end - w, 0)
        for s in stats:
            num = cum_at(s.num_col, pos_end) - cum_at(s.num_col, pos_start)
            den = cum_at(s.den_col, pos_end) - cum_at(s.den_col, pos_start)
            lg_rate = lg[f"lg_{s.name}"].to_numpy(np.float64)
            k = s.k * k_multiplier
            out[f"{prefix}{s.name}_{w}"] = (num + k * lg_rate) / (den + k)
            out[f"{prefix}{s.name}_{w}_n"] = den

    if emit_career:
        out[f"{prefix}{emit_career}"] = pos_end
    return out


def asof_day_window(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    entity_col: str,
    value_cols: list[str],
    days: int,
    prefix: str,
    ts_col: str = "ts",
) -> pd.DataFrame:
    """Sums of ``value_cols`` over events in [query_ts - days, query_ts),
    per entity. Used for day-denominated windows (30-day velo, 365-day
    arsenal usage, 14-day bullpen usage)."""
    ev = events.sort_values([entity_col, ts_col], kind="mergesort").reset_index(drop=True)
    grouped = ev.groupby(entity_col, sort=False)
    cums = {c: grouped[c].cumsum().to_numpy(np.float64) for c in value_cols}
    pos = (grouped.cumcount() + 1).to_numpy(np.int64)
    lookup = ev[[entity_col, ts_col]].copy()
    lookup["_gidx"] = np.arange(len(ev), dtype=np.int64)
    lookup["_pos"] = pos
    lookup = lookup.sort_values(ts_col, kind="mergesort")

    def match(ts_series: pd.Series) -> pd.DataFrame:
        qq = queries[[entity_col]].copy()
        qq[ts_col] = ts_series.to_numpy()
        qq["_qorder"] = np.arange(len(qq))
        m = pd.merge_asof(
            qq.sort_values(ts_col, kind="mergesort"), lookup,
            on=ts_col, by=entity_col, allow_exact_matches=False,
        ).sort_values("_qorder")
        return m

    hi = match(pd.to_datetime(queries[ts_col]))
    lo = match(pd.to_datetime(queries[ts_col]) - pd.Timedelta(days=days))

    pos_hi = hi["_pos"].fillna(0).to_numpy(np.int64)
    gidx_hi = hi["_gidx"].fillna(0).to_numpy(np.int64)
    pos_lo = lo["_pos"].fillna(0).to_numpy(np.int64)
    gidx_lo = lo["_gidx"].fillna(0).to_numpy(np.int64)

    out = pd.DataFrame(index=queries.index)
    for c in value_cols:
        v_hi = np.where(pos_hi > 0, cums[c][gidx_hi], 0.0)
        v_lo = np.where(pos_lo > 0, cums[c][gidx_lo], 0.0)
        out[f"{prefix}{c}_{days}d"] = v_hi - v_lo
    return out


def prev_season_rates(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    entity_col: str,
    stats: list[StatDef],
    prefix: str,
    season_col: str = "season",
    k_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Previous-season shrunk rate per stat, joined on (entity, season - 1).

    Season totals are fully in the past relative to any in-season query of
    the following year, so this is leakage-free by construction.
    """
    atom_cols: list[str] = []
    for s in stats:
        for c in (s.num_col, s.den_col):
            if c not in atom_cols:
                atom_cols.append(c)
    ent = events.groupby([entity_col, season_col])[atom_cols].sum().reset_index()
    lg = events.groupby(season_col)[atom_cols].sum()
    out_cols = {}
    for s in stats:
        lg_rate = (lg[s.num_col] / lg[s.den_col].replace(0, np.nan))
        k = s.k * k_multiplier
        merged_lg = ent[season_col].map(lg_rate)
        out_cols[f"{prefix}{s.name}_prev"] = (
            (ent[s.num_col] + k * merged_lg) / (ent[s.den_col] + k)
        )
        out_cols[f"{prefix}{s.name}_prev_n"] = ent[s.den_col]
    tbl = pd.concat([ent[[entity_col, season_col]], pd.DataFrame(out_cols)], axis=1)
    tbl[season_col] = tbl[season_col] + 1  # value becomes available NEXT season
    q = queries[[entity_col, season_col]].copy()
    q["_qorder"] = np.arange(len(q))
    m = q.merge(tbl, on=[entity_col, season_col], how="left").sort_values("_qorder")
    m.index = queries.index
    return m.drop(columns=[entity_col, season_col, "_qorder"])
