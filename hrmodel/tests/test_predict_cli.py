"""CLI-level unit tests for the predict entrypoint (2026-08-02 ops fixes)."""

from __future__ import annotations

import datetime as dt

import pytest

from hrmodel.model.predict import resolve_date


def test_resolve_date_today():
    assert resolve_date("today") == dt.date.today().isoformat()
    assert resolve_date("TODAY") == dt.date.today().isoformat()
    assert resolve_date(None) == dt.date.today().isoformat()


def test_resolve_date_yesterday():
    expect = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    assert resolve_date("yesterday") == expect
    assert resolve_date(" Yesterday ") == expect


def test_resolve_date_iso_passthrough():
    assert resolve_date("2026-08-02") == "2026-08-02"


def test_resolve_date_invalid_raises():
    with pytest.raises(ValueError):
        resolve_date("tomorrowish")
    with pytest.raises(ValueError):
        resolve_date("08/02/2026")


def test_night_before_probable_ids_merge_safe():
    """Zero-posted-lineups night-before case (2026-08-03 bug): games built
    from live schedule dicts carry None for unannounced probables ->
    object dtype -> ValueError merging starter_id against int64 pitcher
    hands. After source coercion the ids must be nullable Int64, the
    starter_id where/fillna/astype chain must stay Int64, and the merge
    must succeed with the unknown-starter fallback engaged."""
    import numpy as np
    import pandas as pd

    from hrmodel.model.predict import PROBABLE_ID_COLS, _coerce_probable_ids

    # 3 games: probables fully known / partially known / fully unknown —
    # matching what fetch_day emits the night before (0 lineups posted)
    games = pd.DataFrame({
        "game_pk": [1, 2, 3],
        "home_probable_id": [605483, None, None],
        "away_probable_id": [543037, 641745, None],
        "home_starter_id": [None, None, None],
        "away_starter_id": [None, None, None],
    })
    games = _coerce_probable_ids(games)
    for c in PROBABLE_ID_COLS:
        assert games[c].dtype == "Int64", (c, games[c].dtype)

    # one batter row per side per game, replicating slate.assemble's
    # starter_id block on the coerced frame
    rows = games.merge(pd.DataFrame({"game_pk": [1, 1, 2, 2, 3, 3],
                                     "is_home": [1, 0] * 3,
                                     "batter": range(6)}), on="game_pk")
    prob = rows["away_probable_id"].where(rows["is_home"] == 1,
                                          rows["home_probable_id"])
    actual = rows["away_starter_id"].where(rows["is_home"] == 1,
                                           rows["home_starter_id"])
    rows["starter_id"] = pd.to_numeric(prob.fillna(actual),
                                       errors="coerce").astype("Int64")
    assert rows["starter_id"].dtype == "Int64"

    pit_hands = pd.DataFrame({"starter_id": np.array([543037, 605483, 641745],
                                                     dtype="int64"),
                              "starter_hand": ["L", "R", "R"]})
    merged = rows.merge(pit_hands, on="starter_id", how="left")  # no raise
    merged["starter_hand"] = merged["starter_hand"].fillna("R")
    known = merged["starter_id"].notna()
    assert known.sum() == 3 and (~known).sum() == 3
    assert (merged.loc[~known, "starter_hand"] == "R").all()
