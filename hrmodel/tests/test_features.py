"""Unit tests for the as-of window engine and shrinkage math."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel.build.asof import (
    StatDef,
    asof_day_window,
    asof_window_features,
    league_daily_rates,
    prev_season_rates,
)

TS = pd.Timestamp


def make_events(rows):
    return pd.DataFrame(rows, columns=["ent", "ts", "seq", "hit", "pa"]).astype(
        {"hit": float, "pa": float}
    )


STAT = StatDef("hit_rate", "hit", "pa", k=2.0)


def test_strict_asof_excludes_same_timestamp():
    """PAs stamped with the game's own first-pitch ts must not be counted."""
    g1 = TS("2023-05-01 18:00", tz="UTC")
    ev = make_events([("A", g1, i, 1, 1) for i in range(4)])
    q = pd.DataFrame({"ent": ["A"], "ts": [g1]})
    f = asof_window_features(ev, q, "ent", [STAT], (10,), "b_", seq_col="seq",
                             emit_career="career")
    assert f["b_hit_rate_10_n"].iloc[0] == 0
    assert f["b_career"].iloc[0] == 0


def test_doubleheader_game2_sees_game1():
    g1 = TS("2023-05-01 17:00", tz="UTC")
    g2 = TS("2023-05-01 23:00", tz="UTC")  # same date, later first pitch
    ev = make_events(
        [("A", g1, 1, 1, 1), ("A", g1, 2, 0, 1), ("A", g1, 3, 0, 1)]
    )
    q = pd.DataFrame({"ent": ["A", "A"], "ts": [g1, g2]})
    f = asof_window_features(ev, q, "ent", [STAT], (10,), "b_", seq_col="seq")
    assert f["b_hit_rate_10_n"].iloc[0] == 0   # game 1 sees nothing
    assert f["b_hit_rate_10_n"].iloc[1] == 3   # game 2 sees game 1's 3 PAs


def test_window_counts_and_shrinkage_math():
    days = pd.date_range("2023-04-01", periods=6, freq="D", tz="UTC")
    # player A: 1 hit then 5 outs; league includes player B for the mean
    rows = [("A", days[i], 1, 1 if i == 0 else 0, 1) for i in range(5)]
    rows += [("B", days[i], 1, 1, 1) for i in range(5)]  # B always hits
    ev = make_events(rows)
    q = pd.DataFrame({"ent": ["A"], "ts": [days[5]]})
    f = asof_window_features(ev, q, "ent", [STAT], (3, 100), "b_", seq_col="seq")
    # window 3: A's last 3 PAs are all outs -> num=0, den=3
    # league trailing rate through day 5 = 6 hits / 10 PA = 0.6
    expected_w3 = (0 + 2.0 * 0.6) / (3 + 2.0)
    assert f["b_hit_rate_3_n"].iloc[0] == 3
    assert np.isclose(f["b_hit_rate_3"].iloc[0], expected_w3)
    expected_w100 = (1 + 2.0 * 0.6) / (5 + 2.0)
    assert np.isclose(f["b_hit_rate_100"].iloc[0], expected_w100)


def test_no_history_returns_league_rate():
    days = pd.date_range("2023-04-01", periods=3, freq="D", tz="UTC")
    ev = make_events([("B", days[0], 1, 1, 1), ("B", days[1], 1, 0, 1)])
    q = pd.DataFrame({"ent": ["ROOKIE"], "ts": [days[2]]})
    f = asof_window_features(ev, q, "ent", [STAT], (100,), "b_", seq_col="seq")
    assert f["b_hit_rate_100_n"].iloc[0] == 0
    assert np.isclose(f["b_hit_rate_100"].iloc[0], 0.5)  # pure league rate


def test_league_rate_excludes_query_day():
    days = pd.date_range("2023-04-01", periods=2, freq="D", tz="UTC")
    ev = make_events([("B", days[0], 1, 0, 1), ("C", days[1], 1, 1, 1)])
    lg = league_daily_rates(ev, [STAT])
    row = lg[lg["_date"] == days[1].normalize()]
    assert np.isclose(row["lg_hit_rate"].iloc[0], 0.0)  # only day-0 data


def test_day_window_sums():
    ev = make_events(
        [("A", TS(f"2023-04-{d:02d} 18:00", tz="UTC"), 1, 1, 1) for d in (1, 10, 20)]
    )
    q = pd.DataFrame({"ent": ["A"], "ts": [TS("2023-04-21 18:00", tz="UTC")]})
    f = asof_day_window(ev, q, "ent", ["pa"], days=14, prefix="p_")
    assert f["p_pa_14d"].iloc[0] == 2  # Apr 10 + Apr 20; Apr 1 outside


def test_prev_season_join_and_shift():
    ev = make_events([("A", TS("2022-05-01", tz="UTC"), 1, 1, 1),
                      ("A", TS("2022-05-02", tz="UTC"), 1, 1, 1),
                      ("A", TS("2023-05-01", tz="UTC"), 1, 0, 1)])
    ev["season"] = ev["ts"].dt.year
    q = pd.DataFrame({"ent": ["A", "A"], "season": [2023, 2022]})
    f = prev_season_rates(ev, q, "ent", [StatDef("hit_rate", "hit", "pa", k=0.0)], "b_")
    assert np.isclose(f["b_hit_rate_prev"].iloc[0], 1.0)  # 2022: 2/2
    assert np.isnan(f["b_hit_rate_prev"].iloc[1])          # no 2021 data


def test_query_order_preserved_after_internal_sorts():
    days = pd.date_range("2023-04-01", periods=5, freq="D", tz="UTC")
    ev = make_events([("A", days[0], 1, 1, 1), ("Z", days[0], 1, 0, 1),
                      ("Z", days[1], 1, 0, 1)])
    q = pd.DataFrame({"ent": ["Z", "A"], "ts": [days[4], days[4]]},
                     index=[7, 3])  # non-trivial index + reversed order
    f = asof_window_features(ev, q, "ent", [STAT], (10,), "b_", seq_col="seq")
    assert list(f.index) == [7, 3]
    assert f["b_hit_rate_10_n"].loc[7] == 2  # Z has 2 PAs
    assert f["b_hit_rate_10_n"].loc[3] == 1  # A has 1
