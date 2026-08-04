"""Unit tests for the postmortem grader's pure logic (table
reconstruction mirrors predict.predict_date's presentation rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel.postmortem import (N_DECILES, _cumulative, _day_lines, _mean_ci,
                                _wilson_ci, grade_board, market_drift,
                                reconstruct_tables)


def _board(n: int = 40) -> pd.DataFrame:
    """Synthetic archived board: p_hr descending 0.30 -> ~0.02, baselines
    chosen so low-baseline rows near the middle qualify for the radar."""
    rng = np.random.default_rng(7)
    p_hr = np.linspace(0.30, 0.02, n)
    p_base = p_hr * rng.uniform(0.5, 1.2, n)
    # rows 12..15: low baseline, elevated model -> radar candidates
    p_base[12:16] = 0.03
    df = pd.DataFrame({
        "batter_name": [f"Player {i}" for i in range(n)],
        "p_hr": p_hr,
        "p_baseline": p_base,
    })
    pm, pb = np.clip(p_hr, 0.005, 0.6), np.clip(p_base, 0.005, 0.6)
    df["lift"] = np.log(pm / (1 - pm)) - np.log(pb / (1 - pb))
    eligible = df["p_hr"] >= 0.08
    df["sleeper_rank"] = df.loc[eligible, "lift"].rank(
        ascending=False, method="first")
    return df


def test_reconstruct_matches_predict_rules():
    b = reconstruct_tables(_board())
    assert list(b["rank"]) == list(range(1, 41))
    # top-25 tag exactly on ranks 1..25
    assert (b["tables"].str.contains("top-25") == (b["rank"] <= 25)).all()
    # radar rows obey the mask: baseline <= slate p40 and
    # p_hr >= max(0.08, 1.5x baseline)
    base_cut = b["p_baseline"].quantile(0.40)
    radar = b[b["tables"].str.contains("radar")]
    assert 0 < len(radar) <= 10
    assert (radar["p_baseline"] <= base_cut).all()
    assert (radar["p_hr"] >= np.maximum(0.08, 1.5 * radar["p_baseline"])).all()
    # elevated: never overall top-10, never a radar row, sleeper-eligible
    elev = b[b["tables"].str.contains("elevated")]
    assert (elev["rank"] > 10).all()
    assert not elev["tables"].str.contains("radar").any()
    assert elev["sleeper_rank"].notna().all()
    # vs_norm backfilled for old-format boards lacking the column
    assert np.allclose(b["vs_norm"],
                       ((b["p_hr"] - b["p_baseline"]) * 100).round(2))


def test_reconstruct_deciles_partition_board():
    b = reconstruct_tables(_board(37))
    counts = b["decile"].value_counts()
    assert set(b["decile"]) == set(range(1, N_DECILES + 1))
    assert counts.max() - counts.min() <= 1
    assert b.loc[b["rank"] == 1, "decile"].iat[0] == 1


def test_grade_board_hits_and_expectations():
    board = _board()
    id2name = {100 + i: f"Player {i}" for i in range(40)}
    # rank-1 player, one mid-board player (x2), and an off-board id
    hr_counts = {100: 1, 120: 2, 999: 1}
    day = grade_board(board, hr_counts, id2name)
    assert day["n_board"] == 40
    assert [h["rank"] for h in day["homerers"]] == [1, 21]
    assert day["homerers"][1]["n_hr"] == 2
    assert day["off_board"] == [{"name": "mlbam:999", "n_hr": 1}]
    assert day["top25"]["hits"] == 2
    assert day["top25"]["expected"] == pytest.approx(
        board["p_hr"].nlargest(25).sum(), abs=0.01)
    assert sum(day["deciles"]["observed"]) == 2
    assert day["deciles"]["observed"][0] == 1
    assert sum(day["deciles"]["expected"]) == pytest.approx(
        board["p_hr"].sum(), abs=0.1)
    # a homered radar row counts as a radar hit
    b = reconstruct_tables(board)
    radar_name = b.loc[b["tables"].str.contains("radar")].iloc[0]["batter_name"]
    rid = next(i for i, n in id2name.items() if n == radar_name)
    day2 = grade_board(board, {rid: 1}, id2name)
    assert day2["radar"]["hits"] == 1


def _market(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    """rows of (batter_id, morning, closing) -> long snapshot frame."""
    recs = []
    for bid, am, cl in rows:
        recs += [{"game_pk": 1, "batter_id": bid, "snapshot": "morning",
                  "implied_prob": am},
                 {"game_pk": 1, "batter_id": bid, "snapshot": "closing",
                  "implied_prob": cl}]
    return pd.DataFrame(recs)


def test_market_drift_direction_and_threshold():
    board = pd.DataFrame({
        "batter_name": ["A", "B", "C", "D", "E"],
        "p_hr": [0.20, 0.10, 0.10, 0.15, 0.30],
    })
    name_to_id = {"a": 1, "b": 2, "c": 3, "d": 4}  # E has no market row
    market = _market([
        (1, 0.10, 0.13),   # model above morning, closing toward: +3.00
        (2, 0.15, 0.16),   # model below morning, closing away:   -1.00
        (3, 0.11, 0.11),   # 1pp disagreement -> excluded by threshold
        (4, 0.12, 0.12),   # qualifies (3pp), no move -> flat
    ])
    d = market_drift(board, market, name_to_id)
    assert d["n_joined"] == 4
    assert d["n_disagree"] == 3
    assert (d["toward"], d["away"], d["flat"]) == (1, 1, 1)
    # board iterates p_hr-descending: A (+3.00), D (flat), B (-1.00)
    assert d["signed_pp"] == [3.0, 0.0, -1.0]
    assert d["mean_signed_pp"] == pytest.approx(2.0 / 3, abs=1e-3)
    # persisted state must be json-serializable (no np scalars)
    import json
    json.dumps(d)


def test_market_drift_doubleheader_collapses_to_one_row():
    board = pd.DataFrame({"batter_name": ["A"], "p_hr": [0.20]})
    market = pd.concat([_market([(1, 0.10, 0.12)]),
                        _market([(1, 0.14, 0.16)])])
    d = market_drift(board, market, {"a": 1})
    assert d["n_joined"] == 1 and d["n_disagree"] == 1
    # morning mean 0.12, closing mean 0.14, model above -> +2.00 toward
    assert d["signed_pp"] == [2.0]


def test_cis():
    lo, hi = _wilson_ci(60, 100)
    assert lo < 0.6 < hi and hi - lo < 0.2
    assert _wilson_ci(0, 0)[0] != _wilson_ci(0, 0)[0]  # NaN on empty
    xs = [1.0, 2.0, 3.0, 4.0]
    lo, hi = _mean_ci(xs)
    assert lo < 2.5 < hi


def test_lines_tolerate_missing_drift():
    """Day dicts graded before the drift section must still render."""
    day = {"date": "2026-08-01", "board": "x.csv", "board_utc": "-",
           "first_pitch_utc": "-", "n_board": 10, "homerers": [],
           "off_board": [], "top25": {"hits": 0, "expected": 1.0},
           "radar": {"hits": 0, "expected": 0.5, "n_rows": 5},
           "deciles": {"observed": [0] * N_DECILES,
                       "expected": [0.1] * N_DECILES}}
    assert any("market" in ln for ln in _day_lines(day))
    assert any("market" in ln for ln in _cumulative([day]))
