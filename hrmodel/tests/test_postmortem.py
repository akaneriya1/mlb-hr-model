"""Unit tests for the postmortem grader's pure logic (table
reconstruction mirrors predict.predict_date's presentation rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel.postmortem import N_DECILES, grade_board, reconstruct_tables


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
