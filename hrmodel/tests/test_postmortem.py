"""Unit tests for the postmortem grader's pure logic (table
reconstruction mirrors predict.predict_date's presentation rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel.postmortem import (N_DECILES, _cumulative, _day_lines, _mean_ci,
                                _wilson_ci, grade_board, market_drift,
                                parlay_of_day, reconstruct_tables)


def _board(n: int = 40) -> pd.DataFrame:
    """Synthetic archived board: p_hr descending 0.30 -> ~0.02, baselines
    chosen so low-baseline rows near the middle qualify for the radar
    (and, via their large lift, outrank higher-p_hr rows on the blended
    score)."""
    rng = np.random.default_rng(7)
    p_hr = np.linspace(0.30, 0.02, n)
    p_base = p_hr * rng.uniform(0.5, 1.2, n)
    # rows 12..15: low baseline, elevated model -> radar candidates
    p_base[12:16] = 0.03
    # row 30 (rank 31, p_hr ~0.085): tiny baseline -> big lift, so the
    # blended score pulls it onto the main board past higher-p_hr rows
    p_base[30] = 0.02
    df = pd.DataFrame({
        "batter_name": [f"Player {i}" for i in range(n)],
        "team": ["Team A" if i % 2 == 0 else "Team B" for i in range(n)],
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
    # main board: exactly the top 25 by blended score (recomputed with
    # the default lambda when the archive lacks a score column)
    pm = np.clip(b["p_hr"], 0.005, 0.6)
    score = np.log(pm / (1 - pm)) + 0.75 * b["lift"]
    expect_main = set(score.nlargest(25).index)
    assert set(b.index[b["tables"].str.contains("main")]) == expect_main
    # blended != pure-p_hr ordering: some rank>25 rows make the main
    # board on elevation, some rank<=25 rows drop off
    main_ranks = set(b.loc[sorted(expect_main), "rank"])
    assert main_ranks != set(range(1, 26))
    # an archived score column takes precedence over recomputation
    b2in = _board()
    b2in["score"] = -b2in["p_hr"]  # deliberately inverted
    b2 = reconstruct_tables(b2in)
    assert set(b2.loc[b2["tables"].str.contains("main"), "rank"]) == \
        set(range(16, 41))
    # radar rows obey the mask: baseline <= slate p40 and
    # p_hr >= max(0.08, 1.5x baseline)
    base_cut = b["p_baseline"].quantile(0.40)
    radar = b[b["tables"].str.contains("radar")]
    assert 0 < len(radar) <= 10
    assert (radar["p_baseline"] <= base_cut).all()
    assert (radar["p_hr"] >= np.maximum(0.08, 1.5 * radar["p_baseline"])).all()
    # no elevated table any more
    assert not b["tables"].str.contains("elevated").any()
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
    b = reconstruct_tables(board)
    # rank-1 player (on the blended main board — max score for this
    # synthetic data), one mid-board player (x2), and an off-board id
    assert "main" in b.loc[b["rank"] == 1, "tables"].iat[0]
    hr_counts = {100: 1, 120: 2, 999: 1}
    day = grade_board(board, hr_counts, id2name, board_name="x.csv")
    assert day["n_board"] == 40
    assert [h["rank"] for h in day["homerers"]] == [1, 21]
    assert day["homerers"][0]["of"] == 40
    assert day["homerers"][0]["board"] == "x.csv"
    assert day["homerers"][1]["n_hr"] == 2
    assert day["off_board"] == [{"name": "mlbam:999", "n_hr": 1}]
    # main expectation = sum of the blended board's p_hr, and the rank-1
    # homerer is a main hit
    main_rows = b[b["tables"].str.contains("main")]
    assert day["main"]["hits"] >= 1
    assert day["main"]["n_rows"] == len(main_rows) == 25
    assert day["main"]["expected"] == pytest.approx(
        main_rows["p_hr"].sum(), abs=0.01)
    assert sum(day["deciles"]["observed"]) == 2
    assert day["deciles"]["observed"][0] == 1
    assert sum(day["deciles"]["expected"]) == pytest.approx(
        board["p_hr"].sum(), abs=0.1)
    # a homered radar row counts as a radar hit
    radar_name = b.loc[b["tables"].str.contains("radar")].iloc[0]["batter_name"]
    rid = next(i for i, n in id2name.items() if n == radar_name)
    day2 = grade_board(board, {rid: 1}, id2name)
    assert day2["radar"]["hits"] == 1


def test_grade_board_team_scope_restricts_expectations():
    """Per-game board selection: expectations count only rows of the
    teams this board actually grades; the full slate is never
    double-counted across boards."""
    board = _board()
    id2name = {100 + i: f"Player {i}" for i in range(40)}
    b = reconstruct_tables(board)
    day_a = grade_board(board, {}, id2name, teams={"Team A"})
    day_b = grade_board(board, {}, id2name, teams={"Team B"})
    assert day_a["main"]["n_rows"] + day_b["main"]["n_rows"] == 25
    assert day_a["main"]["expected"] + day_b["main"]["expected"] == \
        pytest.approx(b[b["tables"].str.contains("main")]["p_hr"].sum(),
                      abs=0.02)
    assert (sum(day_a["deciles"]["expected"])
            + sum(day_b["deciles"]["expected"])) == pytest.approx(
        board["p_hr"].sum(), abs=0.1)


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


def test_parlay_of_day():
    """Phase 5D fun line: Board-5 top-3 by archived rank_hybrid, legs
    graded did-he-homer-today, expected = product of the three p's."""
    board = pd.DataFrame({
        "batter_name": ["A", "B", "C", "D"],
        "p_hybrid": [0.30, 0.25, 0.20, 0.15],
        "rank_hybrid": [1, 2, 3, 4]})
    id2name = {1: "A", 2: "B", 3: "C", 4: "D"}
    p = parlay_of_day(board, {(100, 1): 1, (101, 3): 2}, id2name, "x.csv")
    assert p["board"] == "x.csv"
    assert [(l["name"], l["hit"]) for l in p["legs"]] == \
        [("A", True), ("B", False), ("C", True)]
    assert p["expected"] == pytest.approx(0.30 * 0.25 * 0.20, abs=1e-5)
    assert p["hit"] is False
    # all three legs hit -> parlay hits (multi-game HR counts aggregate)
    p2 = parlay_of_day(board, {(1, 1): 1, (2, 2): 1, (1, 3): 1},
                       id2name, "x.csv")
    assert p2["hit"] is True
    # boards without p_hybrid (pre-5B archives) or with < 3 scored rows
    assert parlay_of_day(board.drop(columns=["p_hybrid", "rank_hybrid"]),
                         {}, id2name, "x.csv") is None
    thin = board.copy()
    thin.loc[1:, "p_hybrid"] = np.nan
    thin.loc[1:, "rank_hybrid"] = np.nan
    assert parlay_of_day(thin, {}, id2name, "x.csv") is None
    # missing rank_hybrid column falls back to the p_hybrid rank
    p3 = parlay_of_day(board.drop(columns=["rank_hybrid"]),
                       {(1, 1): 1}, id2name, "x.csv")
    assert [l["name"] for l in p3["legs"]] == ["A", "B", "C"]
    import json
    json.dumps(p)   # persisted state must stay JSON-serializable


def test_lines_render_vintage_and_parlay():
    """Phase 5D lines render per-day and cumulatively, clearly labeled."""
    day = {"date": "2026-08-06",
           "boards": {"x.csv": {"archived_utc": "-", "n_matchups": 8}},
           "first_pitch_utc": "-", "n_board": 10, "homerers": [],
           "off_board": [], "main": {"hits": 0, "expected": 1.0,
                                     "n_rows": 25},
           "radar": {"hits": 0, "expected": 0.5, "n_rows": 5},
           "deciles": {"observed": [0] * N_DECILES,
                       "expected": [0.1] * N_DECILES},
           "vintage": [{"game": "Sox@Yankees", "board": "x.csv",
                        "age_min": 38.0},
                       {"game": "Cubs@Brewers", "board": "x.csv",
                        "age_min": 240.0}],
           "parlay": {"board": "x.csv", "expected": 0.015, "hit": False,
                      "legs": [{"name": "A", "p": 0.30, "hit": True},
                               {"name": "B", "p": 0.25, "hit": False},
                               {"name": "C", "p": 0.20, "hit": False}]}}
    dl = "\n".join(_day_lines(day))
    assert "vintage: board age at first pitch" in dl
    assert "Sox@Yankees 38m" in dl
    assert "NON-SCIENTIFIC" in dl and "parlay MISS" in dl \
        and "A 0.300 HIT" in dl
    cl = "\n".join(_cumulative([day]))
    assert "vintage: median board age" in cl
    assert "0/1 parlay(s) hit; legs 1/3" in cl


def test_lines_tolerate_missing_drift():
    """Day dicts without drift/late-coverage keys must still render."""
    day = {"date": "2026-08-01",
           "boards": {"x.csv": {"archived_utc": "-", "n_matchups": 8}},
           "first_pitch_utc": "-", "n_board": 10, "homerers": [],
           "off_board": [], "main": {"hits": 0, "expected": 1.0,
                                     "n_rows": 25},
           "radar": {"hits": 0, "expected": 0.5, "n_rows": 5},
           "deciles": {"observed": [0] * N_DECILES,
                       "expected": [0.1] * N_DECILES}}
    assert any("market" in ln for ln in _day_lines(day))
    # the blended board renders as "board2" since the Phase 5A
    # objective-separated boards (same table, renamed)
    assert any("board2" in ln for ln in _cumulative([day]))
    assert any("market" in ln for ln in _cumulative([day]))
