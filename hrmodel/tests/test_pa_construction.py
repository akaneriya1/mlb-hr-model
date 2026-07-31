"""PA-table construction tests: synthetic pitch data + real HR totals."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from hrmodel import config
from hrmodel.build import pa as pa_mod
from hrmodel.ingest import statcast as sc


def _synthetic_pitches() -> pd.DataFrame:
    """Two PAs: a 3-pitch HR by a RHB pulled to LF, and a walk that ends on
    a caught-stealing row (non-PA terminal event must be excluded)."""
    rows = []
    base = dict(game_pk=1, inning=1, inning_topbot="Top", stand="R",
                p_throws="L", home_team="BOS", away_team="NYY",
                batter=100, pitcher=200, game_date="2019-06-01", game_type="R",
                launch_speed=None, launch_angle=None, bb_type=None,
                hc_x=None, hc_y=None)
    # PA 1: ball, swinging strike, HR (pulled fly ball to LF for RHB)
    rows.append({**base, "at_bat_number": 1, "pitch_number": 1,
                 "events": None, "description": "ball"})
    rows.append({**base, "at_bat_number": 1, "pitch_number": 2,
                 "events": None, "description": "swinging_strike"})
    rows.append({**base, "at_bat_number": 1, "pitch_number": 3,
                 "events": "home_run", "description": "hit_into_play",
                 "launch_speed": 105.0, "launch_angle": 28.0,
                 "bb_type": "fly_ball", "hc_x": 80.0, "hc_y": 100.0})
    # PA 2: walk
    for i in range(1, 4):
        rows.append({**base, "at_bat_number": 2, "pitch_number": i,
                     "events": "walk" if i == 3 else None,
                     "description": "ball"})
    # PA 3 terminal caught stealing (excluded from PA table)
    rows.append({**base, "at_bat_number": 3, "pitch_number": 1,
                 "events": "caught_stealing_2b", "description": "ball"})
    return pd.DataFrame(rows)


@pytest.fixture()
def synthetic_season(tmp_path, monkeypatch):
    season_dir = tmp_path / "statcast" / "season=2019"
    season_dir.mkdir(parents=True)
    _synthetic_pitches().to_parquet(season_dir / "date=2019-06-01.parquet")
    monkeypatch.setattr(config, "STATCAST_DIR", tmp_path / "statcast")
    monkeypatch.setattr(pa_mod, "PA_DIR", tmp_path / "pa")
    return 2019


def test_pa_construction_synthetic(synthetic_season):
    path = pa_mod.build_season(synthetic_season, force=True)
    df = pd.read_parquet(path)
    assert len(df) == 2  # caught-stealing row excluded
    hr = df[df["at_bat_number"] == 1].iloc[0]
    assert hr["outcome"] == "HR"
    assert hr["n_pitches"] == 3 and hr["n_swings"] == 2 and hr["n_whiffs"] == 1
    assert bool(hr["is_bbe"]) and bool(hr["is_tracked_bbe"])
    assert bool(hr["is_hard_hit"]) and bool(hr["is_sweet_spot"]) and bool(hr["is_fb"])
    # RHB ball hit to LF (hc_x < 125.42): raw spray negative, signed positive
    assert hr["spray_angle"] < 0 and hr["spray_signed"] > 0
    assert bool(hr["is_pulled"])
    bb = df[df["at_bat_number"] == 2].iloc[0]
    assert bb["outcome"] == "BB" and not bool(bb["is_bbe"])
    assert bb["n_swings"] == 0
    # batting team is the away team in the top of the inning
    assert hr["batting_team"] == "NYY" and not bool(hr["home_flag"])


def test_spray_angle_signing_lhb(tmp_path, monkeypatch):
    df = _synthetic_pitches()
    df["stand"] = "L"  # same LF ball is now oppo for a LHB
    season_dir = tmp_path / "statcast" / "season=2019"
    season_dir.mkdir(parents=True)
    df.to_parquet(season_dir / "date=2019-06-01.parquet")
    monkeypatch.setattr(config, "STATCAST_DIR", tmp_path / "statcast")
    monkeypatch.setattr(pa_mod, "PA_DIR", tmp_path / "pa")
    out = pd.read_parquet(pa_mod.build_season(2019, force=True))
    hr = out[out["at_bat_number"] == 1].iloc[0]
    assert hr["spray_signed"] < 0 and not bool(hr["is_pulled"])


def _complete_seasons() -> list[int]:
    """Seasons whose statcast backfill has no missing days and PA table built."""
    out = []
    today = dt.date.today()
    for s in range(config.FIRST_SEASON, config.current_season() + 1):
        if s not in config.SEASON_DATE_RANGES:
            continue
        end = dt.date.fromisoformat(config.SEASON_DATE_RANGES[s][1])
        if end >= today:  # season in progress
            continue
        if sc.missing_days([s]):
            continue
        if not pa_mod.pa_path(s).exists():
            continue
        out.append(s)
    return out


def test_league_hr_totals_within_1pct():
    seasons = _complete_seasons()
    if not seasons:
        pytest.skip("no complete statcast seasons available yet")
    res = pa_mod.validate_hr_totals(seasons)
    bad = res[~res["ok"]]
    assert bad.empty, f"HR totals off by >1%:\n{bad.to_string(index=False)}"


def test_xhr_game_aggregation_math():
    from hrmodel.build.xhr import aggregate_batter_game

    bbe = pd.DataFrame({
        "batter": [1, 1, 1, 2],
        "game_pk": [10, 10, 10, 10],
        "game_date": ["2021-05-01"] * 4,
        "season": [2021] * 4,
        "xhr": [0.5, 0.2, 0.0, 1.0],
        "is_hr": [True, False, False, True],
        "hit_distance_sc": [410.0, 300.0, 120.0, 450.0],
    })
    g = aggregate_batter_game(bbe).set_index("batter")
    assert np.isclose(g.loc[1, "game_xhr"], 1 - 0.5 * 0.8 * 1.0)
    assert g.loc[1, "n_hr_actual"] == 1
    assert g.loc[1, "max_xhr"] == 0.5
    assert g.loc[1, "max_hit_distance"] == 410.0
    # xhr == 1.0 must not produce -inf/NaN via the log-survival trick
    assert 0.99 <= g.loc[2, "game_xhr"] <= 1.0
