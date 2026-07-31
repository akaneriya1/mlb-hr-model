"""Slate-level integrity tests: grain, row counts, positive rate, labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel import config
from hrmodel.build.slate import slate_path


def _built() -> list[int]:
    return [s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
            if slate_path(s).exists()]


@pytest.fixture(scope="module")
def slate() -> pd.DataFrame:
    seasons = _built()
    if not seasons:
        pytest.skip("slate not built yet")
    return pd.concat([pd.read_parquet(slate_path(s)) for s in seasons],
                     ignore_index=True)


def test_grain_is_batter_game(slate):
    dupes = slate.duplicated(subset=["batter", "game_pk"]).sum()
    assert dupes == 0, f"{dupes} duplicate (batter, game_pk) rows"


def test_rows_per_game_is_18ish(slate):
    per_game = slate.groupby("game_pk").size()
    assert (per_game == 18).mean() > 0.98  # rare boxscore quirks tolerated


def test_daily_row_count_in_season(slate):
    """~2,200 rows per full slate day (15 games x 2 x 9 = 270 per 15-game
    day is wrong math in the spec sense: 15 games x 18 starters = 270; a
    full 15-game day has 270 rows; '2200/day' counts a full week? We assert
    the defensible invariant: full days (>= 14 games) have 14*18..16*18
    rows)."""
    full_seasons = [s for s in _built()
                    if s not in (2020, config.current_season())]
    if not full_seasons:
        pytest.skip("no full seasons built")
    s = slate[slate["season"].isin(full_seasons) & (slate["game_type"] == "R")]
    per_day = s.groupby("official_date").agg(rows=("batter", "size"),
                                             games=("game_pk", "nunique"))
    full_days = per_day[per_day["games"] >= 14]
    assert ((full_days["rows"] == full_days["games"] * 18).mean() > 0.97)


def test_positive_rate(slate):
    """hr_binary positive rate ~9-13% across the full slate (lower in
    2015-2016-style run environments, higher 2017-2019)."""
    full = slate[slate["game_type"] == "R"]
    rate = full["hr_binary"].mean()
    assert 0.08 <= rate <= 0.14, f"positive rate {rate:.4f} out of range"


def test_labels_consistent(slate):
    assert ((slate["n_hr"] > 0) == (slate["hr_binary"] == 1)).all()
    assert slate["game_xhr"].between(0, 1).all()
    # a batter with HR should usually have game_xhr > 0 (once xhr built)
    if slate["game_xhr"].max() > 0:
        hr_rows = slate[slate["hr_binary"] == 1]
        assert (hr_rows["game_xhr"] > 0.05).mean() > 0.90


def test_rookies_have_league_prior_features(slate):
    rookies = slate[slate["b_career_pa"] == 0]
    if rookies.empty:
        pytest.skip("no rookie rows")
    assert rookies["b_hr_per_pa_750"].notna().all()
    assert (rookies["b_hr_per_pa_750_n"] == 0).all()


def test_expected_pa_sane(slate):
    known = slate.dropna(subset=["expected_pa"])
    if known.empty:
        pytest.skip("expected_pa table not built (needs train-year slates)")
    assert known["expected_pa"].between(2.5, 5.5).all()
    top = known[known["lineup_slot"] == 1]["expected_pa"].mean()
    bottom = known[known["lineup_slot"] == 9]["expected_pa"].mean()
    assert top > bottom + 0.5


def test_no_feature_column_is_constantly_null(slate):
    from hrmodel.model.train import feature_columns
    feats = feature_columns(slate)
    # bat-speed & prev-season families are legitimately null in early
    # seasons; check against the latest built season instead
    latest = slate[slate["season"] == slate["season"].max()]
    always_null = [c for c in feats if latest[c].isna().all()]
    allowed = {c for c in always_null if "bat_speed" in c or "fast_swing" in c}
    unexplained = set(always_null) - allowed
    assert not unexplained, f"always-null features: {sorted(unexplained)[:10]}"
