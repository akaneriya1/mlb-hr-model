"""Negative-control battery (Phase 5A Stage 6).

Positive controls (the leakage battery) prove real signal survives the
pipeline; these prove NON-signal is treated as non-signal:

(a) weather shifted +7 days (same venue, wrong week) must not improve a
    small val fit over true weather — if future/wrong-time weather helps,
    the weather join is not what it claims to be;
(b) a pure-noise feature must not enter the top-100 gain importances of
    a small fit — if noise ranks that high, the importance machinery or
    the fit itself is broken;
(c) boards whose archive mtime postdates first pitch are unjoinable in
    postmortem grading, and market snapshots other than the declared
    reference/closing labels are ignored by drift grading — later-than-
    board market data can never leak into a graded board.

(a)/(b) skip cleanly when the slate is not built.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from hrmodel import config
from hrmodel.build.slate import slate_path

WEATHER_COLS = ["temp_c", "humidity_pct", "pressure_hpa",
                "wind_out_mps", "wind_cross_mps", "roof_likely_closed"]


def _slate_seasons() -> list[int]:
    return [s for s in range(config.SLATE_FIRST_SEASON,
                             config.current_season() + 1)
            if slate_path(s).exists()]


@pytest.fixture(scope="module")
def slate() -> pd.DataFrame:
    seasons = _slate_seasons()
    if not seasons:
        pytest.skip("slate not built yet")
    return pd.concat([pd.read_parquet(slate_path(s)) for s in seasons],
                     ignore_index=True)


@pytest.fixture(scope="module")
def split(slate):
    from hrmodel.model.train import feature_columns
    feats = feature_columns(slate)
    tr = slate[slate["season"] <= config.TRAIN_END_SEASON]
    va = slate[slate["season"] == config.VAL_SEASON]
    if len(tr) < 50_000 or len(va) < 20_000:
        pytest.skip("not enough built seasons for negative controls")
    return feats, tr, va


# production-config small fit (the regularization production actually
# runs with is part of the claim under test: an unregularized
# num_leaves-63/lr-0.1 toy fit measurably DOES pick up noise — first
# attempt recorded in OVERNIGHT_REPORT: noise ranked #15/492 by gain)
PROD_PARAMS = dict(objective="binary", num_leaves=31,
                   min_data_in_leaf=1000, learning_rate=0.02,
                   feature_fraction=0.65, bagging_fraction=0.7,
                   bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=1)
N_ROUNDS = 300


def _fit(Xtr, ytr):
    import lightgbm as lgb
    return lgb.train(PROD_PARAMS, lgb.Dataset(Xtr, label=ytr), N_ROUNDS)


def _ll(m, Xva, yva) -> float:
    from sklearn.metrics import log_loss
    return float(log_loss(yva, np.clip(m.predict(Xva), 1e-6, 1 - 1e-6)))


def _shifted_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Re-run the production weather join (hourly archive, nearest-hour)
    at first pitch + 7 days, same venue — wrong-week weather through the
    real pipeline. Rows past the archive window go NaN."""
    from hrmodel.ingest.weather import game_weather
    games = df[["game_pk", "venue_id", "season"]].drop_duplicates("game_pk")
    games = games.merge(
        df.groupby("game_pk")["ts"].first().rename("game_datetime_utc"),
        on="game_pk")
    games["game_datetime_utc"] = (
        pd.to_datetime(games["game_datetime_utc"], utc=True)
        + pd.Timedelta(days=7))
    wx = game_weather(games)[["game_pk"] + WEATHER_COLS]
    out = df.drop(columns=WEATHER_COLS).merge(wx, on="game_pk", how="left")
    out.index = df.index
    return out


def test_weather_shifted_7d_does_not_improve(split):
    """Weather taken 7 days after each game (same venue, production
    weather join) must not improve a small val fit over true weather."""
    feats, tr, va = split
    tr = tr.tail(150_000)  # deterministic recent slice, keeps runtime sane
    tr_s, va_s = _shifted_weather(tr), _shifted_weather(va)
    cover = tr_s["temp_c"].notna().mean()
    assert cover > 0.8, f"+7d archive weather join too sparse ({cover:.0%})"
    ll_true = _ll(_fit(tr[feats], tr["hr_binary"]), va[feats],
                  va["hr_binary"])
    ll_shift = _ll(_fit(tr_s[feats], tr_s["hr_binary"]), va_s[feats],
                   va_s["hr_binary"])
    print(f"\nweather control: val ll true={ll_true:.5f} "
          f"shifted+7d={ll_shift:.5f} (+7d coverage {cover:.0%})")
    assert ll_shift >= ll_true - 1e-4, (
        f"wrong-week weather IMPROVED the fit ({ll_shift:.5f} < "
        f"{ll_true:.5f}) — the weather join is not time-aligned")


def test_random_noise_not_in_top100_gain(split):
    """A N(0,1) noise column appended to the feature set must not crack
    the top-100 gain importances of a production-config fit."""
    feats, tr, va = split
    rng = np.random.default_rng(42)
    Xtr = tr[feats].copy()
    Xtr["noise_ctrl"] = rng.standard_normal(len(Xtr))
    m = _fit(Xtr, tr["hr_binary"])
    gain = pd.Series(m.feature_importance("gain"), index=Xtr.columns)
    rank = int((gain > gain["noise_ctrl"]).sum()) + 1
    print(f"\nnoise control: rank {rank}/{len(gain)} by gain "
          f"(gain {gain['noise_ctrl']:.1f} vs median {gain.median():.1f})")
    assert rank > 100, (
        f"pure noise ranks #{rank} by gain under the production config — "
        f"importance/fit machinery is not trustworthy")


# ---------------------------------------------------------------------------
# (c) postmortem temporal hygiene
# ---------------------------------------------------------------------------
def _mini_board(tmp_path, name: str, mtime: pd.Timestamp):
    p_hr = np.linspace(0.30, 0.05, 30)
    df = pd.DataFrame({
        "batter_name": [f"P{i}" for i in range(30)],
        "team": ["Home A" if i % 2 == 0 else "Away A" for i in range(30)],
        "p_hr": p_hr, "p_baseline": p_hr * 0.8,
    })
    pm_, pb = np.clip(p_hr, 0.005, 0.6), np.clip(p_hr * 0.8, 0.005, 0.6)
    df["lift"] = np.log(pm_ / (1 - pm_)) - np.log(pb / (1 - pb))
    path = tmp_path / name
    df.to_csv(path, index=False)
    ts = mtime.timestamp()
    os.utime(path, (ts, ts))
    return path


def test_post_first_pitch_board_unjoinable(tmp_path, monkeypatch):
    """A board archived AFTER first pitch (e.g. a retro re-run of a past
    date, whose CSV can carry later market snapshots) must never be
    selected for grading; with no pre-first-pitch board the day is
    skipped outright."""
    from hrmodel import postmortem as pm

    date = "2026-07-01"
    fp = pd.Timestamp("2026-07-01 23:00", tz="UTC")
    games = pd.DataFrame({
        "game_pk": [1], "home_team": ["Home A"], "away_team": ["Away A"],
        "game_datetime_utc": [fp.isoformat()],
        "abstract_status": ["Final"], "official_date": [date],
        "game_type": ["R"]})
    monkeypatch.setattr(pm, "_date_games", lambda d: games)
    monkeypatch.setattr(pm, "_hr_counts", lambda d, g: {(1, 100): 1})
    monkeypatch.setattr(pm, "_market_snapshots", lambda d: None)

    early = _mini_board(tmp_path, f"{date}T0900.csv",
                        fp - pd.Timedelta(hours=8))
    late = _mini_board(tmp_path, f"{date}T2355.csv",
                       fp + pd.Timedelta(hours=3))
    id2name = {100: "P0"}

    # late-only: unjoinable -> the whole day is skipped
    day, skip = pm._grade_day(date, [late], id2name)
    assert day is None and "no pre-first-pitch board" in skip

    # early+late: only the pre-first-pitch board grades
    day, skip = pm._grade_day(date, [early, late], id2name)
    assert skip is None
    assert list(day["boards"]) == [early.name]
    assert late.name not in day["boards"]


def test_drift_ignores_non_reference_snapshots():
    """market_drift consumes only the declared reference + closing
    snapshot labels; extra later-snapshot rows (however labeled) must
    not change the result, and the board frame is never mutated."""
    from hrmodel.postmortem import market_drift

    board = pd.DataFrame({"batter_name": ["A", "B"], "p_hr": [0.25, 0.10]})
    board_orig = board.copy()
    base = pd.DataFrame({
        "batter_id": [1, 1, 2, 2],
        "snapshot": ["morning", "closing"] * 2,
        "implied_prob": [0.18, 0.22, 0.12, 0.11],
        "game_pk": [10] * 4})
    extra = pd.DataFrame({
        "batter_id": [1, 2], "snapshot": ["post-board", "post-board"],
        "implied_prob": [0.90, 0.90], "game_pk": [10, 10]})
    name_to_id = {"a": 1, "b": 2}
    d1 = market_drift(board, base, name_to_id)
    d2 = market_drift(board, pd.concat([base, extra], ignore_index=True),
                      name_to_id)
    assert d1 == d2, "non-reference snapshots altered drift grading"
    pd.testing.assert_frame_equal(board, board_orig)
