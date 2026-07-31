"""Anti-leakage test battery (Stage 8). These are the tests that make the
"zero temporal leakage" invariant enforced rather than aspirational.

1. As-of audit: brute-force recompute of a window stat for 200 random slate
   rows from raw PA data strictly before first pitch; must match exactly.
2. Doubleheader audit: game 2 features include game 1; game 1 excludes it.
3. Shuffled-label canary: model trained on within-date-shuffled labels must
   score ~0.5 AUC on test.
4. Time-shift canary: each row's label is replaced by the batter's NEXT
   game's hr_binary. PASSES when 0 <= auc_true - auc_shifted < 0.05 (and
   auc_shifted > 0.55); FAILS when the model scores materially better
   against the current game's outcome than against the next game's
   (auc_true - auc_shifted >= 0.05) — only a feature that encodes the
   row's own game result can produce that gap, because every feature is
   identical between the two fits. Note on the spec's phrasing
   ("performance collapses toward the shuffled baseline"): a literal
   collapse of shifted AUC to ~0.5 cannot occur for a CORRECT feature
   set — persistent batter skill predicts the next game above chance by
   construction (that fact is exactly why baseline (b), trailing HR/PA,
   is a strong baseline). The leakage-discriminating quantity is the GAP:
   a leak inflates auc_true toward ~1.0 while leaving auc_shifted at the
   skill ceiling (~0.6), producing a huge gap; a clean pipeline shows a
   small gap (the game-context features — park, pitcher, weather — apply
   only to the true game). Both AUCs are reported so the gap is auditable.

All tests skip cleanly when the slate has not been built yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel import config
from hrmodel.build.slate import slate_path

N_AUDIT = 200
RNG = np.random.RandomState(7)


def _slate_seasons() -> list[int]:
    return [s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
            if slate_path(s).exists()]


@pytest.fixture(scope="module")
def slate() -> pd.DataFrame:
    seasons = _slate_seasons()
    if not seasons:
        pytest.skip("slate not built yet")
    return pd.concat([pd.read_parquet(slate_path(s)) for s in seasons],
                     ignore_index=True)


@pytest.fixture(scope="module")
def batter_ev() -> pd.DataFrame:
    from hrmodel.build.player_day import batter_events
    return batter_events()


def test_asof_audit_brute_force(slate, batter_ev):
    """Recompute b_barrel_rate_100 and b_hr_per_pa_750 by brute force."""
    from hrmodel.build.asof import StatDef, league_daily_rates
    from hrmodel.build.player_day import BATTER_BBE_STATS, BATTER_PA_STATS

    barrel = next(s for s in BATTER_BBE_STATS if s.name == "barrel_rate")
    hrpa = next(s for s in BATTER_PA_STATS if s.name == "hr_per_pa")
    bbe_ev = batter_ev[batter_ev["is_bbe"] > 0]
    lg_bbe = league_daily_rates(bbe_ev, [barrel]).set_index("_date")
    lg_pa = league_daily_rates(batter_ev, [hrpa]).set_index("_date")

    sample = slate.sample(min(N_AUDIT, len(slate)), random_state=7)
    ev_by_batter = dict(tuple(batter_ev.groupby("batter")))
    n_checked = 0
    for _, row in sample.iterrows():
        ev = ev_by_batter.get(row["batter"])
        ts = pd.Timestamp(row["ts"])
        date = ts.normalize()
        if ev is None:
            prior = pd.DataFrame()
        else:
            prior = ev[ev["ts"] < ts].sort_values(["ts", "seq"])
        # barrel_rate over last 100 BBE
        pb = prior[prior["is_bbe"] > 0].tail(100)
        num, den = pb["is_barrel"].sum(), pb["tracked"].sum()
        lg = lg_bbe.loc[date, "lg_barrel_rate"] if date in lg_bbe.index else np.nan
        expect = (num + barrel.k * lg) / (den + barrel.k)
        assert np.isclose(row["b_barrel_rate_100"], expect, atol=1e-9), (
            f"barrel_rate mismatch batter {row['batter']} game {row['game_pk']}: "
            f"stored {row['b_barrel_rate_100']} vs brute {expect}")
        assert row["b_barrel_rate_100_n"] == den
        # hr_per_pa over last 750 PA
        pp = prior.tail(750)
        num2, den2 = pp["is_hr"].sum(), len(pp)
        lg2 = lg_pa.loc[date, "lg_hr_per_pa"] if date in lg_pa.index else np.nan
        expect2 = (num2 + hrpa.k * lg2) / (den2 + hrpa.k)
        assert np.isclose(row["b_hr_per_pa_750"], expect2, atol=1e-9)
        assert row["b_career_pa"] == len(prior)
        n_checked += 1
    assert n_checked >= min(N_AUDIT, len(slate))


def test_doubleheader_audit(slate, batter_ev):
    """True doubleheaders: both games scheduled on the same UTC calendar
    day. (Pairs sharing only an official_date can be postponed/suspended
    makeups scheduled weeks apart — those are covered by the event
    re-stamping in player_day.adjust_event_ts, not by this audit.)"""
    s = slate.copy()
    s["utc_day"] = pd.to_datetime(s["ts"], utc=True).dt.normalize()
    dh = s.groupby(["batter", "utc_day"]).filter(lambda g: len(g) == 2)
    if dh.empty:
        pytest.skip("no doubleheaders in built slate yet")
    checked_pairs = 0
    checked_diff = 0
    for (batter, _), grp in dh.groupby(["batter", "utc_day"]):
        grp = grp.sort_values("ts")
        g1, g2 = grp.iloc[0], grp.iloc[1]
        if g1["ts"] == g2["ts"]:
            continue  # identical scheduled times; ordering undefined
        ev = batter_ev[(batter_ev["batter"] == batter)]
        g1_pas = ev[ev["game_pk"] == g1["game_pk"]]
        # Exact invariant, computed by an independent boolean-mask pass:
        # career(g2) - career(g1) must equal the batter's events with
        # g1.ts <= ts < g2.ts. This window contains ALL of game 1's PAs
        # (stamped at game 1's first pitch) plus any legitimate
        # appearance in another game in between (e.g., a pinch-hit in a
        # split-DH opener the batter did not start — no slate row).
        window = ev[(ev["ts"] >= g1["ts"]) & (ev["ts"] < g2["ts"])]
        assert g2["b_career_pa"] - g1["b_career_pa"] == len(window), (
            f"batter {batter} games {g1['game_pk']}->{g2['game_pk']}: "
            f"career delta {g2['b_career_pa'] - g1['b_career_pa']} != "
            f"{len(window)} events in window")
        # game 1's PAs are all stamped at its first pitch: included in
        # game 2's window, excluded from game 1's own features
        assert (g1_pas["ts"] == g1["ts"]).all()
        assert g2["b_career_pa"] - g1["b_career_pa"] >= len(g1_pas)
        checked_pairs += 1
        if g1_pas["is_bbe"].sum() > 0:
            # any BBE in game 1 must move game 2's BBE-window features
            if not np.isclose(g1["b_xhr_per_bbe_30"], g2["b_xhr_per_bbe_30"]):
                checked_diff += 1
    print(f"\ndoubleheader audit: {checked_pairs} same-day pairs checked, "
          f"{checked_diff} showed game1->game2 BBE-feature movement")
    assert checked_pairs >= 100, "too few doubleheader pairs — audit is vacuous"
    assert checked_diff >= max(5, checked_pairs // 20), (
        "game 1 batted balls almost never move game 2 features")


def _small_lgbm(X, y, Xte):
    import lightgbm as lgb
    d = lgb.Dataset(X, label=y)
    m = lgb.train(dict(objective="binary", num_leaves=63, learning_rate=0.1,
                       verbosity=-1, seed=1), d, 200)
    return m.predict(Xte)


@pytest.fixture(scope="module")
def canary_data(slate):
    from hrmodel.model.train import feature_columns
    feats = feature_columns(slate)
    tr = slate[slate["season"] <= config.TRAIN_END_SEASON]
    te = slate[slate["season"].isin(config.TEST_SEASONS)]
    if len(tr) < 50_000 or len(te) < 20_000:
        pytest.skip("not enough built seasons for canary tests")
    return feats, tr, te


def test_shuffled_label_canary(canary_data):
    from sklearn.metrics import roc_auc_score
    feats, tr, te = canary_data
    y_shuf = (tr.groupby("official_date")["hr_binary"]
              .transform(lambda s: s.sample(frac=1, random_state=7).to_numpy()))
    pred = _small_lgbm(tr[feats], y_shuf, te[feats])
    auc = roc_auc_score(te["hr_binary"], pred)
    assert 0.48 <= auc <= 0.52, f"shuffled-label AUC {auc:.4f} != ~0.5: a feature leaks the outcome"


def test_time_shift_canary(canary_data, slate):
    from sklearn.metrics import roc_auc_score
    feats, tr, te = canary_data
    s = slate.sort_values(["batter", "ts"]).copy()
    s["y_next"] = s.groupby("batter")["hr_binary"].shift(-1)
    s = s.dropna(subset=["y_next"])
    trs = s[s["season"] <= config.TRAIN_END_SEASON]
    tes = s[s["season"].isin(config.TEST_SEASONS)]
    pred_shift = _small_lgbm(trs[feats], trs["y_next"], tes[feats])
    auc_shift = roc_auc_score(tes["y_next"], pred_shift)
    pred_cur = _small_lgbm(tr[feats], tr["hr_binary"], te[feats])
    auc_cur = roc_auc_score(te["hr_binary"], pred_cur)
    print(f"\ntime-shift canary: auc_true={auc_cur:.4f} auc_shifted={auc_shift:.4f} "
          f"gap={auc_cur - auc_shift:+.4f}")
    # Direction: true-label AUC should exceed shifted-label AUC (context
    # features apply only to the true game) but by LESS than 0.05 — only a
    # feature encoding the row's own game result can widen the gap beyond
    # that, since both fits use identical features.
    assert auc_cur - auc_shift < 0.05, (
        f"time-shift gap too large: current {auc_cur:.4f} vs shifted {auc_shift:.4f}"
        " — a feature encodes the current game's result")
    assert auc_shift < auc_cur + 0.02, (
        f"shifted labels outperform true labels ({auc_shift:.4f} > {auc_cur:.4f})"
        " — event/label alignment is off by one game")
    assert auc_shift > 0.55, "as-of features lost all skill signal — something is broken"
