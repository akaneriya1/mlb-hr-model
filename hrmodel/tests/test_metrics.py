"""Unit tests for the canonical metrics module (hrmodel/metrics.py)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import metrics as M


@pytest.fixture(scope="module")
def synth():
    rng = np.random.RandomState(0)
    n = 30_000
    p = rng.beta(2, 14, n)
    y = (rng.rand(n) < p).astype(float)          # perfectly calibrated
    dates = np.sort(rng.randint(0, 120, n))
    return y, p, dates


def test_ece_small_when_calibrated(synth):
    y, p, _ = synth
    e, e_top = M.ece_report(y, p)
    assert e < 0.01 and e_top < 0.02
    assert M.ece(y, p) == pytest.approx(e)


def test_ece_detects_overconfidence(synth):
    y, p, _ = synth
    assert M.top_decile_gap(y, np.clip(p * 1.5, 0, 1)) > 0.03


def test_basic_metrics_match_sklearn(synth):
    y, p, _ = synth
    m = M.basic_metrics(y, p)
    assert m["log_loss"] == pytest.approx(log_loss(y, p))
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))


def test_weighted_auc_unit_weights_equals_sklearn(synth):
    y, p, _ = synth
    p = np.round(p, 3)                            # force ties
    order, gid = M.prep_auc(p)
    assert M.weighted_auc(y, order, gid, np.ones(len(y))) == pytest.approx(
        roc_auc_score(y, p), abs=1e-12)


def test_paired_bootstrap_signs_and_point(synth):
    y, p, dates = synth
    worse = np.clip(p * 1.3, 1e-6, 1 - 1e-6)
    r = M.paired_date_block_bootstrap(y, dates, {"good": p, "bad": worse},
                                      [("good", "bad")], n_boot=300)
    d = r["good - bad"]["logloss"]
    point = log_loss(y, M.clip_probs(p)) - log_loss(y, worse)
    assert d["delta"] == pytest.approx(point, rel=1e-9)
    assert d["ci95"][1] < 0 and d["share_below_zero"] == 1.0
    assert r["_meta"]["n_dates"] == len(np.unique(dates))


def test_paired_bootstrap_identical_is_zero(synth):
    y, p, dates = synth
    r = M.paired_date_block_bootstrap(y, dates, {"a": p, "b": p.copy()},
                                      [("a", "b")], n_boot=50)
    assert r["a - b"]["logloss"]["ci95"] == [0.0, 0.0]


def test_day_block_ratio_ci_brackets_estimate():
    rng = np.random.RandomState(1)
    nums, dens = rng.rand(40), rng.randint(5, 20, 40).astype(float)
    est, lo, hi = M.day_block_ratio_ci(nums, dens)
    assert lo <= est <= hi
    assert np.isnan(M.day_block_ratio_ci([1.0], [2.0])[1])


def test_divergence_quintile_overshoot_zero_when_model_equals_truth(synth):
    y, p, _ = synth
    rng = np.random.RandomState(3)
    mkt = np.clip(p * np.exp(rng.normal(0, 0.3, len(p))), 0.01, 0.5)
    assert abs(M.divergence_quintile_overshoot(y, p, mkt)) < 0.02
