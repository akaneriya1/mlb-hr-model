"""Phase 5C Stage C0: plausibility quarantine for the odds join.

The 2026-08-06 incident: williamhill_us posted partial placeholder
boards (+4000 stubs) for two late games; the quotes were single-book,
Yes-only (fallback devig, overround never observed) and joined silently
— Pete Alonso carried market_implied 0.023 against model 0.233. The
quarantine rule is mechanical and pre-registered: single-book AND no
No-side quote AND (implied < 0.03 vs model > 0.10, or implied > 0.55
vs model < 0.05).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrmodel.market.devig import quarantine_mask


def _mask(implied, model, n_books, has_no):
    return quarantine_mask(pd.Series(implied), pd.Series(model),
                           pd.Series(n_books), pd.Series(has_no))


def test_quarantines_placeholder_stub():
    # the Alonso case: +4000 single-book stub vs a 0.23 model
    m = _mask([0.0226], [0.2334], [1], [False])
    assert m.tolist() == [True]


def test_quarantines_extreme_high_side():
    m = _mask([0.60], [0.03], [1], [False])
    assert m.tolist() == [True]


def test_multi_book_never_quarantined():
    # same extreme divergence but cross-book validated
    m = _mask([0.0226, 0.60], [0.2334, 0.03], [2, 3], [False, False])
    assert m.tolist() == [False, False]


def test_no_side_validates_the_book():
    # a single book quoting BOTH sides observed its own overround
    m = _mask([0.0226], [0.2334], [1], [True])
    assert m.tolist() == [False]


def test_plausible_single_book_kept():
    # fringe player: market and model agree he's a longshot
    m = _mask([0.0226, 0.045], [0.018, 0.06], [1, 1], [False, False])
    assert m.tolist() == [False, False]


def test_nan_inputs_never_quarantine():
    m = _mask([np.nan, 0.02, 0.02], [0.20, np.nan, 0.20],
              [1, 1, np.nan], [False, False, False])
    # NaN implied / NaN model -> no verdict; NaN n_books counts as
    # unvalidated (0 books) so the third row IS quarantined
    assert m.tolist() == [False, False, True]


def test_join_market_nulls_implied_and_edge(tmp_path, monkeypatch):
    """Integration: _join_market must flag, null implied+edge, and keep
    the price columns visible on a quarantined row."""
    from hrmodel.market import daily_collect
    from hrmodel.model import predict as P

    live = pd.DataFrame({
        "game_pk": [1, 1], "batter_id": [100, 200], "snapshot": ["live"] * 2,
        "implied_prob": [0.0226, 0.25], "n_books": [1, 3],
        "best_price": [4000, 300], "best_book": ["stub_book", "ok_book"],
        "n_books_no": [0, 2], "no_best_price": [np.nan, -400.0],
        "no_best_book": [None, "ok_book"],
        "official_date": ["2099-01-01"] * 2,
    })
    p = tmp_path / "live_date=2099-01-01.parquet"
    live.to_parquet(p, index=False)
    monkeypatch.setattr(daily_collect, "live_path", lambda d: p)

    feats = pd.DataFrame({"game_pk": [1, 1], "batter": [100, 200],
                          "batter_name": ["Star Guy", "Solid Guy"],
                          "p_hr": [0.23, 0.20]})
    out = P._join_market(feats, "2099-01-01")

    assert out["market_quarantined"].tolist() == [1, 0]
    assert np.isnan(out.loc[0, "market_implied"])
    assert np.isnan(out.loc[0, "market_edge"])
    assert out.loc[0, "market_best_price"] == 4000      # transparency
    assert abs(out.loc[1, "market_edge"] - (-0.05)) < 1e-9
