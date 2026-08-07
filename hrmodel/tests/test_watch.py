"""Unit tests for the Phase 5D watch daemon's trigger path: pure change
detection plus ``poll_once`` with injected fetch/predict/collect — a
simulated lineup change and a simulated probable-pitcher change must
fire a re-predict and render a CHANGE REPORT; in-progress games must
never trigger anything."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hrmodel import config
from hrmodel.watch import (WatchState, detect_changes, is_pending,
                           poll_once, snapshot_day)

NOW = pd.Timestamp("2026-08-06T22:00:00Z")


def _games(home_prob_id=None, home_prob_name=None,
           fp1="2026-08-07T02:10:00Z", status1="Scheduled",
           abstract1="Preview") -> pd.DataFrame:
    """Two games: game 1 pending (first pitch in the future), game 2
    already in progress."""
    return pd.DataFrame([
        dict(game_pk=1, game_datetime_utc=fp1, abstract_status=abstract1,
             status=status1, home_team="Seattle Mariners",
             away_team="Chicago White Sox",
             home_probable_id=home_prob_id, home_probable_name=home_prob_name,
             away_probable_id=200, away_probable_name="Away Starter"),
        dict(game_pk=2, game_datetime_utc="2026-08-06T23:10:00Z",
             abstract_status="Live", status="In Progress",
             home_team="New York Yankees", away_team="Boston Red Sox",
             home_probable_id=300, home_probable_name="P Home",
             away_probable_id=301, away_probable_name="P Away"),
    ])


def _lineup(pk: int, side: str, ids_slots: list[tuple[int, int]],
            prefix: str = "H") -> pd.DataFrame:
    return pd.DataFrame([
        dict(game_pk=pk, side=side, batter_id=b, lineup_slot=s,
             batter_name=f"{prefix}{b}")
        for b, s in ids_slots])


def _posted(pk=1, side="home", swap=False, scratch=False):
    ids_slots = [(10 + i, i + 1) for i in range(9)]
    if swap:  # slot move: batters 10 and 11 trade slots 1 and 2
        ids_slots[0] = (10, 2)
        ids_slots[1] = (11, 1)
    if scratch:  # batter 18 out, 99 in
        ids_slots[8] = (99, 9)
    return _lineup(pk, side, ids_slots)


def test_pending_definition():
    snap = snapshot_day(_games(), _posted())
    assert is_pending(snap[1], NOW)
    assert not is_pending(snap[2], NOW)          # Live
    late = snapshot_day(_games(fp1="2026-08-06T21:00:00Z"), None)
    assert not is_pending(late[1], NOW)          # first pitch passed


def test_lineup_and_probable_triggers_pending_only():
    prev = snapshot_day(_games(), _posted())
    # game 1: lineup swap + scratch AND probable first announced;
    # game 2 (in progress): lineup churn that must NOT trigger
    churn = _lineup(2, "home", [(500 + i, i + 1) for i in range(9)], "L")
    cur = snapshot_day(_games(home_prob_id=555, home_prob_name="New Guy"),
                       pd.concat([_posted(swap=True, scratch=True), churn]))
    trig = detect_changes(prev, cur, NOW)
    assert trig and all(t["game_pk"] == 1 for t in trig)
    types = {t["type"] for t in trig}
    assert types == {"lineup changed", "probable first announced"}
    lc = next(t for t in trig if t["type"] == "lineup changed")
    assert "H18" in lc["detail"] and "H99" in lc["detail"]  # scratch
    assert "1→2" in lc["detail"]                            # slot move


def test_probable_change_game_time_postponement():
    prev = snapshot_day(_games(home_prob_id=555, home_prob_name="Old Guy"),
                        None)
    cur = snapshot_day(_games(home_prob_id=777, home_prob_name="New Guy",
                              fp1="2026-08-07T03:10:00Z"), None)
    types = {t["type"] for t in detect_changes(prev, cur, NOW)}
    assert types == {"probable changed", "game time changed"}
    post = snapshot_day(_games(status1="Postponed"), None)
    trig = detect_changes(prev, post, NOW)
    assert [t["type"] for t in trig] == ["postponed"]
    # lineup first posted
    cur2 = snapshot_day(_games(home_prob_id=555, home_prob_name="Old Guy"),
                        _posted())
    assert {t["type"] for t in detect_changes(prev, cur2, NOW)} == \
        {"lineup first posted"}


def _board_csv(p_hr_a=0.20, rank_hit_a=2, quarantined_b=0):
    return pd.DataFrame(dict(
        batter_name=["A", "B", "C"],
        team=["Seattle Mariners", "Seattle Mariners", "New York Yankees"],
        p_hr=[p_hr_a, 0.10, 0.30],
        p_hybrid=[p_hr_a - 0.02, np.nan, 0.25],
        rank_hit=[rank_hit_a, 26, 1],
        rank_disc=[1, 2, 3],
        rank_hybrid=[2, np.nan, 1],
        market_quarantined=[0, quarantined_b, 0]))


@pytest.fixture()
def _tmp_dirs(tmp_path, monkeypatch):
    import hrmodel.watch as watch_mod
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "predictions")
    monkeypatch.setattr(watch_mod, "WATCH_LOG_DIR", tmp_path / "watch_log")
    config.PREDICTIONS_DIR.mkdir(parents=True)
    return tmp_path


def test_poll_once_trigger_path(_tmp_dirs):
    """Baseline poll never predicts; a simulated lineup change fires the
    re-predict exactly once, renders a CHANGE REPORT with board moves,
    and respects the >= 10 min odds rate limit; in-progress churn alone
    fires nothing."""
    date = "2026-08-06"
    calls = {"predict": 0, "collect": 0}
    feeds = [(_games(), _posted())]

    def fetch_fn(_d):
        return feeds[-1]

    def predict_fn(_d):
        calls["predict"] += 1
        df = _board_csv(p_hr_a=0.26, rank_hit_a=1, quarantined_b=1)
        # C (non-pending team) also moves — must NOT appear in Δ lists
        df.loc[df["batter_name"] == "C", "p_hr"] = 0.35
        df.to_csv(config.PREDICTIONS_DIR / f"{date}.csv", index=False)

    def collect_fn(_d):
        calls["collect"] += 1
        return 42

    state = WatchState()
    kw = dict(fetch_fn=fetch_fn, predict_fn=predict_fn,
              collect_fn=collect_fn, echo=lambda *_: None)
    # poll 1: baseline snapshot — no triggers, no predict
    r1 = poll_once(date, state, now=NOW, **kw)
    assert r1["triggers"] == [] and calls["predict"] == 0
    assert (r1["pending"], r1["in_progress"], r1["final"]) == (1, 1, 0)
    # poll 2: only the in-progress game's lineup churns — nothing fires
    churn = _lineup(2, "home", [(500 + i, i + 1) for i in range(9)], "L")
    feeds.append((_games(), pd.concat([_posted(), churn])))
    r2 = poll_once(date, state, now=NOW + pd.Timedelta(minutes=5), **kw)
    assert r2["triggers"] == [] and calls["predict"] == 0
    # poll 3: pending game's lineup changes — predict + collect fire,
    # CHANGE REPORT renders with board entrants/exits and Δ moves
    _board_csv().to_csv(config.PREDICTIONS_DIR / f"{date}.csv", index=False)
    feeds.append((_games(),
                  pd.concat([_posted(swap=True, scratch=True), churn])))
    t3 = NOW + pd.Timedelta(minutes=10)
    r3 = poll_once(date, state, now=t3, **kw)
    assert [t["type"] for t in r3["triggers"]] == ["lineup changed"]
    assert calls == {"predict": 1, "collect": 1}
    rep = r3["report"]
    assert "CHANGE REPORT" in rep and "lineup changed" in rep
    assert "live snapshot refreshed (42 rows)" in rep
    # A entered Board 1 (rank 2 -> 1 kept membership; C fell to 26? no —
    # predict wrote rank_hit C=1... A rank 1, old A rank 2: no entrant) —
    # entrant/exit assertions use the quarantine + move lines instead:
    assert "new quarantine flags: B" in rep
    assert "A: 0.2000 → 0.2600 (+0.0600)" in rep       # pending-team move
    assert "C:" not in rep.split("|Δp_hr|")[1].split("|Δp_hybrid|")[0]
    # poll 4: another change 5 min later — predict fires again, odds
    # pull is SKIPPED by the >= 10 min rule
    feeds.append((_games(home_prob_id=555, home_prob_name="New Guy"),
                  pd.concat([_posted(swap=True, scratch=True), churn])))
    r4 = poll_once(date, state, now=t3 + pd.Timedelta(minutes=5), **kw)
    assert [t["type"] for t in r4["triggers"]] == ["probable first announced"]
    assert calls == {"predict": 2, "collect": 1}
    assert "pull skipped" in r4["report"]
    # per-day trigger log exists and records the triggers
    log = (_tmp_dirs / "watch_log" / f"{date}.log").read_text()
    assert "TRIGGER" in log and "lineup changed" in log


def test_poll_once_ignores_started_games_entirely(_tmp_dirs):
    """A pending game that has gone Live between polls produces no
    trigger even if its feed changed at the transition."""
    date = "2026-08-06"
    calls = {"predict": 0}
    g_pending = _games(fp1="2026-08-06T22:30:00Z")
    g_started = _games(fp1="2026-08-06T22:30:00Z", abstract1="Live",
                       status1="In Progress", home_prob_id=999,
                       home_prob_name="Mid-game Guy")
    feeds = [(g_pending, _posted())]

    def fetch_fn(_d):
        return feeds[-1]

    def predict_fn(_d):
        calls["predict"] += 1

    state = WatchState()
    poll_once(date, state, now=NOW, fetch_fn=fetch_fn,
              predict_fn=predict_fn, collect_fn=lambda d: 0,
              echo=lambda *_: None)
    feeds.append((g_started, _posted(swap=True)))
    r = poll_once(date, state, now=NOW + pd.Timedelta(hours=1),
                  fetch_fn=fetch_fn, predict_fn=predict_fn,
                  collect_fn=lambda d: 0, echo=lambda *_: None)
    assert r["triggers"] == [] and calls["predict"] == 0
