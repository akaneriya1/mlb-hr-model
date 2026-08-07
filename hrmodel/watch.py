"""Event-driven rescoring daemon (Phase 5D).

``python -m hrmodel watch [--interval 300]``

During a run window (default 09:00-23:00 local) the daemon polls the
StatsAPI schedule/lineup feed for today every ``--interval`` seconds and
detects MATERIAL changes only for games whose first pitch is still in
the future. In-progress and final games are excluded from change
detection entirely: their lineup feeds mutate with pinch hitters and
substitutions, and those are not triggers.

Material changes per pending game:
- lineup first posted;
- posted lineup changed (scratch / swap / slot move);
- probable pitcher changed or first announced (or withdrawn);
- game time changed;
- postponement.

On any trigger: pull a live odds snapshot (rate-limited to >= 10 min
between pulls regardless of triggers), re-run predict for today
in-process (no --refresh; the full board output goes to the day's watch
log, not the terminal), archive as usual (predict does this itself), and
print a compact CHANGE REPORT: what triggered per affected game, board
entrants/exits on Boards 1/2/5, the 5 largest |Δp_hr| and |Δp_hybrid|
moves old→new computed over pending games only, and new quarantine
flags if any.

Every poll prints a heartbeat line with pending / in-progress / final
game counts so silence is diagnosable. All heartbeats, triggers, and
reports append to ``data/reports/watch_log/YYYY-MM-DD.log``. Ctrl-C
stops cleanly. The first poll establishes the baseline snapshot and
never triggers. No notifications beyond the terminal.

Pure operations: no model, feature, or archive semantics change here —
the daemon only re-runs the existing collect-odds + predict routine.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import logging
import time
from dataclasses import dataclass

import pandas as pd

from hrmodel import config

log = logging.getLogger(__name__)

WATCH_LOG_DIR = config.REPORTS_DIR / "watch_log"
ODDS_MIN_INTERVAL_S = 600      # >= 10 min between odds pulls, always
N_TOP_MOVES = 5
BOARD_SIZE = 25                # Boards 1/2/5 are all top-25 tables
WINDOW_START_DEFAULT = "09:00"
WINDOW_END_DEFAULT = "23:00"


# ---------------------------------------------------------------------------
# Snapshots + change detection (pure; unit-tested in test_watch.py)
# ---------------------------------------------------------------------------
def snapshot_day(games: pd.DataFrame, lineups: pd.DataFrame) -> dict[int, dict]:
    """Compact per-game state from a ``fetch_day`` result: first pitch,
    status, probables, and the POSTED lineup per side (projected lineups
    never enter the snapshot — only what the feed actually posts)."""
    snap: dict[int, dict] = {}
    for _, g in games.iterrows():
        pk = int(g["game_pk"])

        def _prob(side: str) -> tuple[int | None, str | None]:
            pid = g.get(f"{side}_probable_id")
            name = g.get(f"{side}_probable_name")
            return (int(pid) if pd.notna(pid) else None,
                    str(name) if pd.notna(name) else None)

        snap[pk] = {
            "fp": pd.to_datetime(g["game_datetime_utc"], utc=True),
            "abstract": str(g.get("abstract_status") or ""),
            "status": str(g.get("status") or ""),
            "home": str(g["home_team"]), "away": str(g["away_team"]),
            "probables": {"home": _prob("home"), "away": _prob("away")},
            "lineups": {"home": (), "away": ()},
        }
    if lineups is not None and not lineups.empty:
        for (pk, side), grp in lineups.groupby(["game_pk", "side"]):
            if int(pk) in snap:
                grp = grp.sort_values("lineup_slot")
                snap[int(pk)]["lineups"][side] = tuple(
                    (int(s), int(b), str(n)) for s, b, n in
                    zip(grp["lineup_slot"], grp["batter_id"],
                        grp["batter_name"]))
    return snap


def is_pending(g: dict, now: pd.Timestamp) -> bool:
    """A game qualifies for change detection iff its first pitch is still
    in the future and it is not already Live/Final."""
    return g["abstract"] not in ("Live", "Final") and g["fp"] > now


def _lineup_diff(old: tuple, new: tuple) -> str:
    o = {b: (s, n) for s, b, n in old}
    nw = {b: (s, n) for s, b, n in new}
    parts = []
    outs = [o[b][1] for b in o if b not in nw]
    ins = [nw[b][1] for b in nw if b not in o]
    moved = [f"{nw[b][1]} {o[b][0]}→{nw[b][0]}"
             for b in o if b in nw and o[b][0] != nw[b][0]]
    if outs:
        parts.append("out: " + ", ".join(outs))
    if ins:
        parts.append("in: " + ", ".join(ins))
    if moved:
        parts.append("moved: " + ", ".join(moved))
    return "; ".join(parts) or "order unchanged"


def detect_changes(prev: dict[int, dict], cur: dict[int, dict],
                   now: pd.Timestamp) -> list[dict]:
    """Material changes between two snapshots, PENDING GAMES ONLY.
    A game that has gone Live/Final since the last poll produces no
    triggers (its transition is not material; its feed churn is pinch
    hitters). A game appearing for the first time becomes baseline."""
    triggers: list[dict] = []
    for pk, c in sorted(cur.items()):
        p = prev.get(pk)
        if p is None:
            continue
        label = f"{c['away']} @ {c['home']} ({pk})"
        was_pending = is_pending(p, now)
        # postponement of a pending game — checked before the both-pending
        # gate because the status flip itself may end pending-ness
        if was_pending and "postponed" in c["status"].lower() \
                and "postponed" not in p["status"].lower():
            triggers.append({"game_pk": pk, "label": label,
                             "type": "postponed",
                             "detail": f"status {p['status'] or '?'} → "
                                       f"{c['status']}"})
            continue
        if not (was_pending and is_pending(c, now)):
            continue
        if c["fp"] != p["fp"]:
            triggers.append({"game_pk": pk, "label": label,
                             "type": "game time changed",
                             "detail": f"{p['fp']:%H:%M}Z → {c['fp']:%H:%M}Z"})
        for side in ("home", "away"):
            (oid, oname), (nid, nname) = p["probables"][side], c["probables"][side]
            if oid != nid:
                if oid is None:
                    typ = "probable first announced"
                    det = f"{side}: {nname or nid}"
                elif nid is None:
                    typ = "probable withdrawn"
                    det = f"{side}: {oname or oid} → (none)"
                else:
                    typ = "probable changed"
                    det = f"{side}: {oname or oid} → {nname or nid}"
                triggers.append({"game_pk": pk, "label": label,
                                 "type": typ, "detail": det})
            lo, ln = p["lineups"][side], c["lineups"][side]
            if not lo and ln:
                triggers.append({"game_pk": pk, "label": label,
                                 "type": "lineup first posted",
                                 "detail": f"{side}: {len(ln)} batters"})
            elif lo and ln and lo != ln:
                triggers.append({"game_pk": pk, "label": label,
                                 "type": "lineup changed",
                                 "detail": f"{side}: {_lineup_diff(lo, ln)}"})
    return triggers


# ---------------------------------------------------------------------------
# Board comparison (pure)
# ---------------------------------------------------------------------------
def board_moves(old: pd.DataFrame, new: pd.DataFrame,
                pending_teams: set[str]) -> dict:
    """Old-vs-new board CSV comparison: entrants/exits on Boards 1/2/5
    (full slate — a board seat is a board seat), the top |Δp_hr| and
    |Δp_hybrid| moves over PENDING-game rows only, and newly quarantined
    market rows. Rows join on (batter_name, team)."""
    def _key(df: pd.DataFrame) -> pd.Series:
        return df["batter_name"].astype(str) + "|" + df["team"].astype(str)

    o, n = old.copy(), new.copy()
    o["_k"], n["_k"] = _key(o), _key(n)
    out: dict = {"boards": {}, "moves": {}, "quarantined": []}
    for bname, col in (("Board 1 (hit-rate)", "rank_hit"),
                       ("Board 2 (discovery)", "rank_disc"),
                       ("Board 5 (hybrid)", "rank_hybrid")):
        def members(df: pd.DataFrame) -> set[str]:
            if col not in df.columns:
                return set()
            r = pd.to_numeric(df[col], errors="coerce")
            return set(df.loc[r <= BOARD_SIZE, "_k"])
        ms_o, ms_n = members(o), members(n)
        out["boards"][bname] = {
            "in": sorted(k.split("|")[0] for k in ms_n - ms_o),
            "out": sorted(k.split("|")[0] for k in ms_o - ms_n)}

    oo = (o[["_k", "p_hr", "p_hybrid", "market_quarantined"]]
          .rename(columns={"p_hr": "p_hr_old", "p_hybrid": "p_hybrid_old",
                           "market_quarantined": "q_old"})
          .drop_duplicates("_k"))
    m = n.merge(oo, on="_k", how="left")
    pend = m[m["team"].isin(pending_teams)].copy()
    for col in ("p_hr", "p_hybrid"):
        d = (pd.to_numeric(pend[col], errors="coerce")
             - pd.to_numeric(pend[f"{col}_old"], errors="coerce"))
        top = (pend.assign(_d=d.abs(), _s=d).dropna(subset=["_d"])
               .nlargest(N_TOP_MOVES, "_d"))
        out["moves"][col] = [
            {"name": str(r["batter_name"]),
             "old": float(r[f"{col}_old"]), "new": float(r[col]),
             "delta": float(r["_s"])}
            for _, r in top.iterrows() if r["_d"] > 0]

    q_new = pd.to_numeric(m["market_quarantined"], errors="coerce").fillna(0) == 1
    q_old = pd.to_numeric(m["q_old"], errors="coerce").fillna(0) == 1
    out["quarantined"] = sorted(m.loc[q_new & ~q_old, "batter_name"].astype(str))
    return out


def render_change_report(date: str, triggers: list[dict], odds_note: str,
                         moves: dict | None, now: pd.Timestamp) -> str:
    stamp = now.tz_convert(dt.datetime.now().astimezone().tzinfo)
    lines = [f"======== CHANGE REPORT {date} {stamp:%H:%M:%S} local ========",
             "triggered by:"]
    by_game: dict[str, list[dict]] = {}
    for t in triggers:
        by_game.setdefault(t["label"], []).append(t)
    for label, ts in by_game.items():
        lines.append(f"  {label}:")
        for t in ts:
            lines.append(f"    - {t['type']} — {t['detail']}")
    lines.append(f"odds: {odds_note}")
    if moves is None:
        lines.append("board comparison unavailable (no prior board CSV "
                     "for today)")
    else:
        lines.append("board entrants/exits (full slate):")
        for bname, io_ in moves["boards"].items():
            if io_["in"] or io_["out"]:
                bits = []
                if io_["in"]:
                    bits.append("in — " + ", ".join(io_["in"]))
                if io_["out"]:
                    bits.append("out — " + ", ".join(io_["out"]))
                lines.append(f"  {bname}: " + "; ".join(bits))
            else:
                lines.append(f"  {bname}: (no change)")
        for col, tag in (("p_hr", "|Δp_hr|"), ("p_hybrid", "|Δp_hybrid|")):
            mv = moves["moves"].get(col, [])
            lines.append(f"largest {tag} over pending games:")
            if not mv:
                lines.append("  (no moved pairs)")
            for r in mv:
                lines.append(f"  {r['name']}: {r['old']:.4f} → "
                             f"{r['new']:.4f} ({r['delta']:+.4f})")
        q = moves["quarantined"]
        lines.append("new quarantine flags: "
                     + (", ".join(q) if q else "(none)"))
    lines.append("=" * len(lines[0]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Daemon
# ---------------------------------------------------------------------------
@dataclass
class WatchState:
    prev: dict | None = None
    last_odds_pull: pd.Timestamp | None = None
    n_polls: int = 0
    n_triggers: int = 0


def _log_lines(date: str, text: str) -> None:
    WATCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with (WATCH_LOG_DIR / f"{date}.log").open("a") as f:
        for ln in text.splitlines():
            f.write(f"{stamp} {ln}\n")


def _collect_live(date: str) -> int:
    from hrmodel.market.daily_collect import live_today
    from hrmodel.market.ingest_odds import Credits
    return len(live_today(date, Credits()))


def poll_once(date: str, state: WatchState, *,
              fetch_fn=None, predict_fn=None, collect_fn=None,
              now: pd.Timestamp | None = None, echo=print) -> dict:
    """One poll cycle: snapshot, detect, and (on triggers) odds + predict
    + CHANGE REPORT. fetch/predict/collect are injectable for tests."""
    if fetch_fn is None or predict_fn is None:
        from hrmodel.model.predict import fetch_day, predict_date
        fetch_fn = fetch_fn or fetch_day
        predict_fn = predict_fn or (lambda d: predict_date(d))
    collect_fn = collect_fn or _collect_live
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    state.n_polls += 1

    games, lineups = fetch_fn(date)
    if games is None or games.empty:
        hb = f"heartbeat: no games for {date}"
        echo(hb)
        _log_lines(date, hb)
        return {"triggers": [], "n_games": 0}
    cur = snapshot_day(games, lineups)
    n_pending = sum(is_pending(g, now) for g in cur.values())
    n_final = sum(g["abstract"] == "Final" for g in cur.values())
    n_inprog = len(cur) - n_pending - n_final
    first = state.prev is None
    triggers = [] if first else detect_changes(state.prev, cur, now)
    state.prev = cur

    local = now.tz_convert(dt.datetime.now().astimezone().tzinfo)
    hb = (f"heartbeat {local:%H:%M:%S}: {len(cur)} games — "
          f"{n_pending} pending, {n_inprog} in-progress, {n_final} final"
          + ("; baseline snapshot established" if first
             else f"; {len(triggers)} trigger(s)"))
    echo(hb)
    _log_lines(date, hb)
    result = {"triggers": triggers, "n_games": len(cur),
              "pending": n_pending, "in_progress": n_inprog,
              "final": n_final, "report": None}
    if not triggers:
        return result

    state.n_triggers += len(triggers)
    for t in triggers:
        _log_lines(date, f"TRIGGER {t['label']}: {t['type']} — {t['detail']}")

    # live odds snapshot, rate-limited to >= 10 min regardless of triggers
    if state.last_odds_pull is None or \
            (now - state.last_odds_pull).total_seconds() >= ODDS_MIN_INTERVAL_S:
        try:
            n_rows = collect_fn(date)
            odds_note = f"live snapshot refreshed ({n_rows} rows)"
            state.last_odds_pull = now
        except Exception as e:  # noqa: BLE001 - a dead odds API never blocks re-scoring
            odds_note = (f"live snapshot FAILED ({e}) — predict joins the "
                         f"last stored snapshot")
    else:
        mins = (now - state.last_odds_pull).total_seconds() / 60
        odds_note = (f"pull skipped (last pull {mins:.1f} min ago; "
                     f">= 10 min apart)")

    # re-predict in-process (no --refresh); the full board tables go to
    # the watch log so the terminal stays compact
    csv_path = config.PREDICTIONS_DIR / f"{date}.csv"
    old = pd.read_csv(csv_path) if csv_path.exists() else None
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            predict_fn(date)
    except Exception as e:  # noqa: BLE001 - keep the daemon alive
        _log_lines(date, buf.getvalue())
        msg = f"re-predict FAILED: {e} — daemon continues"
        echo(msg)
        _log_lines(date, msg)
        return result
    _log_lines(date, buf.getvalue())

    moves = None
    if old is not None and csv_path.exists():
        new = pd.read_csv(csv_path)
        pending_teams = {g[s] for g in cur.values() if is_pending(g, now)
                        for s in ("home", "away")}
        moves = board_moves(old, new, pending_teams)
    report = render_change_report(date, triggers, odds_note, moves, now)
    echo(report)
    _log_lines(date, report)
    result["report"] = report
    return result


def watch(interval: int = 300, window_start: str = WINDOW_START_DEFAULT,
          window_end: str = WINDOW_END_DEFAULT, max_polls: int = 0,
          date: str | None = None) -> None:
    date = date or dt.date.today().isoformat()
    ws = dt.time.fromisoformat(window_start)
    we = dt.time.fromisoformat(window_end)
    state = WatchState()
    print(f"watch: {date}, poll every {interval}s inside {window_start}-"
          f"{window_end} local; odds pulls >= 10 min apart; Ctrl-C stops "
          f"cleanly (log: {WATCH_LOG_DIR / (date + '.log')})")
    try:
        while True:
            now_local = dt.datetime.now()
            if now_local.time() >= we:
                print(f"watch: past window end {window_end} local — "
                      f"stopping for the day ({state.n_polls} poll(s), "
                      f"{state.n_triggers} trigger(s))")
                return
            if now_local.time() < ws:
                target = dt.datetime.combine(now_local.date(), ws)
                wait = (target - now_local).total_seconds()
                print(f"watch: before window start {window_start} — "
                      f"sleeping {wait / 60:.0f} min")
                time.sleep(wait)
                continue
            t0 = time.time()
            try:
                poll_once(date, state)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - transient API failures
                msg = f"poll failed ({e}) — retrying next interval"
                print(msg)
                _log_lines(date, msg)
            if max_polls and state.n_polls >= max_polls:
                print(f"watch: --max-polls {max_polls} reached — stopping "
                      f"({state.n_triggers} trigger(s))")
                return
            time.sleep(max(0.0, interval - (time.time() - t0)))
    except KeyboardInterrupt:
        print(f"\nwatch: stopped by Ctrl-C after {state.n_polls} poll(s), "
              f"{state.n_triggers} trigger(s); log: "
              f"{WATCH_LOG_DIR / (date + '.log')}")
