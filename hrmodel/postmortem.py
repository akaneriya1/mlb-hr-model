"""Read-only postmortem grader for archived pre-first-pitch boards.

``python -m hrmodel postmortem [--date YYYY-MM-DD]``

Board selection is PER GAME (2026-08-04, second-daily-run support): each
game is graded against the latest archived board whose file mtime
precedes THAT game's first pitch (mtime, not the filename stamp, so
night-before runs qualify and retro re-runs of past dates never do). An
afternoon run therefore legitimately covers night games while early games
stay graded against the morning board; games that started before every
archived board are reported ungraded. Doubleheader pairs use the earlier
game's board for both.

For each completed day where at least one game has such a board:

1. List every player who homered that day (raw statcast daily file,
   ``events == 'home_run'``, restricted to the date's scheduled games)
   with the model's p_hr rank on his game's grading board, p_model,
   p_baseline, vs_norm, and which presentation table the row appeared on
   (main / radar / none). Membership is reconstructed with the current
   presentation rules and default knobs (blended main board = top 25 by
   score = logit(p_model) + 0.75*lift — archived ``score`` used when
   present; radar: baseline <= slate p40 and p_hr >= max(0.08, 1.5x
   baseline)) — the archive does not record the knobs a run used.
2. Summary lines: blended-main-board hits vs the model's own expectation
   (sum of those rows' p_hr), radar-table hits vs its expectation, the
   homerers' predicted-decile histogram (decile 1 = highest-p_hr tenth of
   the board) vs the calibrated per-decile expectation (sum of p_hr), and
   a late-coverage count: homerers present on their game's grading board
   but absent from the day's earliest board — what the second run buys.
3. Market drift: the board joined to the day's MORNING and CLOSING
   de-vigged consensus (the devigged archive when it covers the date,
   else de-vigged in memory from the raw odds store — nothing written).
   Among rows where |p_model - morning| >= 2pp, the fraction of closing
   lines that moved toward vs away from the model and the mean signed
   drift in the model's direction (+ = toward), with a pooled cumulative
   tally and 95% CIs (Wilson for the toward-fraction, normal for the
   mean) across graded days — does the model anticipate late movement?
   When a night-before ``open`` snapshot was captured for the date
   (``collect-odds --for tomorrow``), the same open→close drift is
   reported alongside morning→close as an additional reference point.

Phase 5D additions: a board-vintage line per graded day (each matchup's
grading-board age in minutes before first pitch — what the watch daemon
buys) and a clearly-labeled NON-SCIENTIFIC "Parlay of the day" line
(Board-5 top-3 at the day's latest grading board, legs graded hit/miss,
cumulative record and expected-vs-realized parlay rate).

Cumulative running tallies across all graded days are maintained in
``data/reports/postmortem.md``; per-day grades persist in
``data/reports/postmortem.json`` (a day is graded once and never
re-graded). Everything reads local data only — no network, no model or
feature-store writes. A day grades only after its statcast outcomes and
schedule snapshot have been ingested (the daily ``predict --refresh``).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from hrmodel import config

log = logging.getLogger(__name__)

ARCHIVE_DIR = config.PREDICTIONS_DIR / "archive"
STATE_PATH = config.REPORTS_DIR / "postmortem.json"
MD_PATH = config.REPORTS_DIR / "postmortem.md"
# same regular/postseason filter as predict.fetch_day
GAME_TYPES = ("R", "F", "D", "L", "W")
MIN_PROB_DEFAULT = 0.08
RADAR_BASELINE_PCTILE_DEFAULT = 40.0
BLEND_LAMBDA_DEFAULT = 0.75   # matches predict.BLEND_LAMBDA_DEFAULT
MAIN_BOARD_SIZE = 25
N_DECILES = 10
DRIFT_MIN_DISAGREE_PP = 2.0
# signed drifts are rounded to 2dp; a rounded 0.00pp move counts as flat
DRIFT_FLAT_EPS_PP = 0.005
# multi-model arbiter (Phase 4 Part 3): every prediction column graded
# when present on a board; p_track2's rookie slice is the live question.
# NOTE (Phase 5B, verified): this tuple is the grading roster — columns
# are NOT auto-detected; a new shadow column must be added here.
MODEL_COLS = ("p_hr", "p_candidate", "p_prev", "p_track2", "p_hybrid")
# Global CI display rule (Phase 5B): any cumulative delta CI prints
# "insufficient days (<10)" instead of a verdict until >= 10 graded
# days back it (retroactive — applies to every line incl. p_candidate)
MIN_CI_DAYS = 10
ROOKIE_BBE = 200.0
TRACK2_MIN_GRADED_DAYS = 21   # >= 3 weeks before promotion discussion
# Amended p_track2 promotion rule (Phase 5A Stage 1, pre-registered
# 2026-08-05): (a) >= 21 graded days AND >= 250 rookie rows AND >= 25
# rookie HR observed; (b) rookie log-loss delta favorable with day-block
# bootstrap 95% CI excluding zero; (c) overall delta not unfavorable
# beyond +0.0005. (a) unmet at day 21 extends the clock; (b)
# inconclusive at day 35 defers to the next scheduled research review.
TRACK2_MIN_ROOKIE_ROWS = 250
TRACK2_MIN_ROOKIE_HR = 25
TRACK2_OVERALL_SLACK = 0.0005
BOARD1_SIZE = 25              # MAX HIT-RATE board (pure p_hr top 25)
# fixed probability-bin edges for cutoff reliability (sums aggregate
# exactly across days)
RELIABILITY_BINS = (0.0, 0.05, 0.10, 0.15, 0.20, 1.0)
N_BOOT = 2000                 # day-block bootstrap resamples (seed 42)


# ---------------------------------------------------------------------------
# Local data access
# ---------------------------------------------------------------------------
def _norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.casefold().strip()


def archive_boards() -> dict[str, list[Path]]:
    """slate date -> archive files (the date in the filename is the slate
    date; the HHMM stamp is wall-clock at generation, so ordering within a
    date must use mtime)."""
    out: dict[str, list[Path]] = {}
    if not ARCHIVE_DIR.exists():
        return out
    for p in sorted(ARCHIVE_DIR.glob("*.csv")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})T\d{4}$", p.stem)
        if m:
            out.setdefault(m.group(1), []).append(p)
    return out


def _mtime_utc(p: Path) -> pd.Timestamp:
    return pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC")


def _date_games(date: str) -> pd.DataFrame | None:
    path = config.SCHEDULE_DIR / f"season={date[:4]}" / "games.parquet"
    if not path.exists():
        return None
    g = pd.read_parquet(path)
    g = g[(g["official_date"] == date) & g["game_type"].isin(GAME_TYPES)]
    return g if not g.empty else None


def _hr_counts(date: str, games: pd.DataFrame) -> dict[tuple[int, int], int] | None:
    """(game_pk, batter_id) -> HR count for the date, from the raw
    statcast daily file; None when outcomes are not ingested yet."""
    path = (config.STATCAST_DIR / f"season={date[:4]}"
            / f"date={date}.parquet")
    if not path.exists():
        return None
    sc = pd.read_parquet(path, columns=["game_pk", "batter", "events"])
    sc = sc[sc["game_pk"].isin(set(games["game_pk"]))
            & (sc["events"] == "home_run")]
    return {(int(g), int(b)): int(n)
            for (g, b), n in sc.groupby(["game_pk", "batter"]).size().items()}


def _id_names() -> dict[int, str]:
    """mlbam id -> full name from the ingested lineups (same statsapi
    source the boards' batter_name column came from)."""
    out: dict[int, str] = {}
    for path in sorted(config.SCHEDULE_DIR.glob("season=*/lineups.parquet")):
        lu = pd.read_parquet(path, columns=["batter_id", "batter_name"])
        lu = lu.dropna().drop_duplicates("batter_id", keep="last")
        out.update({int(i): str(n) for i, n in
                    zip(lu["batter_id"], lu["batter_name"])})
    return out


def _market_snapshots(date: str) -> tuple[pd.DataFrame, str] | None:
    """(de-vigged consensus per (game_pk, batter_id) for the date's
    ``morning`` and ``closing`` snapshots, devig-mode note). Prefers the
    devigged archive (implied.parquet) when it covers the date; otherwise
    de-vigs the raw odds store for that single date in memory through the
    same map_names/devig pipeline — strict Yes-only discard first (the
    historical rule), and when that yields nothing (books increasingly
    post Yes-only HR boards) the live collector's imputed-overround
    fallback (_recent_booksum). The same constant deflates morning and
    closing alike, so drift *direction* is unaffected. Read-only either
    way. None when either snapshot is unavailable."""
    from hrmodel.market.devig import OUT_PATH

    cols = ["game_pk", "batter_id", "snapshot", "implied_prob"]
    imp, mode = None, "archive"
    if OUT_PATH.exists():
        arch = pd.read_parquet(OUT_PATH, columns=cols + ["official_date"])
        arch = arch[(arch["official_date"] == date)
                    & arch["snapshot"].isin(["morning", "closing"])]
        if set(arch["snapshot"].unique()) == {"morning", "closing"}:
            imp = arch[cols]
    if imp is None:
        from hrmodel.market.daily_collect import _recent_booksum
        from hrmodel.market.devig import devig, map_names
        from hrmodel.market.ingest_odds import ODDS_DIR

        path = ODDS_DIR / f"date={date}.parquet"
        if not path.exists():
            return None
        # same row filter as devig.load_raw, restricted to this date's file
        raw = pd.read_parquet(path)
        raw = raw[(raw["point"] == 0.5) & raw["side"].isin(["Over", "Under"])
                  & raw["game_pk"].notna() & raw["player_name"].notna()
                  & ~raw["player_name"].isin(["No Home Run", "Any Player",
                                              "No HR"])].copy()
        if raw.empty:
            return None
        raw["game_pk"] = raw["game_pk"].astype(int)
        mapped, _ = map_names(raw)
        if mapped.empty:
            return None
        imp, mode = devig(mapped.copy()), "raw-strict"
        if imp.empty:
            booksum = _recent_booksum()
            imp = devig(mapped, fallback_booksum=booksum)
            mode = f"raw-fallback-booksum={booksum:.3f}"
        imp = imp[imp["snapshot"].isin(["morning", "closing"])][cols]
    if imp.empty or set(imp["snapshot"].unique()) != {"morning", "closing"}:
        return None
    return imp, mode


# ---------------------------------------------------------------------------
# Grading (pure)
# ---------------------------------------------------------------------------
def market_drift(board: pd.DataFrame, market: pd.DataFrame,
                 name_to_id: dict[str, int],
                 min_disagree_pp: float = DRIFT_MIN_DISAGREE_PP,
                 ref: str = "morning") -> dict:
    """Join the board to ref+closing consensus and measure whether
    closing moved toward the model where model and the ``ref`` snapshot
    ('morning', or 'open' when a night-before capture exists) disagreed
    by >= min_disagree_pp. Doubleheaders collapse to the batter's mean
    implied prob per snapshot (board rows are name-keyed and cannot be
    told apart per game); one row per batter either way."""
    piv = market.pivot_table(index="batter_id", columns="snapshot",
                             values="implied_prob", aggfunc="mean")
    for col in (ref, "closing"):
        if col not in piv.columns:
            piv[col] = np.nan
    b = (board.sort_values("p_hr", ascending=False)
         .drop_duplicates("batter_name"))
    signed = []
    n_joined = 0
    for name, p_model in zip(b["batter_name"], b["p_hr"]):
        bid = name_to_id.get(_norm_name(name))
        if bid is None or bid not in piv.index:
            continue
        morning, closing = piv.loc[bid, ref], piv.loc[bid, "closing"]
        if pd.isna(morning) or pd.isna(closing):
            continue
        n_joined += 1
        disagree_pp = (float(p_model) - float(morning)) * 100
        if abs(disagree_pp) < min_disagree_pp:
            continue
        sign = 1.0 if disagree_pp > 0 else -1.0
        signed.append(round((float(closing) - float(morning)) * 100 * sign, 2))
    toward = sum(1 for s in signed if s > DRIFT_FLAT_EPS_PP)
    away = sum(1 for s in signed if s < -DRIFT_FLAT_EPS_PP)
    return {
        "n_joined": n_joined,
        "n_disagree": len(signed),
        "toward": toward, "away": away,
        "flat": len(signed) - toward - away,
        "mean_signed_pp": round(float(np.mean(signed)), 3) if signed else None,
        "signed_pp": signed,
    }


def parlay_of_day(board: pd.DataFrame, hr_counts: dict[tuple[int, int], int],
                  id2name: dict[int, str], board_name: str) -> dict | None:
    """"Parlay of the day" (Phase 5D) — fun line, clearly NON-SCIENTIFIC:
    Board-5 top-3 (archived rank_hybrid when present, else p_hybrid rank)
    on the given board; each leg graded on did-he-homer-today over ALL of
    the date's games. None when the board carries < 3 hybrid-scored
    rows."""
    if "p_hybrid" not in board.columns:
        return None
    ph = pd.to_numeric(board["p_hybrid"], errors="coerce")
    rk = (pd.to_numeric(board["rank_hybrid"], errors="coerce")
          if "rank_hybrid" in board.columns
          else pd.Series(np.nan, index=board.index))
    if rk.notna().sum() < 3:
        rk = ph.rank(ascending=False, method="first")
    top3 = (board.assign(_r=rk, _p=ph)
            .dropna(subset=["_r", "_p"]).nsmallest(3, "_r"))
    if len(top3) < 3:
        return None
    hr_by_batter: dict[int, int] = {}
    for (_gpk, bid), n in hr_counts.items():
        hr_by_batter[bid] = hr_by_batter.get(bid, 0) + n
    nm2id = {_norm_name(n): i for i, n in id2name.items()}
    legs = []
    for _, r in top3.iterrows():
        bid = nm2id.get(_norm_name(r["batter_name"]))
        legs.append({"name": str(r["batter_name"]),
                     "p": round(float(r["_p"]), 4),
                     "hit": bool(bid is not None
                                 and hr_by_batter.get(bid, 0) > 0)})
    return {"board": board_name, "legs": legs,
            "expected": round(float(np.prod([l["p"] for l in legs])), 5),
            "hit": all(l["hit"] for l in legs)}


def _cutoff_bucket(mtime_utc: pd.Timestamp, slate_date: str) -> str:
    """Board-cutoff bucket from the archive timestamp (US/Eastern):
    night-before (archived on an earlier ET date), morning (< 13:00 ET),
    afternoon (>= 13:00 ET, includes evening re-runs before night
    games)."""
    et = mtime_utc.tz_convert("America/New_York")
    if et.date().isoformat() < slate_date:
        return "night-before"
    return "morning" if et.hour < 13 else "afternoon"


def _add_slice(agg: dict, part: dict) -> None:
    """Accumulate one _slice_stats dict into another (bins aligned by
    construction — fixed edges)."""
    for f in ("n", "hits", "sum_ll", "sum_brier"):
        agg[f] = agg.get(f, 0) + part[f]
    agg["expected"] = round(agg.get("expected", 0.0) + part["expected"], 2)
    if "bins" in part:
        bins = agg.setdefault("bins", [{"n": 0, "sum_p": 0.0, "hits": 0}
                                       for _ in part["bins"]])
        for a, b in zip(bins, part["bins"]):
            a["n"] += b["n"]
            a["sum_p"] += b["sum_p"]
            a["hits"] += b["hits"]


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _mean_ci(xs: list[float], z: float = 1.96) -> tuple[float, float]:
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    m = float(np.mean(xs))
    h = z * float(np.std(xs, ddof=1)) / np.sqrt(len(xs))
    return (m - h, m + h)

def reconstruct_tables(board: pd.DataFrame,
                       min_prob: float = MIN_PROB_DEFAULT,
                       radar_baseline_pctile: float = RADAR_BASELINE_PCTILE_DEFAULT,
                       lam: float = BLEND_LAMBDA_DEFAULT) -> pd.DataFrame:
    """Rank the archived board (by p_hr — deciles stay calibrated
    probability deciles) and tag each row's table membership using the
    current presentation rules: blended main board = top 25 by
    score = logit(p_model) + lam*lift (the archived ``score`` column is
    used when present; otherwise recomputed with the default lam), radar
    unchanged. The archive does not record the knobs a run used."""
    b = board.sort_values("p_hr", ascending=False, kind="mergesort").reset_index(drop=True)
    b["rank"] = np.arange(1, len(b) + 1)
    if "vs_norm" not in b.columns:
        b["vs_norm"] = np.nan
    b["vs_norm"] = b["vs_norm"].fillna(
        ((b["p_hr"] - b["p_baseline"]) * 100).round(2))
    b["decile"] = (b["rank"] - 1) * N_DECILES // len(b) + 1

    if "score" not in b.columns or b["score"].isna().all():
        pm = np.clip(b["p_hr"], 0.005, 0.6)
        b["score"] = np.log(pm / (1 - pm)) + lam * b["lift"]
    main_idx = b["score"].nlargest(MAIN_BOARD_SIZE).index

    # Board 1 (MAX HIT-RATE, Phase 5A): the archived rank_hit records the
    # board exactly as it stood; older archives fall back to the p_hr
    # rank computed above (identical construction)
    if "rank_hit" in b.columns and b["rank_hit"].notna().any():
        b["board1"] = (pd.to_numeric(b["rank_hit"], errors="coerce")
                       <= BOARD1_SIZE)
    else:
        b["board1"] = b["rank"] <= BOARD1_SIZE

    # Board 5 (MAX ACCURACY market-hybrid, Phase 5B): archived
    # rank_hybrid when present, else top-25 by p_hybrid among rows with
    # a joined snapshot; absent entirely on boards without p_hybrid
    b["board5"] = False
    ph = (pd.to_numeric(b["p_hybrid"], errors="coerce")
          if "p_hybrid" in b.columns else pd.Series(np.nan, index=b.index))
    if "rank_hybrid" in b.columns and \
            pd.to_numeric(b["rank_hybrid"], errors="coerce").notna().any():
        b["board5"] = (pd.to_numeric(b["rank_hybrid"], errors="coerce")
                       <= BOARD1_SIZE)
    elif ph.notna().any():
        b["board5"] = ph.rank(ascending=False, method="first") <= BOARD1_SIZE
    b["_has_hybrid"] = ph.notna()

    base_cut = float(b["p_baseline"].quantile(radar_baseline_pctile / 100.0))
    radar_mask = ((b["p_baseline"] <= base_cut)
                  & (b["p_hr"] >= np.maximum(min_prob,
                                             1.5 * b["p_baseline"])))
    radar_idx = (b[radar_mask].sort_values("lift", ascending=False)
                 .head(10).index)

    tags = []
    for i in b.index:
        t = []
        if i in main_idx:
            t.append("main")
        if i in radar_idx:
            t.append("radar")
        tags.append("+".join(t) if t else "none")
    b["tables"] = tags
    return b


def grade_board(board: pd.DataFrame, hr_counts: dict[int, int],
                id2name: dict[int, str],
                teams: set[str] | None = None,
                board_name: str | None = None) -> dict:
    """Grade one board against homerers from (a subset of) its games;
    JSON-serializable. ``hr_counts`` is batter_id -> HR count for the
    games this board covers. ``teams``: restrict table/decile
    EXPECTATIONS to rows of these teams (the board is slate-wide but this
    board only grades its own games under the per-game selection rule);
    None = whole board."""
    b = reconstruct_tables(board)
    scope = b if teams is None else b[b["team"].isin(teams)]
    name_to_row = {}
    for i in b.index:  # first occurrence wins on duplicate names
        name_to_row.setdefault(_norm_name(b.loc[i, "batter_name"]), i)

    homerers, off_board = [], []
    for bid, n_hr in sorted(hr_counts.items(),
                            key=lambda kv: id2name.get(kv[0], str(kv[0]))):
        name = id2name.get(bid, f"mlbam:{bid}")
        i = name_to_row.get(_norm_name(name))
        if i is None:
            off_board.append({"name": name, "n_hr": n_hr})
            continue
        homerers.append({
            "name": str(b.loc[i, "batter_name"]), "n_hr": n_hr,
            "rank": int(b.loc[i, "rank"]), "of": int(len(b)),
            "p_model": round(float(b.loc[i, "p_hr"]), 4),
            "p_baseline": round(float(b.loc[i, "p_baseline"]), 4),
            "vs_norm": round(float(b.loc[i, "vs_norm"]), 2),
            "decile": int(b.loc[i, "decile"]),
            "tables": b.loc[i, "tables"],
            "board": board_name,
        })
    homerers.sort(key=lambda h: h["rank"])

    hit_rows = {name_to_row[_norm_name(h["name"])] for h in homerers}
    # row index -> HR count (multi-HR games credit every homer)
    row_hr = {name_to_row[_norm_name(h["name"])]: h["n_hr"] for h in homerers}
    main_rows = scope.index[scope["tables"].str.contains("main")]
    radar_rows = scope.index[scope["tables"].str.contains("radar")]
    board1_rows = scope.index[scope["board1"]]
    board5_rows = scope.index[scope["board5"]]
    obs = [0] * N_DECILES
    for h in homerers:
        obs[h["decile"] - 1] += 1
    exp = [round(float(scope.loc[scope["decile"] == d + 1, "p_hr"].sum()), 2)
           for d in range(N_DECILES)]

    def _table_stats(rows) -> dict:
        return {"hits": int(len(set(rows) & hit_rows)),
                "expected": round(float(scope.loc[rows, "p_hr"].sum()), 2),
                "n_rows": int(len(rows)),
                "captured_hr": int(sum(row_hr.get(i, 0) for i in rows))}

    # per-row p_hr scoring helpers for the lineup / cutoff slices
    y_all = scope.index.isin(hit_rows).astype(float)
    p_all = pd.to_numeric(scope["p_hr"], errors="coerce").to_numpy(float)

    def _slice_stats(mask: np.ndarray) -> dict:
        m = mask & np.isfinite(p_all)
        pc = np.clip(p_all[m], 1e-6, 1 - 1e-6)
        yv = y_all[m]
        bins = []
        bi = np.digitize(pc, RELIABILITY_BINS[1:-1])
        for k in range(len(RELIABILITY_BINS) - 1):
            sel = bi == k
            bins.append({"n": int(sel.sum()),
                         "sum_p": float(pc[sel].sum()),
                         "hits": int(yv[sel].sum())})
        return {"n": int(m.sum()), "hits": int(yv.sum()),
                "expected": round(float(pc.sum()), 2),
                "sum_ll": float(-(yv * np.log(pc)
                                  + (1 - yv) * np.log(1 - pc)).sum()),
                "sum_brier": float(((pc - yv) ** 2).sum()),
                "bins": bins}

    all_stats = _slice_stats(np.ones(len(scope), dtype=bool))
    lineup = None
    if "lineup_projected" in scope.columns:
        proj = (pd.to_numeric(scope["lineup_projected"], errors="coerce")
                .fillna(0).astype(bool)
                | scope["lineup_projected"].astype(str)
                .str.lower().eq("true")).to_numpy()
        lineup = {"confirmed": _slice_stats(~proj),
                  "projected": _slice_stats(proj)}

    # Multi-model arbiter (Phase 4 Part 3, 2026-08-05): score every
    # prediction column present on this board over the SAME scope rows
    # (binary outcome: did the row's batter homer in this board's games).
    # Sums are stored so cumulative tallies aggregate exactly across
    # days; per-day log loss = sum_ll / n.
    y_scope = scope.index.isin(hit_rows).astype(float)
    models = {}
    for col in MODEL_COLS:
        if col not in scope.columns:
            continue
        p = pd.to_numeric(scope[col], errors="coerce").to_numpy(float)
        m = np.isfinite(p)
        if m.sum() == 0:
            continue
        pc = np.clip(p[m], 1e-6, 1 - 1e-6)
        yv = y_scope[m]
        models[col] = {
            "n": int(m.sum()), "hits": int(yv.sum()),
            "expected": round(float(pc.sum()), 2),
            "sum_ll": float(-(yv * np.log(pc)
                              + (1 - yv) * np.log(1 - pc)).sum()),
            "sum_brier": float(((pc - yv) ** 2).sum())}

    # PAIRED shadow-vs-p_hr deltas (Phase 5A): rows where both columns
    # are finite, so cumulative deltas and their day-block bootstrap CIs
    # are apples-to-apples
    model_deltas = {}
    for col in MODEL_COLS[1:]:
        if col not in scope.columns:
            continue
        p_s = pd.to_numeric(scope[col], errors="coerce").to_numpy(float)
        m = np.isfinite(p_s) & np.isfinite(p_all)
        if m.sum() == 0:
            continue
        ps = np.clip(p_s[m], 1e-6, 1 - 1e-6)
        ph = np.clip(p_all[m], 1e-6, 1 - 1e-6)
        yv = y_all[m]
        ll = lambda p: -(yv * np.log(p) + (1 - yv) * np.log(1 - p))
        model_deltas[col] = {
            "n": int(m.sum()),
            "d_sum_ll": float((ll(ps) - ll(ph)).sum()),
            "d_sum_brier": float(((ps - yv) ** 2 - (ph - yv) ** 2).sum())}
    # rookie slice (< ROOKIE_BBE career BBE): p_track2 vs p_hr — the
    # live question for the +A3+W2 shadow
    rookie = None
    if "career_bbe" in scope.columns and "p_track2" in scope.columns:
        cb = pd.to_numeric(scope["career_bbe"], errors="coerce").to_numpy(float)
        pt = pd.to_numeric(scope["p_track2"], errors="coerce").to_numpy(float)
        ph = pd.to_numeric(scope["p_hr"], errors="coerce").to_numpy(float)
        m = np.isfinite(cb) & (cb < ROOKIE_BBE) & np.isfinite(pt) & np.isfinite(ph)
        if m.sum() > 0:
            yv = y_scope[m]
            rookie = {"n": int(m.sum()), "hits": int(yv.sum())}
            for tag, arr in (("p_track2", pt), ("p_hr", ph)):
                pc = np.clip(arr[m], 1e-6, 1 - 1e-6)
                rookie[f"sum_ll_{tag}"] = float(
                    -(yv * np.log(pc) + (1 - yv) * np.log(1 - pc)).sum())
                rookie[f"sum_brier_{tag}"] = float(((pc - yv) ** 2).sum())
                rookie[f"expected_{tag}"] = round(float(pc.sum()), 2)

    main_stats = _table_stats(main_rows)
    radar_stats = _table_stats(radar_rows)
    return {
        "n_board": int(len(b)),
        "homerers": homerers,
        "off_board": off_board,
        "main": {"hits": main_stats["hits"], "expected": main_stats["expected"],
                 "n_rows": main_stats["n_rows"],
                 "captured_hr": main_stats["captured_hr"]},
        "board1": _table_stats(board1_rows),
        # board5 exists only where the board carried p_hybrid; n_scored
        # records the board's hybrid snapshot coverage over this scope
        "board5": ({**_table_stats(board5_rows),
                    "n_scored": int(scope["_has_hybrid"].sum())}
                   if scope["_has_hybrid"].any() else None),
        "radar": {"hits": radar_stats["hits"],
                  "expected": radar_stats["expected"],
                  "n_rows": radar_stats["n_rows"],
                  "captured_hr": radar_stats["captured_hr"]},
        "deciles": {"observed": obs, "expected": exp},
        "models": models,
        "model_deltas": model_deltas,
        "all_rows": all_stats,
        "lineup": lineup,
        "rookie": rookie,
        # non-serialized: the day grader pops this for the day-level
        # top-K union ranking, then discards it
        "_scope": pd.DataFrame({
            "p_hr": p_all, "hit": y_all,
            "n_hr": [row_hr.get(i, 0) for i in scope.index]}),
    }


# ---------------------------------------------------------------------------
# Day selection
# ---------------------------------------------------------------------------
def _grade_day(date: str, files: list[Path],
               id2name: dict[int, str]) -> tuple[dict | None, str | None]:
    """(graded day dict, skip reason) — exactly one is non-None. Board
    selection is per game: latest archive with mtime before that game's
    first pitch; doubleheader pairs share the earlier game's board."""
    if date >= dt.date.today().isoformat():
        return None, "day not completed yet"
    games = _date_games(date)
    if games is None:
        return None, "schedule not ingested for this date (run predict --refresh)"
    if (games["abstract_status"] != "Final").any():
        return None, "non-Final games in local schedule snapshot"
    hr_counts = _hr_counts(date, games)
    if hr_counts is None:
        return None, "statcast outcomes not ingested for this date (run predict --refresh)"

    games = games.copy()
    games["fp"] = pd.to_datetime(games["game_datetime_utc"], utc=True)
    first_pitch = games["fp"].min()
    boards_sorted = sorted(files, key=_mtime_utc)
    matchup_fp: dict[frozenset, pd.Timestamp] = {}
    game2matchup: dict[int, frozenset] = {}
    for _, g in games.iterrows():
        key = frozenset((g["home_team"], g["away_team"]))
        game2matchup[int(g["game_pk"])] = key
        matchup_fp[key] = min(matchup_fp.get(key, g["fp"]), g["fp"])
    matchup_board = {
        k: next((p for p in reversed(boards_sorted) if _mtime_utc(p) < fp),
                None)
        for k, fp in matchup_fp.items()}
    if all(v is None for v in matchup_board.values()):
        earliest = min(_mtime_utc(p) for p in files)
        return None, (f"no pre-first-pitch board for any game (earliest "
                      f"archive {earliest:%Y-%m-%d %H:%M}Z vs first pitch "
                      f"{first_pitch:%Y-%m-%d %H:%M}Z)")

    # partition homerers + expectation scopes by grading board
    per_board: dict[Path, dict] = {}
    ungraded_hr: list[str] = []
    for k, bp in matchup_board.items():
        if bp is not None:
            d = per_board.setdefault(bp, {"teams": set(), "hr": {}})
            d["teams"] |= set(k)
    for (gpk, bid), n in hr_counts.items():
        bp = matchup_board[game2matchup[gpk]]
        if bp is None:
            ungraded_hr.append(id2name.get(bid, f"mlbam:{bid}"))
        else:
            per_board[bp]["hr"][bid] = per_board[bp]["hr"].get(bid, 0) + n

    day = {"date": date, "boards": {}, "n_board": 0,
           "homerers": [], "off_board": [],
           "main": {"hits": 0, "expected": 0.0, "n_rows": 0,
                    "captured_hr": 0},
           "board1": {"hits": 0, "expected": 0.0, "n_rows": 0,
                      "captured_hr": 0},
           "board5": None,
           "radar": {"hits": 0, "expected": 0.0, "n_rows": 0,
                     "captured_hr": 0},
           "deciles": {"observed": [0] * N_DECILES,
                       "expected": [0.0] * N_DECILES},
           "models": {}, "model_deltas": {}, "rookie": None,
           "lineup": {}, "cutoffs": {},
           "first_pitch_utc": f"{first_pitch:%Y-%m-%d %H:%M}Z"}
    board_frames: dict[Path, pd.DataFrame] = {}
    scope_frames: list[pd.DataFrame] = []
    for bp in sorted(per_board, key=_mtime_utc):
        spec = per_board[bp]
        bf = pd.read_csv(bp)
        board_frames[bp] = bf
        part = grade_board(bf, spec["hr"], id2name, teams=spec["teams"],
                           board_name=bp.name)
        scope_frames.append(part.pop("_scope"))
        n_games = sum(1 for k, b in matchup_board.items() if b == bp)
        bucket = _cutoff_bucket(_mtime_utc(bp), date)
        day["boards"][bp.name] = {
            "archived_utc": f"{_mtime_utc(bp):%Y-%m-%d %H:%M}Z",
            "n_matchups": n_games, "cutoff": bucket}
        day["n_board"] = max(day["n_board"], part["n_board"])
        day["homerers"] += part["homerers"]
        day["off_board"] += part["off_board"]
        for key in ("main", "board1", "radar"):
            for f in ("hits", "n_rows", "captured_hr"):
                day[key][f] += part[key].get(f, 0)
            day[key]["expected"] = round(
                day[key]["expected"] + part[key]["expected"], 2)
        if part.get("board5"):
            b5 = day["board5"] or {"hits": 0, "expected": 0.0, "n_rows": 0,
                                   "captured_hr": 0, "n_scored": 0}
            for f in ("hits", "n_rows", "captured_hr", "n_scored"):
                b5[f] += part["board5"].get(f, 0)
            b5["expected"] = round(b5["expected"]
                                   + part["board5"]["expected"], 2)
            day["board5"] = b5
        day["deciles"]["observed"] = [
            a + b for a, b in zip(day["deciles"]["observed"],
                                  part["deciles"]["observed"])]
        day["deciles"]["expected"] = [
            round(a + b, 2) for a, b in zip(day["deciles"]["expected"],
                                            part["deciles"]["expected"])]
        for col, ms in part.get("models", {}).items():
            agg = day["models"].setdefault(
                col, {"n": 0, "hits": 0, "expected": 0.0,
                      "sum_ll": 0.0, "sum_brier": 0.0})
            for f in agg:
                agg[f] += ms[f]
            agg["expected"] = round(agg["expected"], 2)
        for col, ds in part.get("model_deltas", {}).items():
            agg = day["model_deltas"].setdefault(
                col, {"n": 0, "d_sum_ll": 0.0, "d_sum_brier": 0.0})
            for f in agg:
                agg[f] += ds[f]
        # lineup-confirmed vs projected slice (p_hr scoring)
        if part.get("lineup"):
            for sl, st in part["lineup"].items():
                _add_slice(day["lineup"].setdefault(sl, {}), st)
        # board-cutoff slice (from archive timestamps) + reliability bins
        _add_slice(day["cutoffs"].setdefault(bucket, {}), part["all_rows"])
        if part.get("rookie"):
            rk = day["rookie"] or {k: 0 for k in part["rookie"]}
            for f, v in part["rookie"].items():
                rk[f] = rk.get(f, 0) + v
            day["rookie"] = rk
    day["homerers"].sort(key=lambda h: h["rank"])

    # board vintage (Phase 5D): for each graded matchup, the age of the
    # board it was graded against — minutes before first pitch (the
    # metric that shows what the D1 watch daemon buys). Doubleheader
    # pairs are one matchup (they share the earlier game's board).
    def _nick(t) -> str:
        return str(t).split()[-1]

    label_of: dict[frozenset, str] = {}
    for _, g in games.iterrows():
        k = game2matchup[int(g["game_pk"])]
        label_of.setdefault(k, f"{_nick(g['away_team'])}@"
                               f"{_nick(g['home_team'])}")
    vintage = [{"game": label_of[k], "board": bp.name,
                "age_min": round((matchup_fp[k] - _mtime_utc(bp))
                                 .total_seconds() / 60.0, 1)}
               for k, bp in matchup_board.items() if bp is not None]
    vintage.sort(key=lambda v: v["age_min"])
    day["vintage"] = vintage

    # day-level top-K metrics over the union of graded scopes (each row
    # graded against its own game's outcome; scopes are team-disjoint)
    union = pd.concat(scope_frames, ignore_index=True)
    union = union[np.isfinite(union["p_hr"])]
    union = union.sort_values("p_hr", ascending=False).reset_index(drop=True)
    n_persons = len(day["homerers"]) + len(day["off_board"])
    topk = {"n_scope": int(len(union)), "n_homerers": int(n_persons)}
    for k in (5, 10, 20):
        top = union.head(k)
        topk[f"prec{k}"] = round(float(top["hit"].sum()) / max(k, 1), 4)
    top10 = union.head(10)
    topk["hits10"] = int(top10["hit"].sum())
    topk["exp10"] = round(float(top10["p_hr"].sum()), 3)
    topk["captured_hr10"] = int(top10["n_hr"].sum())
    topk["recall10"] = (round(float(top10["hit"].sum()) / n_persons, 4)
                        if n_persons else None)
    day["topk"] = topk
    n_ungraded_games = sum(
        1 for pk, k in game2matchup.items() if matchup_board[k] is None)
    day["ungraded"] = {"n_games": n_ungraded_games,
                       "homerers": sorted(ungraded_hr)}

    # late-coverage: graded homerers absent from the day's EARLIEST board
    early_names = {
        _norm_name(n) for n in
        pd.read_csv(boards_sorted[0], usecols=["batter_name"])
        ["batter_name"].dropna()}
    day["late_coverage"] = {
        "n_late": sum(1 for h in day["homerers"]
                      if _norm_name(h["name"]) not in early_names),
        "n_graded": len(day["homerers"]),
        "earliest_board": boards_sorted[0].name}

    # drift is measured against the LATEST board used for grading (most
    # complete lineups; p_model differs only marginally across same-day
    # boards)
    latest_bp = max(per_board, key=_mtime_utc)
    drift_board = board_frames[latest_bp]
    # parlay at the day's LATEST grading board (most complete lineups —
    # same choice as drift); legs graded against all the date's games
    day["parlay"] = parlay_of_day(drift_board, hr_counts, id2name,
                                  latest_bp.name)
    snap = _market_snapshots(date)
    day["drift"] = day["drift_open"] = None
    if snap is not None:
        market, devig_mode = snap
        name_to_id = {_norm_name(n): i for i, n in id2name.items()}
        day["drift"] = market_drift(drift_board, market, name_to_id)
        day["drift"]["devig"] = devig_mode
        # night-before 'open' capture as an additional reference point
        # (open→close drift alongside morning→close) when one exists
        from hrmodel.market.daily_collect import open_path
        if open_path(date).exists():
            op = pd.read_parquet(open_path(date),
                                 columns=["game_pk", "batter_id",
                                          "implied_prob"])
            op["snapshot"] = "open"
            combined = pd.concat(
                [market[market["snapshot"] == "closing"], op],
                ignore_index=True)
            day["drift_open"] = market_drift(drift_board, combined,
                                             name_to_id, ref="open")
    return day, None


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _day_lines(day: dict) -> list[str]:
    boards = ", ".join(f"{n} ({v['archived_utc']}, {v['n_matchups']} games)"
                       for n, v in day["boards"].items())
    lines = [f"{day['date']} — per-game grading boards: {boards}; slate "
             f"first pitch {day['first_pitch_utc']}; "
             f"{len(day['homerers']) + len(day['off_board'])} players homered"]
    if day["homerers"]:
        lines.append(f"  {'batter':<24} {'rank':>8} {'p_model':>8} "
                     f"{'p_base':>7} {'vs_norm':>8}  table")
        for h in day["homerers"]:
            mult = f" x{h['n_hr']}" if h["n_hr"] > 1 else ""
            lines.append(
                f"  {h['name'] + mult:<24} "
                f"{h['rank']:>4}/{h['of']:<3} "
                f"{h['p_model']:>8.4f} {h['p_baseline']:>7.4f} "
                f"{h['vs_norm']:>+8.2f}  {h['tables']}")
    if day["off_board"]:
        lines.append("  off-board: " + ", ".join(
            o["name"] + (f" x{o['n_hr']}" if o["n_hr"] > 1 else "")
            for o in day["off_board"]))
    ung = day.get("ungraded") or {}
    if ung.get("n_games"):
        who = (": " + ", ".join(ung["homerers"])) if ung["homerers"] else ""
        lines.append(f"  ungraded: {ung['n_games']} game(s) started before "
                     f"every archived board{who}")
    mn, rad, dec = day["main"], day["radar"], day["deciles"]
    lc = day.get("late_coverage") or {}
    b1 = day.get("board1")
    if b1 and b1.get("n_rows"):
        lines.append(
            f"  board1 : {b1['hits']} hit(s) vs {b1['expected']:.2f} "
            f"expected (MAX HIT-RATE board, top-{BOARD1_SIZE} p_hr; "
            f"{b1['captured_hr']} HR captured incl. multi; "
            f"{b1['n_rows']} rows in scope)")
    b5 = day.get("board5")
    if b5 and b5.get("n_rows"):
        lines.append(
            f"  board5 : {b5['hits']} hit(s) vs {b5['expected']:.2f} "
            f"expected (MAX ACCURACY market-hybrid, top-{BOARD1_SIZE} "
            f"p_hybrid; {b5['captured_hr']} HR captured incl. multi; "
            f"{b5['n_rows']} rows in scope; hybrid coverage "
            f"{b5['n_scored']} rows)")
    lines += [
        f"  board2 : {mn['hits']} hit(s) vs {mn['expected']:.2f} expected "
        f"(DISCOVERY blended board"
        + (f"; {mn['captured_hr']} HR captured" if "captured_hr" in mn
           else "")
        + f"; {mn['n_rows']} rows in scope)",
        f"  radar  : {rad['hits']} hit(s) vs {rad['expected']:.2f} expected "
        f"({rad['n_rows']} rows in scope)",
        "  deciles (1=highest-p_hr tenth):",
        "    obs " + " ".join(f"{o:>5d}" for o in dec["observed"]),
        "    exp " + " ".join(f"{e:>5.2f}" for e in dec["expected"]),
    ]
    tk = day.get("topk")
    if tk:
        lines.append(
            f"  top-K  : prec@5 {tk['prec5']:.2f} @10 {tk['prec10']:.2f} "
            f"@20 {tk['prec20']:.2f} | recall@10 "
            + (f"{tk['recall10']:.2f}" if tk.get("recall10") is not None
               else "—")
            + f" | top-10 expected {tk['exp10']:.2f} vs observed "
            f"{tk['hits10']} ({tk['captured_hr10']} HR incl. multi)")
    if lc:
        lines.append(
            f"  late-coverage: {lc['n_late']} of {lc['n_graded']} graded "
            f"homerer(s) absent from the day's earliest board "
            f"({lc['earliest_board']}) — what the second run buys")
    vin = day.get("vintage")
    if vin:
        ages = [v["age_min"] for v in vin]
        per = ", ".join(f"{v['game']} {v['age_min']:.0f}m" for v in vin)
        lines.append(
            f"  vintage: board age at first pitch — median "
            f"{float(np.median(ages)):.0f}m, min {min(ages):.0f}m, max "
            f"{max(ages):.0f}m over {len(ages)} matchup(s): {per}")
    par = day.get("parlay")
    if par:
        legs = " | ".join(
            f"{l['name']} {l['p']:.3f} {'HIT' if l['hit'] else 'miss'}"
            for l in par["legs"])
        lines.append(
            f"  parlay : (fun, NON-SCIENTIFIC) Board-5 top-3 @ "
            f"{par['board']}: {legs} → parlay "
            f"{'HIT' if par['hit'] else 'MISS'} "
            f"(E[all 3] {par['expected']:.4f})")
    drift = day.get("drift")
    if drift is None:
        lines.append("  market : no morning+closing snapshots for this date")
    else:
        lines.append(_drift_day_line(drift, "market", "morning"))
    if day.get("drift_open") is not None:
        lines.append(_drift_day_line(day["drift_open"], "open→cl", "open"))
    models = day.get("models") or {}
    if models:
        parts = []
        for col in MODEL_COLS:
            if col in models and models[col]["n"] > 0:
                m = models[col]
                parts.append(f"{col} {m['sum_ll'] / m['n']:.4f}")
        if parts:
            n_ref = models.get("p_hr", {}).get("n", 0)
            lines.append("  models : per-day log loss — " + " | ".join(parts)
                         + f" (n={n_ref})")
    rk = day.get("rookie")
    if rk and rk.get("n"):
        lines.append(
            f"  rookie : (<{ROOKIE_BBE:.0f} career BBE) n={rk['n']}, "
            f"{rk['hits']} HR — ll p_track2 "
            f"{rk['sum_ll_p_track2'] / rk['n']:.4f} vs p_hr "
            f"{rk['sum_ll_p_hr'] / rk['n']:.4f}")
    return lines


def _drift_day_line(drift: dict, label: str, ref: str) -> str:
    if drift["n_disagree"] == 0:
        return (f"  {label:<7}: no rows with |model - {ref}| >= "
                f"{DRIFT_MIN_DISAGREE_PP:.0f}pp ({drift['n_joined']} joined)")
    return (
        f"  {label:<7}: closing moved toward model {drift['toward']}, "
        f"away {drift['away']}, flat {drift['flat']} "
        f"(of {drift['n_disagree']} rows with |model - {ref}| >= "
        f"{DRIFT_MIN_DISAGREE_PP:.0f}pp; {drift['n_joined']} joined); "
        f"mean signed drift {drift['mean_signed_pp']:+.2f}pp "
        f"(+ = toward model)"
        + (f" [devig: {drift['devig']}]" if drift.get("devig") else ""))


def _day_boot_ci(nums: list[float], dens: list[float],
                 n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """Ratio-of-sums estimate sum(nums)/sum(dens) with a day-block
    bootstrap 95% CI (resample days with replacement, seed 42)."""
    nums, dens = np.asarray(nums, float), np.asarray(dens, float)
    est = float(nums.sum() / dens.sum())
    if len(nums) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(nums), size=(n_boot, len(nums)))
    stats = nums[idx].sum(axis=1) / np.maximum(dens[idx].sum(axis=1), 1e-9)
    return est, float(np.quantile(stats, 0.025)), \
        float(np.quantile(stats, 0.975))


def _cumulative(days: list[dict]) -> list[str]:
    if not days:
        return ["CUMULATIVE: no graded days yet"]
    mnh = sum(d["main"]["hits"] for d in days)
    mne = sum(d["main"]["expected"] for d in days)
    radh = sum(d["radar"]["hits"] for d in days)
    rade = sum(d["radar"]["expected"] for d in days)
    obs = [sum(d["deciles"]["observed"][i] for d in days)
           for i in range(N_DECILES)]
    exp = [sum(d["deciles"]["expected"][i] for d in days)
           for i in range(N_DECILES)]
    n_off = sum(len(d["off_board"]) for d in days)
    n_hr = sum(len(d["homerers"]) for d in days) + n_off
    lcs = [d["late_coverage"] for d in days if d.get("late_coverage")]
    lines = [
        f"CUMULATIVE over {len(days)} graded day(s), {n_hr} homerers "
        f"({n_off} off-board):"]
    b1days = [d for d in days if d.get("board1", {}).get("n_rows")]
    if b1days:
        b1h = sum(d["board1"]["hits"] for d in b1days)
        b1e = sum(d["board1"]["expected"] for d in b1days)
        b1c = sum(d["board1"].get("captured_hr", 0) for d in b1days)
        lines.append(
            f"  board1 : {b1h} hit(s) vs {b1e:.2f} expected (MAX HIT-RATE "
            f"board, {len(b1days)} day(s); {b1c} HR captured incl. multi)")
    b5days = [d for d in days if (d.get("board5") or {}).get("n_rows")]
    if b5days:
        b5h = sum(d["board5"]["hits"] for d in b5days)
        b5e = sum(d["board5"]["expected"] for d in b5days)
        b5c = sum(d["board5"].get("captured_hr", 0) for d in b5days)
        lines.append(
            f"  board5 : {b5h} hit(s) vs {b5e:.2f} expected (MAX ACCURACY "
            f"market-hybrid, {len(b5days)} day(s); {b5c} HR captured "
            f"incl. multi)")
    mnc = sum(d["main"].get("captured_hr", 0) for d in days
              if "captured_hr" in d["main"])
    lines += [
        f"  board2 : {mnh} hit(s) vs {mne:.2f} expected (DISCOVERY "
        f"blended board; {mnc} HR captured on days recording it)",
        f"  radar  : {radh} hit(s) vs {rade:.2f} expected",
        "  deciles (1=highest-p_hr tenth):",
        "    obs " + " ".join(f"{o:>5d}" for o in obs),
        "    exp " + " ".join(f"{e:>5.2f}" for e in exp),
    ]
    tkdays = [d for d in days if d.get("topk")]
    if tkdays:
        mean = lambda f: float(np.mean([d["topk"][f] for d in tkdays]))
        rec = [d["topk"]["recall10"] for d in tkdays
               if d["topk"].get("recall10") is not None]
        exp10 = sum(d["topk"]["exp10"] for d in tkdays)
        obs10 = sum(d["topk"]["hits10"] for d in tkdays)
        cap10 = sum(d["topk"]["captured_hr10"] for d in tkdays)
        lines.append(
            f"  top-K  : mean prec@5 {mean('prec5'):.3f} @10 "
            f"{mean('prec10'):.3f} @20 {mean('prec20'):.3f} | mean "
            f"recall@10 "
            + (f"{float(np.mean(rec)):.3f}" if rec else "—")
            + f" | running top-10 expected {exp10:.1f} vs observed "
            f"{obs10} ({cap10} HR incl. multi) over {len(tkdays)} day(s)")
    lines += _lineup_cutoff_lines(days)
    if lcs:
        lines.append(f"  late-coverage: {sum(l['n_late'] for l in lcs)} of "
                     f"{sum(l['n_graded'] for l in lcs)} graded homerers "
                     f"absent from their day's earliest board")
    # Phase 5D cumulative lines: board vintage + the fun parlay record
    vins = [v for d in days for v in (d.get("vintage") or [])]
    if vins:
        ages = [v["age_min"] for v in vins]
        lines.append(
            f"  vintage: median board age at first pitch "
            f"{float(np.median(ages)):.0f}m (min {min(ages):.0f}m, max "
            f"{max(ages):.0f}m) over {len(ages)} graded matchup(s) — "
            f"the metric the watch daemon (Phase 5D) exists to shrink")
    pars = [d["parlay"] for d in days if d.get("parlay")]
    if pars:
        n_hit = sum(1 for p in pars if p["hit"])
        legs = [l for p in pars for l in p["legs"]]
        leg_hits = sum(1 for l in legs if l["hit"])
        exp = sum(p["expected"] for p in pars)
        lines.append(
            f"  parlay : (fun, NON-SCIENTIFIC) {n_hit}/{len(pars)} "
            f"parlay(s) hit; legs {leg_hits}/{len(legs)}; expected "
            f"parlays {exp:.3f} vs {n_hit} realized (Σ of per-day "
            f"3-leg p-products)")
    pooled_am = _pooled_drift_lines(
        [d["drift"] for d in days if d.get("drift")], "market", "morning")
    lines += pooled_am if pooled_am else ["  market : no drift-graded rows yet"]
    lines += _pooled_drift_lines(
        [d["drift_open"] for d in days if d.get("drift_open")],
        "open→cl", "open")
    lines += _model_arbiter_lines(days)
    return lines


def _lineup_cutoff_lines(days: list[dict]) -> list[str]:
    """Cumulative p_hr scoring sliced by lineup-confirmed vs projected
    and by board-cutoff bucket (from archive timestamps), with per-cutoff
    reliability by fixed probability bin (Phase 5A)."""
    lines: list[str] = []
    # lineup slice
    agg: dict[str, dict] = {}
    for d in days:
        for sl, st in (d.get("lineup") or {}).items():
            _add_slice(agg.setdefault(sl, {}), st)
    parts = []
    for sl in ("confirmed", "projected"):
        a = agg.get(sl)
        if a and a.get("n"):
            parts.append(
                f"{sl} n={a['n']} ll {a['sum_ll'] / a['n']:.5f} "
                f"({a['hits']} HR vs {a['expected']:.1f} exp)")
    if parts:
        lines.append("  lineup : " + " | ".join(parts))
    # cutoff slice + reliability
    cagg: dict[str, dict] = {}
    cdays: dict[str, int] = {}
    for d in days:
        for bucket, st in (d.get("cutoffs") or {}).items():
            _add_slice(cagg.setdefault(bucket, {}), st)
            cdays[bucket] = cdays.get(bucket, 0) + 1
    for bucket in ("night-before", "morning", "afternoon"):
        a = cagg.get(bucket)
        if not a or not a.get("n"):
            continue
        lines.append(
            f"  cutoff : {bucket:<12} {cdays[bucket]} day(s), n={a['n']} — "
            f"ll {a['sum_ll'] / a['n']:.5f}, Brier "
            f"{a['sum_brier'] / a['n']:.5f}, {a['hits']} HR vs "
            f"{a['expected']:.1f} expected")
        cells = []
        for k, b in enumerate(a.get("bins", [])):
            if b["n"] == 0:
                continue
            lo, hi = RELIABILITY_BINS[k], RELIABILITY_BINS[k + 1]
            cells.append(f"[{lo:.2f}-{hi:.2f}) pred "
                         f"{b['sum_p'] / b['n']:.3f} obs "
                         f"{b['hits'] / b['n']:.3f} n={b['n']}")
        if cells:
            lines.append("           reliability: " + "; ".join(cells))
    return lines


def _model_arbiter_lines(days: list[dict]) -> list[str]:
    """Cumulative multi-model comparison (Phase 4 Part 3): every
    prediction column graded on the days it was present, plus the
    p_track2-vs-p_hr rookie slice and the 3-week promotion clock."""
    agg: dict[str, dict] = {}
    for d in days:
        for col, m in (d.get("models") or {}).items():
            a = agg.setdefault(col, {"n": 0, "hits": 0, "expected": 0.0,
                                     "sum_ll": 0.0, "sum_brier": 0.0,
                                     "days": 0})
            for f in ("n", "hits", "expected", "sum_ll", "sum_brier"):
                a[f] += m[f]
            a["days"] += 1
    if not agg:
        return []
    lines = ["  MODEL ARBITER (cumulative; every column graded when "
             "present):"]
    for col in MODEL_COLS:
        if col not in agg or agg[col]["n"] == 0:
            continue
        a = agg[col]
        lines.append(
            f"    {col:<11}: {a['days']:>3d} day(s), {a['n']:>6d} rows — "
            f"log loss {a['sum_ll'] / a['n']:.5f}, Brier "
            f"{a['sum_brier'] / a['n']:.5f}, {a['hits']} HR vs "
            f"{a['expected']:.1f} expected")
    # paired shadow-vs-p_hr deltas with day-block bootstrap 95% CIs
    # (Phase 5A; only days that stored paired deltas contribute)
    for col in MODEL_COLS[1:]:
        rows = [(d["model_deltas"][col]["d_sum_ll"],
                 d["model_deltas"][col]["n"])
                for d in days if col in (d.get("model_deltas") or {})]
        if not rows:
            continue
        est, lo, hi = _day_boot_ci([r[0] for r in rows],
                                   [r[1] for r in rows])
        # global CI display rule (Phase 5B): no CI verdict until >= 10
        # graded days back it — applies to every column, retroactively
        if len(rows) < MIN_CI_DAYS:
            ci = f" — insufficient days (<{MIN_CI_DAYS}) for a CI verdict"
        else:
            ci = f" [95% CI {lo:+.5f}, {hi:+.5f}]"
        lines.append(
            f"    Δll {col:<11} vs p_hr (paired, {len(rows)} day(s), "
            f"{sum(r[1] for r in rows)} rows): {est:+.5f}{ci}")

    rks = [d["rookie"] for d in days if d.get("rookie")]
    rookie_delta = None
    n_rookie = hits_rookie = 0
    if rks:
        n_rookie = sum(r["n"] for r in rks)
        hits_rookie = sum(r["hits"] for r in rks)
        ll_t2 = sum(r["sum_ll_p_track2"] for r in rks) / n_rookie
        ll_hr = sum(r["sum_ll_p_hr"] for r in rks) / n_rookie
        exp_t2 = sum(r.get("expected_p_track2", 0.0) for r in rks)
        exp_hr = sum(r.get("expected_p_hr", 0.0) for r in rks)
        rookie_delta = _day_boot_ci(
            [r["sum_ll_p_track2"] - r["sum_ll_p_hr"] for r in rks],
            [r["n"] for r in rks])
        ci = (f" [95% CI {rookie_delta[1]:+.5f}, {rookie_delta[2]:+.5f}]"
              if len(rks) >= MIN_CI_DAYS
              else f" — insufficient days (<{MIN_CI_DAYS}) for a CI "
                   f"verdict")
        lines.append(
            f"    rookie slice (<{ROOKIE_BBE:.0f} BBE): {n_rookie} rows, "
            f"{hits_rookie} HR — ll p_track2 {ll_t2:.5f} vs p_hr "
            f"{ll_hr:.5f} (Δ {ll_t2 - ll_hr:+.5f}{ci}); expected "
            f"p_track2 {exp_t2:.1f} / p_hr {exp_hr:.1f}")

    # amended promotion clock (Phase 5A Stage 1, pre-registered): gates
    # (a) days/rows/HR thresholds, (b) rookie delta CI excludes zero in
    # p_track2's favor, (c) overall paired delta within slack
    n_t2_days = agg.get("p_track2", {}).get("days", 0)
    gate_a = (f"(a) days {n_t2_days}/{TRACK2_MIN_GRADED_DAYS}, rookie "
              f"rows {n_rookie}/{TRACK2_MIN_ROOKIE_ROWS}, rookie HR "
              f"{hits_rookie}/{TRACK2_MIN_ROOKIE_HR}")
    if rookie_delta and not np.isnan(rookie_delta[1]) \
            and len(rks) >= MIN_CI_DAYS:
        favorable = rookie_delta[2] < 0
        gate_b = (f"(b) rookie Δll {rookie_delta[0]:+.5f} "
                  f"[{rookie_delta[1]:+.5f}, {rookie_delta[2]:+.5f}] — "
                  + ("FAVORABLE, CI excludes 0" if favorable
                     else "not yet conclusive"))
    else:
        gate_b = f"(b) rookie Δll CI: insufficient days (<{MIN_CI_DAYS})"
    t2_rows = [(d["model_deltas"]["p_track2"]["d_sum_ll"],
                d["model_deltas"]["p_track2"]["n"])
               for d in days if "p_track2" in (d.get("model_deltas") or {})]
    if t2_rows:
        overall = sum(r[0] for r in t2_rows) / sum(r[1] for r in t2_rows)
        gate_c = (f"(c) overall Δll {overall:+.5f} vs slack "
                  f"+{TRACK2_OVERALL_SLACK} — "
                  + ("OK" if overall <= TRACK2_OVERALL_SLACK
                     else "UNFAVORABLE"))
    else:
        gate_c = "(c) overall Δll: no paired days yet"
    lines.append(
        f"    p_track2 promotion clock (amended rule, Phase 5A): "
        f"{gate_a}; {gate_b}; {gate_c}. Promotion requires ALL of "
        f"(a)+(b)+(c); (a) unmet at day {TRACK2_MIN_GRADED_DAYS} extends "
        f"the clock; (b) inconclusive at day 35 defers to the next "
        f"scheduled research review.")
    return lines


def _pooled_drift_lines(drifts: list[dict], label: str, ref: str) -> list[str]:
    """Pooled toward/away tally + CIs for one reference snapshot; empty
    list when no rows were drift-graded against this reference."""
    pooled = [s for dr in drifts for s in dr["signed_pp"]]
    if not pooled:
        return []
    toward = sum(dr["toward"] for dr in drifts)
    away = sum(dr["away"] for dr in drifts)
    flat = sum(dr["flat"] for dr in drifts)
    moved = toward + away
    lo, hi = _wilson_ci(toward, moved)
    frac = (f"{100 * toward / moved:.1f}% of movers toward model "
            f"({toward}/{moved}; 95% CI {100 * lo:.1f}-{100 * hi:.1f}%)"
            if moved else "no non-flat movers")
    mlo, mhi = _mean_ci(pooled)
    ci = (f" (95% CI {mlo:+.2f} to {mhi:+.2f})"
          if not np.isnan(mlo) else "")
    return [
        f"  {label:<7}: {len(pooled)} qualifying rows "
        f"(|model - {ref}| >= {DRIFT_MIN_DISAGREE_PP:.0f}pp) over "
        f"{len(drifts)} day(s) with snapshots",
        f"    {frac}; {flat} flat",
        f"    mean signed drift {np.mean(pooled):+.2f}pp toward model{ci}",
    ]


def _write_md(days: list[dict]) -> None:
    lines = ["# Postmortem — archived pre-first-pitch boards vs outcomes",
             "",
             f"_Last updated {dt.date.today().isoformat()}; graded days are "
             f"immutable (grade-once). Read-only report; see "
             f"`hrmodel/postmortem.py`._",
             "",
             "_Board selection is per game: each game is graded against the "
             "latest archived board whose mtime precedes that game's first "
             "pitch (doubleheader pairs use the earlier game's board), so an "
             "afternoon run covers night games while early games stay graded "
             "against the morning board. Games older than every archived "
             "board are reported ungraded. Membership (Phase 5A): board1 = "
             "MAX HIT-RATE top 25 by p_hr (archived rank_hit when present); "
             "board2 = DISCOVERY top 25 by score = logit(p_model) + "
             "0.75*lift; radar unchanged. Boards are graded separately; "
             "top-K precision/recall and expected-vs-observed@10 run over "
             "the day's graded-scope union; cumulative metrics are sliced "
             "by lineup-confirmed vs projected and by board-cutoff bucket "
             "(night-before / morning / afternoon, from archive "
             "timestamps) with per-cutoff reliability; paired shadow "
             "deltas carry day-block bootstrap 95% CIs, and no delta CI "
             "renders a verdict until >= 10 graded days back it "
             "(Phase 5B display rule, applied to every column). "
             "Board 5 (MAX ACCURACY market-hybrid, top 25 by p_hybrid, "
             "archived rank_hybrid when present) is graded on days whose "
             "boards carry it. The late-coverage "
             "line counts graded homerers absent from the day's earliest "
             "board. Phase 5D adds a board-vintage line (age in minutes "
             "before first pitch of each matchup's grading board) and a "
             "clearly-labeled NON-SCIENTIFIC parlay-of-the-day line "
             "(Board-5 top-3 at the day's latest grading board)._",
             "", "## Cumulative", "", "```"]
    lines += _cumulative(days) + ["```", ""]
    for d in sorted(days, key=lambda d: d["date"], reverse=True):
        lines += [f"## {d['date']}", "", "```"] + _day_lines(d) + ["```", ""]
    MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------
def run(date: str | None = None) -> None:
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() \
        else {"days": {}}
    # one-time schema migrations: days graded before the per-game board
    # rule (2026-08-04) or before the Phase 5A metric expansion
    # (2026-08-05: board1/topk/lineup/cutoff/model_deltas) are re-graded
    # under the current schema — grading is deterministic and read-only,
    # so this only ADDS metrics; the same boards and outcomes produce the
    # same numbers for every pre-existing field
    # (2026-08-06: "vintage" — Phase 5D board-vintage + parlay fields)
    stale = [d for d, day in state["days"].items()
             if "boards" not in day or "board1" not in day
             or "vintage" not in day]
    for d in stale:
        print(f"{d}: re-grading (stored grade predates the current "
              f"schema; deterministic re-grade, pre-existing fields "
              f"unchanged)")
        del state["days"][d]
    boards = archive_boards()
    targets = {date: boards.get(date, [])} if date else boards

    id2name = None
    for d in sorted(targets):
        files = targets[d]
        if not files:
            print(f"{d}: SKIPPED — no archived boards for this date")
            continue
        if d in state["days"]:
            print("\n".join(_day_lines(state["days"][d])))
            print()
            continue
        if id2name is None:
            id2name = _id_names()
        day, skip = _grade_day(d, files, id2name)
        if skip:
            print(f"{d}: SKIPPED — {skip}")
            continue
        state["days"][d] = day
        print("\n".join(_day_lines(day)))
        print()

    days = sorted(state["days"].values(), key=lambda x: x["date"])
    print("\n".join(_cumulative(days)))
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1))
    _write_md(days)
    print(f"\nwrote {MD_PATH}")
