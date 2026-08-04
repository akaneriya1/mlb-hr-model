"""Read-only postmortem grader for archived pre-first-pitch boards.

``python -m hrmodel postmortem [--date YYYY-MM-DD]``

For each completed day that has an archived pre-first-pitch board
(``predictions/archive/YYYY-MM-DDTHHMM.csv`` whose file mtime precedes the
slate's first pitch — mtime, not the filename stamp, so night-before runs
qualify and retro re-runs of past dates never do):

1. List every player who homered that day (raw statcast daily file,
   ``events == 'home_run'``, restricted to the date's scheduled games) with
   the model's board rank, p_model, p_baseline, vs_norm, and which
   presentation table the row appeared on (top-25 / elevated / radar /
   none). Table membership is reconstructed from the archived board with
   the default presentation knobs (min_prob=0.08, radar baseline pctile
   40) — the archive does not record the knobs a run used.
2. Summary lines: top-25 hits vs the model's own expectation (sum of the
   top-25 p_hr), radar-table hits vs its expectation, and the homerers'
   predicted-decile histogram (decile 1 = highest-ranked tenth of the
   board) vs the calibrated per-decile expectation (sum of p_hr).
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
N_DECILES = 10
DRIFT_MIN_DISAGREE_PP = 2.0
# signed drifts are rounded to 2dp; a rounded 0.00pp move counts as flat
DRIFT_FLAT_EPS_PP = 0.005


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


def _hr_counts(date: str, games: pd.DataFrame) -> dict[int, int] | None:
    """batter_id -> HR count for the date, from the raw statcast daily
    file; None when outcomes are not ingested yet."""
    path = (config.STATCAST_DIR / f"season={date[:4]}"
            / f"date={date}.parquet")
    if not path.exists():
        return None
    sc = pd.read_parquet(path, columns=["game_pk", "batter", "events"])
    sc = sc[sc["game_pk"].isin(set(games["game_pk"]))
            & (sc["events"] == "home_run")]
    return {int(b): int(n) for b, n in sc.groupby("batter").size().items()}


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
                       radar_baseline_pctile: float = RADAR_BASELINE_PCTILE_DEFAULT
                       ) -> pd.DataFrame:
    """Rank the archived board and tag each row's table membership using
    the same construction as predict.predict_date (defaults; the archive
    does not record the run's knobs)."""
    b = board.sort_values("p_hr", ascending=False, kind="mergesort").reset_index(drop=True)
    b["rank"] = np.arange(1, len(b) + 1)
    if "vs_norm" not in b.columns:
        b["vs_norm"] = np.nan
    b["vs_norm"] = b["vs_norm"].fillna(
        ((b["p_hr"] - b["p_baseline"]) * 100).round(2))
    b["decile"] = (b["rank"] - 1) * N_DECILES // len(b) + 1

    base_cut = float(b["p_baseline"].quantile(radar_baseline_pctile / 100.0))
    radar_mask = ((b["p_baseline"] <= base_cut)
                  & (b["p_hr"] >= np.maximum(min_prob,
                                             1.5 * b["p_baseline"])))
    radar_idx = (b[radar_mask].sort_values("lift", ascending=False)
                 .head(10).index)
    elevated_idx = (b.iloc[10:]
                    .dropna(subset=["sleeper_rank"])
                    .loc[lambda d: ~d.index.isin(radar_idx)]
                    .sort_values("sleeper_rank").head(10).index)

    tags = []
    for i in b.index:
        t = []
        if b.loc[i, "rank"] <= 25:
            t.append("top-25")
        if i in elevated_idx:
            t.append("elevated")
        if i in radar_idx:
            t.append("radar")
        tags.append("+".join(t) if t else "none")
    b["tables"] = tags
    return b


def grade_board(board: pd.DataFrame, hr_counts: dict[int, int],
                id2name: dict[int, str]) -> dict:
    """Grade one board against the day's homerers; JSON-serializable."""
    b = reconstruct_tables(board)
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
            "rank": int(b.loc[i, "rank"]),
            "p_model": round(float(b.loc[i, "p_hr"]), 4),
            "p_baseline": round(float(b.loc[i, "p_baseline"]), 4),
            "vs_norm": round(float(b.loc[i, "vs_norm"]), 2),
            "decile": int(b.loc[i, "decile"]),
            "tables": b.loc[i, "tables"],
        })
    homerers.sort(key=lambda h: h["rank"])

    hit_rows = {name_to_row[_norm_name(h["name"])] for h in homerers}
    radar_rows = b.index[b["tables"].str.contains("radar")]
    obs = [0] * N_DECILES
    for h in homerers:
        obs[h["decile"] - 1] += 1
    exp = [round(float(b.loc[b["decile"] == d + 1, "p_hr"].sum()), 2)
           for d in range(N_DECILES)]
    return {
        "n_board": int(len(b)),
        "homerers": homerers,
        "off_board": off_board,
        "top25": {"hits": int(sum(1 for h in homerers if h["rank"] <= 25)),
                  "expected": round(float(b.head(25)["p_hr"].sum()), 2)},
        "radar": {"hits": int(len(set(radar_rows) & hit_rows)),
                  "expected": round(float(b.loc[radar_rows, "p_hr"].sum()), 2),
                  "n_rows": int(len(radar_rows))},
        "deciles": {"observed": obs, "expected": exp},
    }


# ---------------------------------------------------------------------------
# Day selection
# ---------------------------------------------------------------------------
def _grade_day(date: str, files: list[Path],
               id2name: dict[int, str]) -> tuple[dict | None, str | None]:
    """(graded day dict, skip reason) — exactly one is non-None."""
    if date >= dt.date.today().isoformat():
        return None, "day not completed yet"
    games = _date_games(date)
    if games is None:
        return None, "schedule not ingested for this date (run predict --refresh)"
    first_pitch = pd.to_datetime(games["game_datetime_utc"], utc=True).min()
    pre = sorted((p for p in files if _mtime_utc(p) < first_pitch),
                 key=_mtime_utc)
    if not pre:
        earliest = min(_mtime_utc(p) for p in files)
        return None, (f"no pre-first-pitch board (earliest archive "
                      f"{earliest:%Y-%m-%d %H:%M}Z vs first pitch "
                      f"{first_pitch:%Y-%m-%d %H:%M}Z)")
    if (games["abstract_status"] != "Final").any():
        return None, "non-Final games in local schedule snapshot"
    hr_counts = _hr_counts(date, games)
    if hr_counts is None:
        return None, "statcast outcomes not ingested for this date (run predict --refresh)"
    board_path = pre[-1]
    board = pd.read_csv(board_path)
    day = grade_board(board, hr_counts, id2name)
    snap = _market_snapshots(date)
    day["drift"] = day["drift_open"] = None
    if snap is not None:
        market, devig_mode = snap
        name_to_id = {_norm_name(n): i for i, n in id2name.items()}
        day["drift"] = market_drift(board, market, name_to_id)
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
            day["drift_open"] = market_drift(board, combined, name_to_id,
                                             ref="open")
    day.update({"date": date, "board": board_path.name,
                "board_utc": f"{_mtime_utc(board_path):%Y-%m-%d %H:%M}Z",
                "first_pitch_utc": f"{first_pitch:%Y-%m-%d %H:%M}Z"})
    return day, None


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _day_lines(day: dict) -> list[str]:
    lines = [f"{day['date']} — board {day['board']} (archived "
             f"{day['board_utc']}, first pitch {day['first_pitch_utc']}), "
             f"{day['n_board']} batters, "
             f"{len(day['homerers']) + len(day['off_board'])} players homered"]
    if day["homerers"]:
        lines.append(f"  {'batter':<24} {'rank':>8} {'p_model':>8} "
                     f"{'p_base':>7} {'vs_norm':>8}  table")
        for h in day["homerers"]:
            mult = f" x{h['n_hr']}" if h["n_hr"] > 1 else ""
            lines.append(
                f"  {h['name'] + mult:<24} "
                f"{h['rank']:>4}/{day['n_board']:<3} "
                f"{h['p_model']:>8.4f} {h['p_baseline']:>7.4f} "
                f"{h['vs_norm']:>+8.2f}  {h['tables']}")
    if day["off_board"]:
        lines.append("  off-board: " + ", ".join(
            o["name"] + (f" x{o['n_hr']}" if o["n_hr"] > 1 else "")
            for o in day["off_board"]))
    t25, rad, dec = day["top25"], day["radar"], day["deciles"]
    lines += [
        f"  top-25 : {t25['hits']} hit(s) vs {t25['expected']:.2f} expected "
        f"(sum of top-25 p_hr)",
        f"  radar  : {rad['hits']} hit(s) vs {rad['expected']:.2f} expected "
        f"({rad['n_rows']} rows)",
        "  deciles (1=highest-ranked tenth):",
        "    obs " + " ".join(f"{o:>5d}" for o in dec["observed"]),
        "    exp " + " ".join(f"{e:>5.2f}" for e in dec["expected"]),
    ]
    drift = day.get("drift")
    if drift is None:
        lines.append("  market : no morning+closing snapshots for this date")
    else:
        lines.append(_drift_day_line(drift, "market", "morning"))
    if day.get("drift_open") is not None:
        lines.append(_drift_day_line(day["drift_open"], "open→cl", "open"))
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


def _cumulative(days: list[dict]) -> list[str]:
    if not days:
        return ["CUMULATIVE: no graded days yet"]
    t25h = sum(d["top25"]["hits"] for d in days)
    t25e = sum(d["top25"]["expected"] for d in days)
    radh = sum(d["radar"]["hits"] for d in days)
    rade = sum(d["radar"]["expected"] for d in days)
    obs = [sum(d["deciles"]["observed"][i] for d in days)
           for i in range(N_DECILES)]
    exp = [sum(d["deciles"]["expected"][i] for d in days)
           for i in range(N_DECILES)]
    n_off = sum(len(d["off_board"]) for d in days)
    n_hr = sum(len(d["homerers"]) for d in days) + n_off
    lines = [
        f"CUMULATIVE over {len(days)} graded day(s), {n_hr} homerers "
        f"({n_off} off-board):",
        f"  top-25 : {t25h} hit(s) vs {t25e:.2f} expected",
        f"  radar  : {radh} hit(s) vs {rade:.2f} expected",
        "  deciles (1=highest-ranked tenth):",
        "    obs " + " ".join(f"{o:>5d}" for o in obs),
        "    exp " + " ".join(f"{e:>5.2f}" for e in exp),
    ]
    pooled_am = _pooled_drift_lines(
        [d["drift"] for d in days if d.get("drift")], "market", "morning")
    lines += pooled_am if pooled_am else ["  market : no drift-graded rows yet"]
    lines += _pooled_drift_lines(
        [d["drift_open"] for d in days if d.get("drift_open")],
        "open→cl", "open")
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
             f"`hrmodel/postmortem.py`._", "", "## Cumulative", "", "```"]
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
