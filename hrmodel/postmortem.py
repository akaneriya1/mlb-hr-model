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


# ---------------------------------------------------------------------------
# Grading (pure)
# ---------------------------------------------------------------------------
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
    day = grade_board(pd.read_csv(board_path), hr_counts, id2name)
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
    return lines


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
    return [
        f"CUMULATIVE over {len(days)} graded day(s), {n_hr} homerers "
        f"({n_off} off-board):",
        f"  top-25 : {t25h} hit(s) vs {t25e:.2f} expected",
        f"  radar  : {radh} hit(s) vs {rade:.2f} expected",
        "  deciles (1=highest-ranked tenth):",
        "    obs " + " ".join(f"{o:>5d}" for o in obs),
        "    exp " + " ".join(f"{e:>5.2f}" for e in exp),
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
