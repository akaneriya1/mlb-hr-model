"""Phase 5B: training-data assembly for the market-residual hybrid.

One row per (batter, game_pk, cutoff) for cutoff in {morning, closing},
official dates 2023-05-03 (first odds-archive date) through 2026-07-31.
A row qualifies iff the slate row joins a de-vigged consensus at that
exact snapshot — produced by the SAME map_names + devig pipeline that
built ``implied.parquet``, rebuilt here from the raw odds store with
per-book detail kept, and (Amendment 5B-1, OVERNIGHT_REPORT.md) with
the LIVE collector's fallback-overround rule applied historically:
Yes-only players with no two-sided reference are de-vigged with the
trailing-archive median booksum (days [d-14, d-1], expand to [d-45,
d-1] under 50 quotes, else the documented 1.08 constant) and flagged
``mq_devig_fallback`` = 1. Players with a two-sided reference are
byte-identical to ``implied.parquet`` (asserted on that subset).

Columns (pre-registered, OVERNIGHT_REPORT.md Phase 5B Stage 1 +
Amendment 5B-1):

- the 502 production features (slate + Track 1 side-tables, exactly the
  production artifact's ``features.json``);
- ``base_margin`` = logit(de-vigged consensus at that snapshot) — the
  hybrid's init_score, NOT a tree feature (pure residual design);
- market-quality features computable at that snapshot only:
  ``mq_n_books``, ``mq_book_disp`` (cross-book sample std, NaN when a
  single book quotes), ``mq_best_vs_consensus`` (best de-vigged prob −
  consensus median), ``mq_move_from_prior`` + ``mq_has_prior``
  (consensus at this cutoff minus the earliest strictly-earlier
  snapshot class of the same (game, batter): open capture < morning <
  closing; NaN + 0 when none exists), ``mq_snapshot_age_min`` (minutes
  from snapshot_ts to first pitch), ``mq_devig_fallback``;
- ``is_closing`` cutoff indicator;
- ``p_indep_oof`` — production's stored temporal-block OOF prediction
  (honest cross-fit calibrated column), aligned by reproducing the
  retrain's sort and asserted elementwise. OOF-vs-live regime note: the
  scoring model never trained on the row's own date block, but sibling
  folds saw LATER blocks; live serving uses the production model
  trained strictly through yesterday. Standard OOF stacking regime,
  recorded in the report.

STRICT TEMPORAL RULE (asserted in code on every build): no market field
of a row derives from any snapshot later than the row's cutoff. The
executable check (per-date form, Amendment 5B-1): for a stratified
sample of dates d, the morning-cutoff feature rows of date d must
reproduce IDENTICALLY when date d's closing-snapshot input rows are
deleted (input window [d-45, d] so the trailing fallback booksum is
unchanged). The trailing booksum itself uses only days strictly before
d by construction.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from hrmodel import config
from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH
from hrmodel.market.devig import american_to_prob, devig, map_names
from hrmodel.market.ingest_odds import ODDS_DIR

log = logging.getLogger(__name__)

DATA_START = "2023-05-03"
DATA_END = "2026-07-31"
OUT_DIR = config.FEATURES_DIR / "hybrid"
OUT_PATH = OUT_DIR / "dataset.parquet"
COVERAGE_PATH = OUT_DIR / "coverage.json"

MQ_COLS = ["mq_n_books", "mq_book_disp", "mq_best_vs_consensus",
           "mq_move_from_prior", "mq_has_prior", "mq_snapshot_age_min",
           "mq_devig_fallback"]
SNAPSHOT_ORDER = {"open": 0, "morning": 1, "closing": 2}
FB_WINDOW_DAYS = 14
FB_WINDOW_EXPAND = 45
FB_MIN_QUOTES = 50
FB_CONSTANT = 1.08


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def load_raw_window(start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    """Raw odds rows for the window, filtered exactly like devig.load_raw."""
    frames = []
    for f in sorted(ODDS_DIR.glob("date=*.parquet")):
        d = f.stem.split("=", 1)[1]
        if start <= d <= end:
            frames.append(pd.read_parquet(f))
    if not frames:
        raise SystemExit("no raw odds in window — archive missing")
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["point"] == 0.5) & df["side"].isin(["Over", "Under"])
            & df["game_pk"].notna() & df["player_name"].notna()].copy()
    df = df[~df["player_name"].isin(["No Home Run", "Any Player", "No HR"])]
    df["game_pk"] = df["game_pk"].astype(int)
    return df


def _daily_booksums(raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """official_date -> array of two-sided booksums (pYes + pNo per
    (game, snapshot, player, book)) observed that day."""
    df = raw.copy()
    df["p_raw"] = american_to_prob(df["price"])
    piv = df.pivot_table(index=["official_date", "game_pk", "snapshot",
                                "player_name", "book"],
                         columns="side", values="p_raw", aggfunc="first")
    if "Over" not in piv.columns or "Under" not in piv.columns:
        return {}
    s = (piv["Over"] + piv["Under"]).dropna()
    return {d: g.to_numpy() for d, g in
            s.groupby(level="official_date")}


def fallback_booksum_for(date: str, daily: dict[str, np.ndarray]) -> float:
    """Amendment 5B-1 trailing imputed overround for date d: median
    two-sided booksum over [d-14, d-1]; < 50 quotes -> expand to
    [d-45, d-1]; still < 50 -> 1.08 (the live collector's constant).
    Uses only days STRICTLY before d."""
    d0 = pd.Timestamp(date)
    for window in (FB_WINDOW_DAYS, FB_WINDOW_EXPAND):
        lo = (d0 - pd.Timedelta(days=window)).date().isoformat()
        vals = [v for d, v in daily.items() if lo <= d < date]
        if vals:
            arr = np.concatenate(vals)
            if len(arr) >= FB_MIN_QUOTES:
                return float(np.median(arr))
    return FB_CONSTANT


def market_features(raw: pd.DataFrame,
                    open_caps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (game_pk, batter_id, snapshot): de-vigged consensus + the
    market-quality feature block. Every field derives from the row's own
    snapshot, a strictly earlier snapshot class (movement only), or
    strictly earlier days (fallback booksum only) — asserted by
    ``assert_strict_no_later_snapshot``.

    ``open_caps``: optional night-before open captures (game_pk,
    batter_id, implied_prob) as the earliest snapshot class; None for
    the historical training window (no open captures exist before
    2026-08)."""
    mapped, stats = map_names(raw.copy())
    daily = _daily_booksums(raw)
    parts = []
    for date, day_rows in mapped.groupby("official_date", sort=True):
        fb = fallback_booksum_for(str(date), daily)
        parts.append(devig(day_rows.copy(), fallback_booksum=fb))
    cons = pd.concat(parts, ignore_index=True)
    log.info("market_features: %d consensus rows (%d fallback-devigged), "
             "unmatched rate %.4f", len(cons),
             int(cons["devig_fallback"].sum()), stats["unmatched_rate"])

    cons = cons.rename(columns={"n_books": "mq_n_books",
                                "book_disp": "mq_book_disp",
                                "devig_fallback": "mq_devig_fallback"})
    cons["mq_best_vs_consensus"] = cons["best_p_devig"] - cons["implied_prob"]

    # snapshot age vs first pitch, from the raw store's per-(game,
    # snapshot) request timestamp and the game's commence time
    t = raw.drop_duplicates(["game_pk", "snapshot"])[
        ["game_pk", "snapshot", "snapshot_ts", "commence_time"]].copy()
    t["mq_snapshot_age_min"] = (
        (pd.to_datetime(t["commence_time"], utc=True)
         - pd.to_datetime(t["snapshot_ts"], utc=True))
        .dt.total_seconds() / 60.0)
    cons = cons.merge(t[["game_pk", "snapshot", "mq_snapshot_age_min"]],
                      on=["game_pk", "snapshot"], how="left")

    # movement from the earliest strictly-earlier snapshot class
    piv = cons.pivot_table(index=["game_pk", "batter_id"],
                           columns="snapshot", values="implied_prob",
                           aggfunc="first")
    if open_caps is not None and len(open_caps):
        op = (open_caps.drop_duplicates(["game_pk", "batter_id"])
              .set_index(["game_pk", "batter_id"])["implied_prob"]
              .rename("open"))
        piv = piv.join(op, how="outer")
    for c in ("open", "morning", "closing"):
        if c not in piv.columns:
            piv[c] = np.nan

    def prior_of(snapshot: str) -> pd.Series:
        # latest available snapshot class STRICTLY earlier than `snapshot`
        earlier = [c for c in ("open", "morning")
                   if SNAPSHOT_ORDER[c] < SNAPSHOT_ORDER[snapshot]]
        if not earlier:
            return pd.Series(np.nan, index=piv.index)
        s = pd.Series(np.nan, index=piv.index)
        for c in earlier:          # open first, morning overrides if present
            s = s.where(piv[c].isna(), piv[c])
        return s

    prior = pd.concat(
        [prior_of(s).rename("prior_prob").to_frame().assign(snapshot=s)
         for s in ("morning", "closing")]).reset_index()
    cons = cons.merge(prior, on=["game_pk", "batter_id", "snapshot"],
                      how="left")
    cons["mq_has_prior"] = cons["prior_prob"].notna().astype(int)
    cons["mq_move_from_prior"] = cons["implied_prob"] - cons["prior_prob"]

    keep = (["game_pk", "batter_id", "snapshot", "official_date",
             "implied_prob"] + MQ_COLS)
    return cons[keep].sort_values(
        ["game_pk", "batter_id", "snapshot"]).reset_index(drop=True)


def assert_strict_no_later_snapshot(raw: pd.DataFrame,
                                    feats: pd.DataFrame,
                                    every_nth: int = 15) -> None:
    """Executable form of the pre-registered rule (per-date form,
    Amendment 5B-1): for sampled dates d, rebuilding date d's morning
    block with date d's closing input rows DELETED must reproduce it
    identically. Input window [d-45, d] keeps the trailing fallback
    booksum bit-identical (it only uses days < d)."""
    dates = sorted(raw["official_date"].unique())
    sample = dates[::every_nth]
    if dates[-1] not in sample:
        sample.append(dates[-1])
    checked = 0
    for d in sample:
        lo = (pd.Timestamp(d) - pd.Timedelta(days=FB_WINDOW_EXPAND)
              ).date().isoformat()
        win = raw[(raw["official_date"] >= lo)
                  & (raw["official_date"] <= d)]
        full = market_features(win.copy())
        reduced = market_features(
            win[~((win["official_date"] == d)
                  & (win["snapshot"] == "closing"))].copy())
        a = (full[(full["official_date"] == d)
                  & (full["snapshot"] == "morning")]
             .reset_index(drop=True))
        b = (reduced[(reduced["official_date"] == d)
                     & (reduced["snapshot"] == "morning")]
             .reset_index(drop=True))
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        # and the build's own rows for date d match the windowed rebuild
        c = (feats[(feats["official_date"] == d)
                   & (feats["snapshot"] == "morning")]
             .reset_index(drop=True))
        pd.testing.assert_frame_equal(a, c, check_exact=True)
        checked += len(a)
    log.info("strict no-later-snapshot rule: PASS (%d sampled dates, "
             "%d morning rows identical with same-day closing input "
             "deleted)", len(sample), checked)


def assert_matches_archive(feats: pd.DataFrame) -> None:
    """The rebuilt NON-FALLBACK consensus must equal implied.parquet on
    the overlap (same pipeline, same inputs — any drift means the
    rebuild diverged from the blessed archive). Fallback rows are
    additions by construction (Amendment 5B-1) and are excluded."""
    if not IMPLIED_PATH.exists():
        raise SystemExit("implied.parquet missing")
    arch = pd.read_parquet(
        IMPLIED_PATH,
        columns=["game_pk", "snapshot", "batter_id", "implied_prob",
                 "n_books"])
    strict = feats[feats["mq_devig_fallback"] == 0]
    m = strict.merge(arch, on=["game_pk", "snapshot", "batter_id"],
                     how="inner", suffixes=("", "_arch"))
    if len(m) == 0:
        raise AssertionError("no overlap with implied.parquet")
    dp = (m["implied_prob"] - m["implied_prob_arch"]).abs().max()
    dn = (m["mq_n_books"] - m["n_books"]).abs().max()
    assert dp < 1e-12 and dn == 0, (
        f"rebuilt consensus diverges from implied.parquet: "
        f"max |dp|={dp}, max |dn|={dn}")
    log.info("archive consistency: PASS (%d non-fallback overlap rows, "
             "consensus identical)", len(m))


def indep_oof_table() -> pd.DataFrame:
    """(batter, game_pk) -> p_indep_oof by reproducing the production
    retrain's sort; alignment asserted exactly (row count vs meta,
    elementwise official_date and y)."""
    from hrmodel.model.production import MODEL_DIR
    from hrmodel.model.train import load_slate

    meta = json.loads((MODEL_DIR / "production" / "meta.json").read_text())
    df = (load_slate().sort_values(["official_date", "game_pk"])
          .reset_index(drop=True))
    oof = pd.read_parquet(MODEL_DIR / "production_oof.parquet")
    assert len(df) == len(oof) == meta["n_rows"], (
        f"slate ({len(df)}) / OOF ({len(oof)}) / production meta "
        f"({meta['n_rows']}) row counts diverge — slate changed since "
        "the production retrain; refusing to align")
    assert (df["official_date"].to_numpy() ==
            oof["official_date"].to_numpy()).all(), "date alignment broke"
    assert (df["hr_binary"].to_numpy(float) ==
            oof["y"].to_numpy(float)).all(), "label alignment broke"
    return pd.DataFrame({"batter": df["batter"].to_numpy(),
                         "game_pk": df["game_pk"].to_numpy(),
                         "p_indep_oof": oof["oof_cal_cv"].to_numpy()})


def build(start: str = DATA_START, end: str = DATA_END) -> dict:
    from hrmodel.model.production import MODEL_DIR, _join_track1
    from hrmodel.model.train import load_slate

    raw = load_raw_window(start, end)
    feats = market_features(raw)
    assert_strict_no_later_snapshot(raw, feats)
    assert_matches_archive(feats)

    prod_feats = json.loads(
        (MODEL_DIR / "production" / "features.json").read_text())
    slate = load_slate([2023, 2024, 2025, 2026])
    slate = slate[(slate["official_date"] >= start)
                  & (slate["official_date"] <= end)].copy()
    slate = _join_track1(slate)
    missing = [c for c in prod_feats if c not in slate.columns]
    assert not missing, f"production features missing from slate: {missing}"

    oof = indep_oof_table()
    n0 = len(slate)
    slate = slate.merge(oof, on=["batter", "game_pk"], how="left",
                        validate="one_to_one")
    assert len(slate) == n0 and slate["p_indep_oof"].notna().all(), \
        "p_indep_oof join incomplete"

    key_cols = ["batter", "batter_name", "game_pk", "official_date",
                "season", "hr_binary"]
    parts, coverage = [], {}
    for snapshot in ("morning", "closing"):
        mk = feats[feats["snapshot"] == snapshot].rename(
            columns={"batter_id": "batter"})
        part = slate[key_cols + prod_feats + ["p_indep_oof"]].merge(
            mk[["game_pk", "batter", "implied_prob"] + MQ_COLS],
            on=["game_pk", "batter"], how="inner", validate="one_to_one")
        part["cutoff"] = snapshot
        part["is_closing"] = int(snapshot == "closing")
        part["base_margin"] = _logit(part["implied_prob"])
        parts.append(part)
        cov = (slate.groupby("season").size().rename("n_slate").to_frame()
               .join(part.groupby("season").size().rename("n_joined"))
               .fillna(0))
        cov["pct"] = (cov["n_joined"] / cov["n_slate"]).round(4)
        coverage[snapshot] = {str(s): {"n_slate": int(r["n_slate"]),
                                       "n_joined": int(r["n_joined"]),
                                       "pct": float(r["pct"])}
                              for s, r in cov.iterrows()}
    out = pd.concat(parts, ignore_index=True)
    # final grain assertion: one row per (batter, game_pk, cutoff)
    assert not out.duplicated(["batter", "game_pk", "cutoff"]).any()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    stats = {"rows": len(out), "start": start, "end": end,
             "n_features_production": len(prod_feats),
             "mq_cols": MQ_COLS,
             "n_fallback_rows": int(out["mq_devig_fallback"].sum()),
             "coverage": coverage}
    COVERAGE_PATH.write_text(json.dumps(stats, indent=1))
    log.info("hybrid dataset: %d rows -> %s", len(out), OUT_PATH)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(build(), indent=1))
