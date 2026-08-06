"""Normalize raw odds into de-vigged per-(batter, game, snapshot) rows.

Methodological choices (each deliberate, in processing order)
-------------------------------------------------------------
1. **Line selection.** Books post multiple HR lines (0.5, 1.5, 2.5...).
   Only the 0.5 line is used: Over 0.5 == "hits >= 1 HR" is exactly the
   model's target. Rows with any other ``point`` are dropped.
2. **Name -> MLBAM id mapping.** Built from our own lineups data (the
   boxscore-hydrated schedule), which carries both MLBAM ids and full
   names. Matching is per game first: an odds player name is normalized
   (lowercase, accents stripped, punctuation removed, generational
   suffixes Jr/Sr/II/III/IV dropped, parenthetical team tags removed,
   runs of single-letter tokens merged so "J. D." == "JD") and looked up
   against the two teams' lineups for that specific game — this makes
   common names unambiguous. Fallbacks, in order: (a) initial-form match
   within the game ("J. Smith" style); (b) unique-last-name match within
   the game (handles MLB middle-initial registrations like "Jose F
   Miranda" and first-name variants like "Peter Alonso"); (c)
   season-global unique-name match. Non-player market outcomes ("No Home
   Run") are excluded from the denominator. Anything else is unmatched
   and reported; the acceptance gate is an unmatched rate < 3%.
3. **American -> implied probability.** p = 100/(price+100) for positive
   prices, |price|/(|price|+100) for negative.
4. **De-vig.** For a (book, player, game, snapshot) quoting BOTH sides of
   the 0.5 line: multiplicative normalization, p = pYes/(pYes+pNo).
   For Yes-only quotes: the book's overround cannot be observed, so the
   quote is kept only if at least one two-sided book quotes the same
   (player, game, snapshot); the Yes price is then deflated by the mean
   two-sided booksum (pYes+pNo) for that player — i.e. the reference
   books' overround is imputed. With no two-sided reference, the quote
   is discarded (documented spec choice: better no data than un-devigged
   data).
5. **Consensus.** Median of de-vigged probabilities across books (median,
   not mean: robust to one stale/outlier book). Also kept: n_books (count
   of de-vigged quotes), best_price (highest American Yes price = best
   payout available), best_book, and the raw implied probability of the
   best price (vigged — what a bettor actually pays).
6. **No side.** Wherever any book posts Under 0.5 (the fade side):
   n_books_no, no_best_price (best American payout on No), no_best_book,
   no_best_price_implied — kept vigged, per book, so the fade is
   measurable without assuming the Yes-side de-vig applies.
7. **Plausibility quarantine (Phase 5C Stage C0).** A consensus built
   from a SINGLE book with NO No-side quote was never validated by
   cross-book agreement or an observed overround — it can be a
   placeholder/stub price (2026-08-06: williamhill_us posted partial
   +4000 boards for two late games; Pete Alonso joined at implied
   0.023 vs model 0.233). ``quarantine_mask`` flags such rows when
   their implied prob also diverges from the model's band by an
   extreme, pre-registered margin; consumers (predict market join,
   hybrid serving join) exclude flagged rows and surface the flag —
   never silently joined. Multi-book rows need no check here: the
   median consensus lies within cross-book agreement by construction.

Output: ``data/interim/market/implied.parquet`` with one row per
(batter, game_pk, snapshot).
"""

from __future__ import annotations

import glob
import logging
import re
import unicodedata

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.market.ingest_odds import ODDS_DIR

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

OUT_DIR = config.INTERIM_DIR / "market"
OUT_PATH = OUT_DIR / "implied.parquet"

_SUFFIXES = re.compile(r"\b(jr|sr|ii|iii|iv)\b\.?", re.IGNORECASE)


def norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"\(.*?\)", " ", s)          # "(WAS)" team tags
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = _SUFFIXES.sub("", s.lower())
    s = re.sub(r"[^a-z ]", "", s)
    # merge runs of single-letter tokens: "j d martinez" -> "jd martinez"
    while re.search(r"\b[a-z] [a-z]\b", s):
        s = re.sub(r"\b([a-z]) ([a-z])\b", r"\1\2", s, count=1)
    return " ".join(s.split())


def _initial_form(s: str) -> str:
    parts = norm_name(s).split()
    return f"{parts[0][0]} {' '.join(parts[1:])}" if len(parts) >= 2 else norm_name(s)


# Phase 5C Stage C0 quarantine thresholds (pre-registered in
# OVERNIGHT_REPORT Phase 5C; identical to the historical contamination
# scan so the guard and the scan agree)
QUAR_LOW_IMPLIED, QUAR_LOW_MODEL = 0.03, 0.10
QUAR_HIGH_IMPLIED, QUAR_HIGH_MODEL = 0.55, 0.05


def quarantine_mask(implied: pd.Series, p_model: pd.Series,
                    n_books: pd.Series, has_no_side: pd.Series) -> pd.Series:
    """True where a market row must be quarantined: single-book with no
    No-side quote (overround never observed, no cross-book agreement)
    AND implied prob diverging from the model's band by an extreme
    margin (implied < 0.03 against model > 0.10, or implied > 0.55
    against model < 0.05). NaN-safe: missing inputs never quarantine."""
    implied = pd.to_numeric(implied, errors="coerce")
    p_model = pd.to_numeric(p_model, errors="coerce")
    unvalidated = (pd.to_numeric(n_books, errors="coerce").fillna(0) <= 1) \
        & ~has_no_side.fillna(False).astype(bool)
    extreme = (((implied < QUAR_LOW_IMPLIED) & (p_model > QUAR_LOW_MODEL))
               | ((implied > QUAR_HIGH_IMPLIED) & (p_model < QUAR_HIGH_MODEL)))
    return (unvalidated & extreme.fillna(False)).astype(bool)


def american_to_prob(price: pd.Series) -> pd.Series:
    p = price.astype(float)
    return np.where(p > 0, 100.0 / (p + 100.0), -p / (-p + 100.0))


def _lineup_names() -> pd.DataFrame:
    """(game_pk, batter_id, name_norm, season) from stored lineups."""
    frames = []
    for season in range(2023, config.current_season() + 1):
        p = config.SCHEDULE_DIR / f"season={season}" / "lineups.parquet"
        if not p.exists():
            continue
        lu = pd.read_parquet(p)
        lu["season"] = season
        frames.append(lu[["game_pk", "batter_id", "batter_name", "season"]])
    lu = pd.concat(frames, ignore_index=True)
    lu["name_norm"] = lu["batter_name"].map(norm_name)
    lu["name_init"] = lu["batter_name"].map(_initial_form)
    return lu


def load_raw() -> pd.DataFrame:
    files = sorted(ODDS_DIR.glob("date=*.parquet"))
    if not files:
        raise SystemExit("no raw odds stored — run the backfill first")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[(df["point"] == 0.5) & df["side"].isin(["Over", "Under"])
            & df["game_pk"].notna() & df["player_name"].notna()].copy()
    # market-structure outcomes, not players ("No Home Run" = the market's
    # no-HR-in-game option some books post); excluded from the mapping
    # denominator entirely
    df = df[~df["player_name"].isin(["No Home Run", "Any Player", "No HR"])]
    df["game_pk"] = df["game_pk"].astype(int)
    return df


def map_names(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    lu = _lineup_names()
    df["name_norm"] = df["player_name"].map(norm_name)
    df["season"] = df["official_date"].str[:4].astype(int)

    # (1) exact within game
    game_map = lu.drop_duplicates(["game_pk", "name_norm"])[
        ["game_pk", "name_norm", "batter_id"]]
    df = df.merge(game_map, on=["game_pk", "name_norm"], how="left")

    # (2) initial-form within game
    m = df["batter_id"].isna()
    if m.any():
        init_map = (lu.drop_duplicates(["game_pk", "name_init"], keep=False)
                    [["game_pk", "name_init", "batter_id"]]
                    .rename(columns={"name_init": "name_norm",
                                     "batter_id": "bid2"}))
        df = df.merge(init_map, on=["game_pk", "name_norm"], how="left")
        df["batter_id"] = df["batter_id"].fillna(df.pop("bid2"))

    # (3) unique last name within the game (handles middle initials in
    # MLB's registered names — "Jose F Miranda" — and first-name variants
    # like "Peter Alonso"/"Kristopher Bryant"; only applied when the last
    # name maps to exactly one player across both lineups of that game)
    m = df["batter_id"].isna()
    if m.any():
        lu2 = (lu.assign(last=lu["name_norm"].str.split().str[-1])
               .drop_duplicates(["game_pk", "last", "batter_id"]))
        nuniq = lu2.groupby(["game_pk", "last"])["batter_id"].transform("nunique")
        last_map = (lu2[nuniq == 1][["game_pk", "last", "batter_id"]]
                    .drop_duplicates(["game_pk", "last"])
                    .rename(columns={"batter_id": "bidL"}))
        df["last"] = df["name_norm"].str.split().str[-1]
        df = df.merge(last_map, on=["game_pk", "last"], how="left")
        df["batter_id"] = df["batter_id"].fillna(df.pop("bidL"))
        df = df.drop(columns=["last"])

    # (4) season-global unique name
    m = df["batter_id"].isna()
    if m.any():
        gl = (lu.groupby(["season", "name_norm"])["batter_id"].nunique()
              .reset_index(name="n"))
        uniq = gl[gl["n"] == 1][["season", "name_norm"]].merge(
            lu.drop_duplicates(["season", "name_norm"])[
                ["season", "name_norm", "batter_id"]].rename(
                columns={"batter_id": "bid3"}),
            on=["season", "name_norm"])
        df = df.merge(uniq, on=["season", "name_norm"], how="left")
        df["batter_id"] = df["batter_id"].fillna(df.pop("bid3"))

    tuples = df.drop_duplicates(["game_pk", "snapshot", "name_norm"])
    unmatched = tuples["batter_id"].isna()
    stats = {
        "player_game_snapshot_tuples": int(len(tuples)),
        "unmatched_tuples": int(unmatched.sum()),
        "unmatched_rate": float(unmatched.mean()),
        "top_unmatched": tuples.loc[unmatched, "player_name"]
                               .value_counts().head(15).to_dict(),
    }
    return df[df["batter_id"].notna()].copy(), stats


def devig(df: pd.DataFrame, fallback_booksum: float | None = None) -> pd.DataFrame:
    """``fallback_booksum``: overround applied to Yes-only quotes when NO
    two-sided reference exists for the player (live boards are often
    Yes-only until near game time). Historical builds pass None — the
    strict discard rule stands; the live collector passes a median
    booksum measured from the recent archive."""
    df["p_raw"] = american_to_prob(df["price"])
    key = ["game_pk", "snapshot", "batter_id", "book"]
    wide = (df.pivot_table(index=key, columns="side", values=["p_raw", "price"],
                           aggfunc="first").reset_index())
    wide.columns = ["_".join(c).rstrip("_") for c in wide.columns]
    for c in ("p_raw_Over", "p_raw_Under", "price_Over", "price_Under"):
        if c not in wide.columns:
            wide[c] = np.nan
    y, n = wide["p_raw_Over"], wide["p_raw_Under"]
    wide["booksum"] = y + n
    wide["p_devig"] = np.where(wide["booksum"].notna(), y / wide["booksum"], np.nan)

    # Yes-only books: impute overround from two-sided reference books
    ref = (wide.groupby(["game_pk", "snapshot", "batter_id"])["booksum"]
           .mean().rename("ref_booksum").reset_index())
    wide = wide.merge(ref, on=["game_pk", "snapshot", "batter_id"], how="left")
    # players with NO two-sided reference survive only via the fallback
    # overround; flag them (Phase 5B additive column `devig_fallback`)
    wide["no_ref"] = wide["ref_booksum"].isna()
    if fallback_booksum is not None:
        wide["ref_booksum"] = wide["ref_booksum"].fillna(fallback_booksum)
    yes_only = wide["p_devig"].isna() & wide["p_raw_Over"].notna()
    wide.loc[yes_only & wide["ref_booksum"].notna(), "p_devig"] = (
        wide["p_raw_Over"] / wide["ref_booksum"])
    wide = wide[wide["p_devig"].notna() & wide["p_raw_Over"].notna()]

    grp = wide.groupby(["game_pk", "snapshot", "batter_id"])
    # book_disp / best_p_devig (Phase 5B, additive): cross-book sample
    # std (NaN when a single book quotes) and the best de-vigged prob —
    # market-quality inputs for the hybrid; existing consumers select
    # their columns explicitly and are unaffected
    out = grp.agg(implied_prob=("p_devig", "median"),
                  n_books=("p_devig", "size"),
                  best_price=("price_Over", "max"),
                  book_disp=("p_devig", "std"),
                  best_p_devig=("p_devig", "max"),
                  devig_fallback=("no_ref", "max")).reset_index()
    out["devig_fallback"] = out["devig_fallback"].astype(int)
    idx = grp["price_Over"].idxmax()
    best = wide.loc[idx.dropna(), ["game_pk", "snapshot", "batter_id", "book",
                                   "p_raw_Over"]].rename(
        columns={"book": "best_book", "p_raw_Over": "best_price_implied"})
    out = out.merge(best, on=["game_pk", "snapshot", "batter_id"], how="left")

    # No (Under 0.5) side, wherever any book posts it — the fade side.
    # best No price = highest American payout on Under; n_books_no counts
    # books quoting the No side at all.
    has_no = wide[wide["p_raw_Under"].notna()]
    if len(has_no):
        gno = has_no.groupby(["game_pk", "snapshot", "batter_id"])
        no_agg = gno.agg(n_books_no=("p_raw_Under", "size"),
                         no_best_price=("price_Under", "max")).reset_index()
        nidx = gno["price_Under"].idxmax()
        no_best = has_no.loc[nidx.dropna(), [
            "game_pk", "snapshot", "batter_id", "book", "p_raw_Under"]].rename(
            columns={"book": "no_best_book",
                     "p_raw_Under": "no_best_price_implied"})
        out = (out.merge(no_agg, on=["game_pk", "snapshot", "batter_id"],
                         how="left")
                  .merge(no_best, on=["game_pk", "snapshot", "batter_id"],
                         how="left"))
    else:
        out["n_books_no"] = 0
        out["no_best_price"] = np.nan
        out["no_best_book"] = None
        out["no_best_price_implied"] = np.nan
    meta = df.drop_duplicates(["game_pk", "snapshot", "batter_id"])[
        ["game_pk", "snapshot", "batter_id", "official_date"]]
    return out.merge(meta, on=["game_pk", "snapshot", "batter_id"], how="left")


def build() -> dict:
    df = load_raw()
    df, stats = map_names(df)
    out = devig(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    stats["output_rows"] = len(out)
    stats["games"] = int(out["game_pk"].nunique())
    log.info("implied table: %d rows, %d games, unmatched rate %.4f",
             len(out), stats["games"], stats["unmatched_rate"])
    return stats


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    import json
    print(json.dumps(build(), indent=1))


if __name__ == "__main__":
    app()
