"""Read-only diagnostic (2026-08-02): is the model UNDERpredicting
second-half HR for expanded-role and/or low-HR-history batters?

Uses ONLY production's stored temporal-block OOF predictions (through
2026-07-31) — no model changes, no frozen-test contact. OOF rows are
positionally aligned to the sorted slate frame (asserted on length,
label, and date sequence before anything else).

Cells: month-bucket (Mar-May / Jun-Jul / Aug-Sep, October tail included
in the late bucket) x opportunity bucket at prediction time, plus a
second cut by trailing-750-PA HR-rate terciles (within season).

Opportunity buckets, computed AS-OF each row (strictly-prior data only):
- (a) expanded role: trailing-21-day PA per team game >= 1.5x the
  player's same-season baseline rate (season start through
  min(row_date-1, Jun 30)), requiring >= 50 baseline PA (true call-ups
  therefore cannot be (a)) and >= 5 team games in the trailing window.
- (b) low-usage stable: not (a), and season-to-date PA-per-team-game
  pace below the same-season median (median over OOF rows).
- (c) regulars: everyone else.

Per cell: n, mean predicted p (honest cross-fit calibrated OOF,
``oof_cal_cv``), realized HR rate, gap = mean p - realized, with a
date-blocked bootstrap 95% CI on the gap (2,000 resamples of the cell's
unique dates, seed 42). Output: data/reports/second_half_opportunity.md.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_MD = config.REPORTS_DIR / "second_half_opportunity.md"
N_BOOT = 2_000
SEED = config.RANDOM_SEED
MONTH_BUCKETS = {"Mar-May": (3, 4, 5), "Jun-Jul": (6, 7),
                 "Aug-Sep": (8, 9, 10)}


def _month_bucket(dates: pd.Series) -> pd.Series:
    m = pd.to_datetime(dates).dt.month
    out = pd.Series("Aug-Sep", index=dates.index)
    out[m.isin(MONTH_BUCKETS["Mar-May"])] = "Mar-May"
    out[m.isin(MONTH_BUCKETS["Jun-Jul"])] = "Jun-Jul"
    return out


def _aligned_frame() -> pd.DataFrame:
    oof = pd.read_parquet(config.MODELS_DIR / "hr_model"
                          / "production_oof.parquet")
    frames = [pd.read_parquet(slate_path(s),
                              columns=["batter", "game_pk", "official_date",
                                       "season", "team_id", "ts",
                                       "b_hr_per_pa_750", "b_career_pa",
                                       "hr_binary"])
              for s in range(config.SLATE_FIRST_SEASON,
                             config.current_season() + 1)
              if slate_path(s).exists()]
    sl = (pd.concat(frames, ignore_index=True)
          .sort_values(["official_date", "game_pk"]).reset_index(drop=True))
    sl = sl[sl["official_date"] <= oof["official_date"].max()].reset_index(
        drop=True)
    assert len(sl) == len(oof), (len(sl), len(oof))
    assert (sl["official_date"].to_numpy()
            == oof["official_date"].to_numpy()).all()
    assert (sl["hr_binary"].astype(float).to_numpy()
            == oof["y"].to_numpy()).all(), "row alignment broken"
    sl["p"] = oof["oof_cal_cv"].to_numpy()
    sl["y"] = oof["y"].to_numpy()
    return sl


def _daily_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(batter-date PA counts, team-date game counts), calendar-dated."""
    ev = pdy.batter_events()[["batter", "ts", "game_pk"]]
    ev["date"] = pd.to_datetime(ev["ts"], utc=True).dt.tz_localize(None
                                                                   ).dt.normalize()
    bpa = (ev.groupby(["batter", "date"]).size().rename("pa").reset_index())

    g = pdy.game_index()
    g = g[g["abstract_status"].isin(["Final", "Live"])
          if "abstract_status" in g.columns else slice(None)]
    g["date"] = pd.to_datetime(g["official_date"])
    tg = pd.concat([
        g[["home_team_id", "date", "game_pk"]].rename(
            columns={"home_team_id": "team_id"}),
        g[["away_team_id", "date", "game_pk"]].rename(
            columns={"away_team_id": "team_id"})], ignore_index=True)
    tgc = tg.groupby(["team_id", "date"]).size().rename("games").reset_index()
    return bpa, tgc


def _window_sum(counts: pd.DataFrame, ent_col: str, val_col: str,
                queries: pd.DataFrame, qent: str, lo_off: int | None,
                name: str) -> np.ndarray:
    """Sum of val_col over (qdate - lo_off, qdate - 1] per entity;
    lo_off=None -> season-to-date needs caller-side season reset, so here
    it is (season_start, qdate-1] via a per-season cumsum reset."""
    c = counts.sort_values([ent_col, "date"]).reset_index(drop=True)
    c["season"] = c["date"].dt.year
    c["cum"] = c.groupby([ent_col, "season"])[val_col].cumsum()
    q = queries[[qent, "qdate"]].copy()
    q["season"] = q["qdate"].dt.year
    q["_order"] = np.arange(len(q))

    def asof_cum(qq: pd.DataFrame, target_dates: pd.Series) -> np.ndarray:
        left = qq.assign(adate=target_dates).sort_values("adate")
        right = c.rename(columns={ent_col: qent, "date": "adate"})[
            [qent, "season", "adate", "cum"]].sort_values("adate")
        m = pd.merge_asof(left, right, on="adate", by=[qent, "season"],
                          allow_exact_matches=True)
        return m.sort_values("_order")["cum"].fillna(0.0).to_numpy()

    hi = asof_cum(q, q["qdate"] - pd.Timedelta(days=1))
    if lo_off is None:
        return hi
    lo = asof_cum(q, q["qdate"] - pd.Timedelta(days=lo_off + 1))
    return hi - lo


def build_buckets(sl: pd.DataFrame) -> pd.DataFrame:
    bpa, tgc = _daily_counts()
    q = sl[["batter", "team_id", "official_date", "season"]].copy()
    q["qdate"] = pd.to_datetime(q["official_date"])

    sl = sl.copy()
    sl["pa_21"] = _window_sum(bpa, "batter", "pa", q, "batter", 21, "pa21")
    sl["pa_std"] = _window_sum(bpa, "batter", "pa", q, "batter", None, "pastd")
    sl["tg_21"] = _window_sum(tgc, "team_id", "games", q, "team_id", 21, "tg21")
    sl["tg_std"] = _window_sum(tgc, "team_id", "games", q, "team_id", None,
                               "tgstd")
    # baseline = season start .. min(qdate-1, Jun 30)
    qb = q.copy()
    jul1 = pd.to_datetime(qb["season"].astype(str) + "-07-01")
    qb["qdate"] = np.minimum(qb["qdate"].to_numpy(),
                             jul1.to_numpy())
    sl["pa_base"] = _window_sum(bpa, "batter", "pa", qb, "batter", None, "pab")
    sl["tg_base"] = _window_sum(tgc, "team_id", "games", qb, "team_id", None,
                                "tgb")

    r21 = sl["pa_21"] / sl["tg_21"].replace(0, np.nan)
    rbase = sl["pa_base"] / sl["tg_base"].replace(0, np.nan)
    pace = sl["pa_std"] / sl["tg_std"].replace(0, np.nan)
    med = pace.groupby(sl["season"]).transform("median")

    expanded = ((sl["pa_base"] >= 50) & (sl["tg_21"] >= 5)
                & (rbase > 0) & (r21 >= 1.5 * rbase)).fillna(False)
    low_stable = (~expanded) & (pace < med).fillna(False)
    sl["opp_bucket"] = np.where(expanded, "a_expanded",
                                np.where(low_stable, "b_low_stable",
                                         "c_regulars"))
    # second cut: trailing-750-PA HR-rate terciles within season
    sl["hr750_tercile"] = (sl.groupby("season")["b_hr_per_pa_750"]
                           .transform(lambda s: pd.qcut(s, 3, labels=[
                               "T1_low", "T2_mid", "T3_high"])))
    sl["month_bucket"] = _month_bucket(sl["official_date"])
    return sl


def _cell_stats(df: pd.DataFrame, rng: np.random.RandomState) -> dict:
    n = len(df)
    mean_p = float(df["p"].mean())
    realized = float(df["y"].mean())
    gap = mean_p - realized
    per_date = df.groupby("official_date").agg(
        sp=("p", "sum"), sy=("y", "sum"), n=("p", "size"))
    sp, sy, nn = (per_date["sp"].to_numpy(), per_date["sy"].to_numpy(),
                  per_date["n"].to_numpy(float))
    D = len(per_date)
    gaps = np.empty(N_BOOT)
    for b in range(N_BOOT):
        mult = np.bincount(rng.randint(0, D, size=D), minlength=D).astype(float)
        tot = mult @ nn
        gaps[b] = (mult @ sp - mult @ sy) / tot
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"n": n, "n_dates": D, "mean_p": mean_p, "realized": realized,
            "gap": gap, "ci_lo": float(lo), "ci_hi": float(hi)}


def run() -> None:
    sl = _aligned_frame()
    log.info("aligned OOF frame: %d rows through %s", len(sl),
             sl["official_date"].max())
    sl = build_buckets(sl)
    log.info("opportunity buckets: %s",
             sl["opp_bucket"].value_counts().to_dict())

    rng = np.random.RandomState(SEED)
    tables = {}
    for cut, col in (("opportunity", "opp_bucket"),
                     ("hr750_terciles", "hr750_tercile")):
        rows = []
        for (mb, ob), cell in sl.groupby(["month_bucket", col],
                                         observed=True):
            st = _cell_stats(cell, rng)
            rows.append({"month": mb, "bucket": str(ob), **st})
        t = pd.DataFrame(rows).sort_values(["bucket", "month"])
        t["month"] = pd.Categorical(t["month"],
                                    ["Mar-May", "Jun-Jul", "Aug-Sep"])
        tables[cut] = t.sort_values(["bucket", "month"])
        log.info("cut %s:\n%s", cut, tables[cut].round(4).to_string(index=False))

    lines = [
        "# Second-half opportunity calibration diagnostic (read-only, "
        "2026-08-02)",
        "\nProduction temporal-block OOF (`oof_cal_cv`, honest cross-fit "
        f"calibration), {len(sl):,} rows through {sl['official_date'].max()}"
        ". No model changes; frozen test untouched. Gap = mean predicted "
        "- realized (NEGATIVE gap = UNDERprediction). 95% CIs from "
        f"{N_BOOT:,} date-blocked bootstrap resamples within each cell. "
        "October tail rides in Aug-Sep. Note: the v2 top-shrink "
        "calibrator promoted today only LOWERS top-decile levels, so any "
        "underprediction found here is unaffected by it.",
    ]
    for cut, t in tables.items():
        lines += [f"\n## Cut: {cut}\n",
                  t.round(4).to_markdown(index=False)]
    REPORT_MD.write_text("\n".join(lines))
    log.info("wrote %s", REPORT_MD)


DEBUT_REPORT_MD = config.REPORTS_DIR / "debut_window_calibration.md"


def run_debut() -> None:
    """Career-experience cut (read-only, 2026-08-03): month-bucket x
    career PA AT PREDICTION TIME — <150 PA 'true debut window'
    (~<130 AB-equivalent), 150-600, >600. Question: are debut-window
    hitters underpredicted specifically in Aug-Sep (the PPI/expansion
    call-up pulse population)?"""
    sl = _aligned_frame()
    log.info("aligned OOF frame: %d rows through %s", len(sl),
             sl["official_date"].max())
    sl["month_bucket"] = _month_bucket(sl["official_date"])
    sl["career_bucket"] = pd.cut(
        sl["b_career_pa"], bins=[-1, 149, 600, np.inf],
        labels=["debut_lt150", "early_150_600", "estab_gt600"])
    log.info("career buckets: %s",
             sl["career_bucket"].value_counts().to_dict())

    rng = np.random.RandomState(SEED)
    rows = []
    for (mb, cb), cell in sl.groupby(["month_bucket", "career_bucket"],
                                     observed=True):
        st = _cell_stats(cell, rng)
        rows.append({"month": mb, "bucket": str(cb), **st})
    t = pd.DataFrame(rows)
    t["month"] = pd.Categorical(t["month"], ["Mar-May", "Jun-Jul", "Aug-Sep"])
    t = t.sort_values(["bucket", "month"])
    log.info("career cut:\n%s", t.round(4).to_string(index=False))

    lines = [
        "# Debut-window calibration diagnostic (read-only, 2026-08-03)",
        "\nProduction temporal-block OOF (`oof_cal_cv`, honest cross-fit "
        f"calibration), {len(sl):,} rows through {sl['official_date'].max()}"
        ". Cut: month-bucket x career PA at prediction time "
        "(`b_career_pa`, strictly as-of). Gap = mean predicted - realized"
        " (NEGATIVE = UNDERprediction); 95% CIs from date-blocked "
        f"bootstrap ({N_BOOT:,} resamples/cell). October tail rides in "
        "Aug-Sep. No model changes; frozen test untouched.",
        "\n## Month x career-PA bucket\n",
        t.round(4).to_markdown(index=False),
    ]
    DEBUT_REPORT_MD.write_text("\n".join(lines))
    log.info("wrote %s", DEBUT_REPORT_MD)


@app.command()
def main(cut: str = typer.Option("opportunity", "--cut",
                                 help="opportunity | debut")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if cut == "debut":
        run_debut()
    else:
        run()


if __name__ == "__main__":
    app()
