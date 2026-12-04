"""Phase 5C Stage C2: starter-survival sub-model.

Predicts how deep a starting pitcher goes, as a distribution over total
batters faced (BF). Labels: ``batters_faced`` for ``is_starter`` rows of
pitcher_appearances, regular-season games 2016-present.

Two candidate forms, chosen by fold-1 log loss on the BF-bucket classes
{<=12, 13-18, 19-24, 25+} (train 2016-2018, val 2019; choice recorded in
the eval report and OVERNIGHT_REPORT):
  hazard    — discrete-time survival: each start expands to one row per
              BF index k = 1..bf(+1 while exited), y = 1 at the exit
              index; a binary LightGBM learns h(k | x, k) and the
              survival curve chains S(q) = prod_{k<=q} (1 - h(k)).
              Gives S(q) at every q directly (needed for the per-pass
              exposure vector).
  bucket    — multiclass LightGBM over the 4 buckets; S(q) inside a
              bucket interpolates the training-window empirical
              conditional BF distribution.

Features (as-of; slate pg_* columns are computed by the slate builder
strictly as-of): pg_expected_bf, pg_days_rest, pg_is_starter_role,
pg_velo_l3, pg_velo_decline, pg_career_starts, bf_l3 (mean BF of the
starter's 3 most recent prior starts, from pitcher_appearances),
team_bf_shrunk (team hook tendency: same-season expanding mean starter
BF strictly before the date, shrunk n/(n+20) toward the same-day league
expanding mean), opp_obp_30 / opp_pa_pg_30 (opposing-lineup trailing
offense, reusing pa_count.team_offense_for), hr_pf_overall,
elevation_m, temp_c, month.

Per (batter, game) exposure (Stage C2 deliverable, side tables keyed
batter x game_pk): the batter's j-th PA (j = 1..5) is the
(slot + 9*(j-1))-th team PA, and it is against the starter iff the
starter's total BF reaches that count: sx_p_passj = S(slot + 9*(j-1)).
Continuous and unclipped — the conceptual replacement for the 0.4-0.85
starter_pa_share clip (the old feature remains untouched).

Boundary discipline mirrors pa_count: seasons >= 2019 scored strictly
forward (train < Y), 2016-2018 season-blocked OOF; per-season metadata
records mode + train_max_date; serving model trains on all completed
seasons. Rolling-origin eval: bucket log loss vs the empirical bucket
baseline (train-window distribution by month x is_starter_role), folds
2019..2026.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.research.pa_count import team_game_table, team_offense_for

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

MODEL_DIR = config.MODELS_DIR / "starter_bf"
SIDE_DIR = config.FEATURES_DIR / "starter_bf"

FIRST_SEASON = 2016
FIRST_TEST_YEAR = 2019
BUCKET_EDGES = [12, 18, 24]           # <=12 | 13-18 | 19-24 | 25+
BUCKET_NAMES = ["le12", "13_18", "19_24", "ge25"]
N_BUCKET = 4
MAX_Q = 45                            # slot 9, 5th pass = 9 + 36
SHRINK_K = 20
LEAGUE_BF_FALLBACK = 22.0

FEATURES = ["pg_expected_bf", "pg_days_rest", "pg_is_starter_role",
            "pg_velo_l3", "pg_velo_decline", "pg_career_starts",
            "bf_l3", "team_bf_shrunk", "opp_obp_30", "opp_pa_pg_30",
            "hr_pf_overall", "elevation_m", "temp_c", "month"]

GRID = [{"num_leaves": nl, "min_data_in_leaf": md, "learning_rate": lr}
        for nl in (15, 31) for md in (200, 1000) for lr in (0.05, 0.1)]


def bf_bucket(bf: pd.Series) -> np.ndarray:
    return np.digitize(bf, BUCKET_EDGES, right=True)   # 0..3


# ---------------------------------------------------------------------------
# frame construction
# ---------------------------------------------------------------------------
def build_frame(seasons: list[int] | None = None) -> pd.DataFrame:
    seasons = seasons or list(range(FIRST_SEASON, config.current_season() + 1))
    apps, games = [], []
    for s in seasons:
        a = pd.read_parquet(
            config.SCHEDULE_DIR / f"season={s}" / "pitcher_appearances.parquet")
        g = pd.read_parquet(
            config.SCHEDULE_DIR / f"season={s}" / "games.parquet",
            columns=["game_pk", "season", "game_type", "official_date",
                     "home_team_id", "away_team_id"])
        apps.append(a.assign(season=s))
        games.append(g)
    apps = pd.concat(apps, ignore_index=True)
    games = pd.concat(games, ignore_index=True)
    games = games[games["game_type"] == "R"]

    st = apps[apps["is_starter"]].merge(games, on=["game_pk", "season"],
                                        how="inner")
    st["game_date"] = pd.to_datetime(st["official_date"])
    # the team the starter FACES (his side's opponent)
    st["opp_team_id"] = np.where(st["side"] == "home",
                                 st["away_team_id"], st["home_team_id"])

    # bf_l3: mean BF of the 3 most recent prior starts (as-of)
    st = st.sort_values(["pitcher_id", "game_date"], kind="mergesort")
    st["bf_l3"] = (st.groupby("pitcher_id")["batters_faced"]
                   .transform(lambda s: s.shift(1).rolling(3, min_periods=1)
                              .mean()))

    # team hook tendency: same-season expanding mean starter BF strictly
    # before the date, shrunk toward the same-day league expanding mean
    st = st.sort_values(["team_id", "game_date"], kind="mergesort")
    grp = st.groupby(["team_id", "season"])["batters_faced"]
    st["team_cum_mean"] = grp.transform(
        lambda s: s.shift(1).expanding().mean())
    st["team_cum_n"] = grp.transform(lambda s: s.shift(1).expanding().count())
    st = st.sort_values("game_date", kind="mergesort")
    lg = st.groupby(["season", "game_date"])["batters_faced"].mean()
    lg = lg.groupby(level=0).transform(
        lambda s: s.shift(1).expanding().mean()).rename("lg_cum_mean")
    st = st.join(lg, on=["season", "game_date"])
    st["lg_cum_mean"] = st["lg_cum_mean"].fillna(LEAGUE_BF_FALLBACK)
    n = st["team_cum_n"].fillna(0)
    st["team_bf_shrunk"] = (
        (n * st["team_cum_mean"].fillna(0) + SHRINK_K * st["lg_cum_mean"])
        / (n + SHRINK_K))

    # opposing-lineup trailing offense (reuses the C1 as-of windower)
    day = team_game_table(seasons)
    q = st[["opp_team_id", "season", "game_date"]].rename(
        columns={"opp_team_id": "team_id"})
    off = team_offense_for(q, day).rename(
        columns={"team_id": "opp_team_id", "t_obp": "opp_obp_30",
                 "t_pa_pg": "opp_pa_pg_30"})
    st = st.merge(off, on=["opp_team_id", "season", "game_date"], how="left")

    # pitcher-game slate columns: dedupe the batter-grain slate per
    # (game_pk, starter) — every batter row facing that starter carries
    # identical pg_*/park/weather values
    sl_cols = ["game_pk", "starter_id", "pg_expected_bf", "pg_days_rest",
               "pg_is_starter_role", "pg_velo_l3", "pg_velo_decline",
               "pg_career_starts", "hr_pf_overall", "elevation_m",
               "temp_c", "month"]
    sl = pd.concat([pd.read_parquet(
        config.FEATURES_DIR / "slate" / f"season={s}.parquet",
        columns=sl_cols) for s in seasons], ignore_index=True)
    sl = sl.dropna(subset=["starter_id"]).drop_duplicates(
        ["game_pk", "starter_id"])
    sl["starter_id"] = sl["starter_id"].astype(int)
    st = st.merge(sl, left_on=["game_pk", "pitcher_id"],
                  right_on=["game_pk", "starter_id"], how="inner")

    st["y"] = bf_bucket(st["batters_faced"])
    # canonical row order: the frame must be BIT-IDENTICAL whether built
    # for all seasons or a prefix (the C3 refit-and-compare test refits
    # from a subset build) — stable sorts above + a unique-key sort here
    st = st.sort_values(["game_pk", "pitcher_id"],
                        kind="mergesort").reset_index(drop=True)
    return st


# ---------------------------------------------------------------------------
# hazard form
# ---------------------------------------------------------------------------
def _expand_hazard(df: pd.DataFrame) -> pd.DataFrame:
    """One row per BF index k = 1..bf: y=0 while pitching, y=1 at exit
    (the start's final BF index). Censoring: none — every start ends."""
    reps = df["batters_faced"].clip(lower=1).to_numpy()
    idx = np.repeat(df.index.to_numpy(), reps)
    e = df.loc[idx].reset_index(drop=True)
    k = np.concatenate([np.arange(1, r + 1) for r in reps])
    e["k"] = k
    e["y_exit"] = (e["k"] == e["batters_faced"].clip(lower=1)).astype(int)
    return e


def _fit_hazard(train: pd.DataFrame, cfg: dict) -> lgb.Booster:
    e = _expand_hazard(train)
    params = {"objective": "binary", "metric": "binary_logloss",
              "verbosity": -1, "feature_fraction": 0.9,
              "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 7,
              "deterministic": True, "force_row_wise": True,
              "num_threads": 4, **cfg}
    d = lgb.Dataset(e[FEATURES + ["k"]], label=e["y_exit"])
    return lgb.train(params, d, num_boost_round=cfg.pop("_rounds", 300))


def hazard_survival(b: lgb.Booster, df: pd.DataFrame,
                    rounds: int | None = None) -> np.ndarray:
    """S[i, q-1] = P(start i reaches BF >= q), q = 1..MAX_Q."""
    n = len(df)
    S = np.ones((n, MAX_Q))
    rep = df.loc[df.index.repeat(MAX_Q)].reset_index(drop=True)
    rep["k"] = np.tile(np.arange(1, MAX_Q + 1), n)
    h = b.predict(rep[FEATURES + ["k"]], num_iteration=rounds).reshape(
        n, MAX_Q)
    # S(q) = P(BF >= q) = prod_{k<q} (1 - h(k)); S(1) = 1 by definition
    surv = np.cumprod(1 - h, axis=1)
    S[:, 1:] = surv[:, :-1]
    return S


def hazard_bucket_probs(S: np.ndarray) -> np.ndarray:
    """Bucket probs from the survival curve: P(a <= BF <= b) =
    S(a) - S(b+1)."""
    def P_ge(q):     # S is indexed q-1; beyond MAX_Q -> 0
        return S[:, q - 1] if q <= MAX_Q else np.zeros(len(S))
    p = np.stack([
        1.0 - P_ge(13),               # <=12
        P_ge(13) - P_ge(19),          # 13-18
        P_ge(19) - P_ge(25),          # 19-24
        P_ge(25),                     # 25+
    ], axis=1)
    return np.clip(p, 1e-9, 1)


# ---------------------------------------------------------------------------
# bucket form
# ---------------------------------------------------------------------------
def _fit_bucket(train: pd.DataFrame, cfg: dict,
                val: pd.DataFrame | None = None) -> lgb.Booster:
    params = {"objective": "multiclass", "num_class": N_BUCKET,
              "metric": "multi_logloss", "verbosity": -1,
              "feature_fraction": 0.9, "bagging_fraction": 0.9,
              "bagging_freq": 1, "seed": 7, "deterministic": True,
              "force_row_wise": True, "num_threads": 4, **cfg}
    rounds = params.pop("_rounds", 800)
    dtr = lgb.Dataset(train[FEATURES], label=train["y"])
    if val is not None:
        dv = lgb.Dataset(val[FEATURES], label=val["y"], reference=dtr)
        return lgb.train(params, dtr, num_boost_round=800,
                         valid_sets=[dv],
                         callbacks=[lgb.early_stopping(50, verbose=False)])
    return lgb.train(params, dtr, num_boost_round=rounds)


def bucket_survival(p_bucket: np.ndarray, train: pd.DataFrame) -> np.ndarray:
    """S(q) from bucket probs x the training-window empirical
    conditional P(BF >= q | bucket)."""
    cond = np.zeros((N_BUCKET, MAX_Q))
    for b in range(N_BUCKET):
        bf = train.loc[train["y"] == b, "batters_faced"].to_numpy()
        if len(bf) == 0:
            continue
        for q in range(1, MAX_Q + 1):
            cond[b, q - 1] = (bf >= q).mean()
    return p_bucket @ cond


def _mlogloss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-12
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1))))


def baseline_probs(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Empirical bucket distribution by (month, is_starter_role),
    Laplace +1."""
    key = ["month", "pg_is_starter_role"]
    tab = (train.groupby(key + ["y"]).size().unstack(fill_value=0)
           .reindex(columns=range(N_BUCKET), fill_value=0) + 1)
    tab = tab.div(tab.sum(axis=1), axis=0)
    idx = pd.MultiIndex.from_frame(test[key])
    p = np.array(tab.reindex(idx).to_numpy())
    glob = (train["y"].value_counts().reindex(range(N_BUCKET), fill_value=0)
            + 1)
    glob = (glob / glob.sum()).to_numpy()
    bad = np.isnan(p).any(axis=1)
    p[bad] = glob
    return p


# ---------------------------------------------------------------------------
# tuning: pick form + config on fold 1 only
# ---------------------------------------------------------------------------
def tune(df: pd.DataFrame) -> dict:
    tr = df[df["season"] <= FIRST_TEST_YEAR - 1]
    va = df[df["season"] == FIRST_TEST_YEAR]
    yv = va["y"].to_numpy()
    best = None
    ref_rows = len(tr)
    for cfg in GRID:
        bb = _fit_bucket(tr, cfg, val=va)
        ll_b = _mlogloss(yv, bb.predict(va[FEATURES]))
        cand = {"form": "bucket", **cfg, "best_iter": bb.best_iteration,
                "val_ll": ll_b}
        if best is None or ll_b < best["val_ll"]:
            best = cand
        log.info("tune bucket %s -> %.5f (iter %d)", cfg, ll_b,
                 bb.best_iteration)
    # hazard: same grid, fixed 300 rounds (its dataset is ~20x larger;
    # early stopping would need an expanded val set — use fixed rounds,
    # two round counts tried)
    for cfg in GRID[:4]:            # stay within the <=8-config budget:
        for rounds in (200, 400):   # 4 configs x 2 round counts
            bh = _fit_hazard(tr, {**cfg, "_rounds": rounds})
            S = hazard_survival(bh, va)
            ll_h = _mlogloss(yv, hazard_bucket_probs(S))
            log.info("tune hazard %s r%d -> %.5f", cfg, rounds, ll_h)
            if ll_h < best["val_ll"]:
                best = {"form": "hazard", **cfg, "rounds": rounds,
                        "val_ll": ll_h}
    best["ref_rows"] = ref_rows
    log.info("frozen: %s", best)
    return best


def _scaled(cfg: dict, base_rounds: int, n_rows: int) -> int:
    """Amendment C1-2 convention (applies to both 5C sub-models):
    rows-proportional rounds scaling from the tuned fold."""
    return max(1, round(base_rounds * n_rows / cfg["ref_rows"]))


# ---------------------------------------------------------------------------
# rolling-origin eval + side tables
# ---------------------------------------------------------------------------
def _predict_fold(tr: pd.DataFrame, te: pd.DataFrame, cfg: dict
                  ) -> tuple[np.ndarray, np.ndarray]:
    """(bucket probs, survival matrix) for a fold under the frozen cfg."""
    base = {k: cfg[k] for k in ("num_leaves", "min_data_in_leaf",
                                "learning_rate")}
    if cfg["form"] == "hazard":
        r = _scaled(cfg, cfg["rounds"], len(tr))
        b = _fit_hazard(tr, {**base, "_rounds": r})
        S = hazard_survival(b, te)
        return hazard_bucket_probs(S), S
    r = _scaled(cfg, cfg["best_iter"], len(tr))
    b = _fit_bucket(tr, {**base, "_rounds": r})
    p = b.predict(te[FEATURES])
    return p, bucket_survival(p, tr)


def evaluate(df: pd.DataFrame, cfg: dict) -> list[dict]:
    folds = []
    last = int(df["season"].max())
    for y in range(FIRST_TEST_YEAR, last + 1):
        tr, te = df[df["season"] < y], df[df["season"] == y]
        if te.empty:
            continue
        p, _ = _predict_fold(tr, te, cfg)
        yv = te["y"].to_numpy()
        folds.append({"test_year": y, "n": len(te),
                      "ll_model": _mlogloss(yv, p),
                      "ll_baseline": _mlogloss(yv, baseline_probs(tr, te))})
        log.info("fold %d: model %.5f baseline %.5f (n=%d)", y,
                 folds[-1]["ll_model"], folds[-1]["ll_baseline"], len(te))
    return folds


def _exposure_frame(te_starts: pd.DataFrame, S: np.ndarray,
                    seasons: list[int]) -> pd.DataFrame:
    """Per (batter, game): sx_p_pass1..5 = S(slot + 9*(j-1)) of the
    OPPOSING starter, via each season's lineups."""
    lu = pd.concat([pd.read_parquet(
        config.SCHEDULE_DIR / f"season={s}" / "lineups.parquet",
        columns=["game_pk", "batter_id", "team_id", "lineup_slot"])
        for s in seasons], ignore_index=True).rename(
        columns={"batter_id": "batter"})
    Sdf = pd.DataFrame({"game_pk": te_starts["game_pk"].to_numpy(),
                        "opp_team_id": te_starts["opp_team_id"].to_numpy()})
    for q in range(1, MAX_Q + 1):
        Sdf[f"s{q}"] = S[:, q - 1]
    # the starter's survival applies to batters of the team he faces
    m = lu.merge(Sdf, left_on=["game_pk", "team_id"],
                 right_on=["game_pk", "opp_team_id"], how="inner")
    out = m[["batter", "game_pk"]].copy()
    M = m[[f"s{q}" for q in range(1, MAX_Q + 1)]].to_numpy()
    rows = np.arange(len(m))
    for j in range(1, 6):
        q = (m["lineup_slot"].astype(int) + 9 * (j - 1)).to_numpy()
        out[f"sx_p_pass{j}"] = M[rows, q - 1]
    return out


def build_side_tables(df: pd.DataFrame, cfg: dict) -> None:
    SIDE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    last = int(df["season"].max())
    early = list(range(FIRST_SEASON, FIRST_TEST_YEAR))
    for season in range(FIRST_SEASON, last + 1):
        te = df[df["season"] == season]
        if te.empty:
            continue
        if season >= FIRST_TEST_YEAR:
            tr, mode = df[df["season"] < season], "forward"
        else:
            tr, mode = df[df["season"].isin(
                [s for s in early if s != season])], "oof"
        p, S = _predict_fold(tr, te.reset_index(drop=True), cfg)
        starts = te.reset_index(drop=True)[
            ["game_pk", "pitcher_id", "opp_team_id"]].copy()
        for i, nm in enumerate(BUCKET_NAMES):
            starts[f"sx_bf_{nm}"] = p[:, i]
        exp = _exposure_frame(te.reset_index(drop=True), S, [season])
        starts.to_parquet(SIDE_DIR / f"season={season}_starts.parquet",
                          index=False)
        exp.to_parquet(SIDE_DIR / f"season={season}.parquet", index=False)
        meta = {"season": season, "mode": mode,
                "train_seasons": sorted(int(s) for s in
                                        tr["season"].unique()),
                "train_max_date": str(tr["official_date"].max()),
                "n_train": len(tr), "n_scored": len(te),
                "config": {k: cfg[k] for k in
                           ("form", "num_leaves", "min_data_in_leaf",
                            "learning_rate")},
                "features": FEATURES}
        (SIDE_DIR / f"season={season}.json").write_text(
            json.dumps(meta, indent=1))
        log.info("side tables season=%d (%s): %d starts, %d batter rows",
                 season, mode, len(starts), len(exp))

    cur = config.current_season()
    tr = df[df["season"] < cur]
    base = {k: cfg[k] for k in ("num_leaves", "min_data_in_leaf",
                                "learning_rate")}
    if cfg["form"] == "hazard":
        b = _fit_hazard(tr, {**base,
                             "_rounds": _scaled(cfg, cfg["rounds"],
                                                len(tr))})
    else:
        b = _fit_bucket(tr, {**base,
                             "_rounds": _scaled(cfg, cfg["best_iter"],
                                                len(tr))})
    b.save_model(str(MODEL_DIR / "model.txt"))
    (MODEL_DIR / "meta.json").write_text(json.dumps({
        "role": "starter_bf serving model (Phase 5C C2); scores only "
                "dates in the CURRENT season, strictly after its "
                "training window",
        "train_max_date": str(tr["official_date"].max()),
        "train_end_season": cur - 1, "n_train": len(tr),
        "tuning": cfg, "features": FEATURES,
        "bucket_cond_survival": (
            None if cfg["form"] == "hazard" else
            bucket_survival(np.eye(N_BUCKET), tr).tolist())}, indent=1))
    log.info("serving model (%s): train<=%d -> %s", cfg["form"], cur - 1,
             MODEL_DIR)


@app.command()
def main(skip_tune: bool = typer.Option(False, "--skip-tune")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    df = build_frame()
    log.info("frame: %d starts, seasons %d-%d", len(df),
             df["season"].min(), df["season"].max())
    if skip_tune and (MODEL_DIR / "meta.json").exists():
        cfg = json.loads((MODEL_DIR / "meta.json").read_text())["tuning"]
    else:
        cfg = tune(df)
    folds = evaluate(df, cfg)
    build_side_tables(df, cfg)
    report = {"tuning": cfg, "folds": folds}
    (config.REPORTS_DIR / "starter_bf_eval.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    app()
