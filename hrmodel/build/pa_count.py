"""Phase 5C Stage C1: PA-count distribution sub-model.

Predicts each starting batter's plate-appearance count for the game as a
5-class distribution over {<=2, 3, 4, 5, >=6}. Labels are actual PA
counts from the PA table (game_type R), 2016-present; the training frame
is the slate feature store (one row per starting batter per game), so
every feature is as-of by construction of the slate builder.

Features (15, all present in the slate except the two team-offense
columns built here as-of from the PA table): lineup_slot, is_home,
team_obp_30 / team_pa_pg_30 (trailing 30 calendar days, games strictly
before the row's date, league-filled under 15 games), opposing-starter
quality blend px_allowed_blend = coalesce(p_xwobacon_allowed_400, _1200,
_prev), pg_expected_bf, pen_k_rate_200, pen_hr_per_pa_allowed_200,
hr_pf_overall, elevation_m, temp_c, month, game_number, is_night.

Amendment C1-1 (recorded in OVERNIGHT_REPORT Phase 5C): the design's
"runs/game" team-offense feature is implemented as trailing team
PA-per-game. Final scores are not stored in the schedule tables and
would need a new ingestion; PA/game is computable as-of from the same
table that supplies the labels and is the mechanically closer driver of
individual PA counts (lineup turnover).

Model: LightGBM multiclass (5 classes), tuned over <= 8 configs inside
the earliest fold ONLY (train 2016-2018, val 2019), config frozen for
all folds. Baseline: empirical class distribution by lineup_slot x
home/away from each fold's training window (Laplace +1).

Rolling-origin evaluation: train <= Y-1 -> test Y, Y = 2019..2026
(2026 partial). Metric: multiclass log loss vs the baseline, per fold.

Per-row outputs (side tables data/features/pa_count/season=Y.parquet):
pa_p_le2, pa_p_3, pa_p_4, pa_p_5, pa_p_ge6, pa_e, pa_var, pa_p_ge5.
E[PA]/Var[PA] use class-conditional PA means/variances measured on the
scoring model's own training window (meta), never on scored data.
Boundary discipline (Stage C3): seasons >= 2019 are scored strictly
forward by the fold model trained through Y-1; seasons 2016-2018 (the
earliest training window) are scored season-blocked OOF (train on the
other two earliest seasons). Per-season metadata records mode +
train_max_date; test_submodel_boundaries.py asserts them.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

MODEL_DIR = config.MODELS_DIR / "pa_count"
SIDE_DIR = config.FEATURES_DIR / "pa_count"

FIRST_SEASON = 2016
FIRST_TEST_YEAR = 2019
CLASS_EDGES = [2, 3, 4, 5]            # <=2 | 3 | 4 | 5 | >=6
CLASS_NAMES = ["le2", "3", "4", "5", "ge6"]
N_CLASS = 5

FEATURES = ["lineup_slot", "is_home", "team_obp_30", "team_pa_pg_30",
            "px_allowed_blend", "pg_expected_bf", "pen_k_rate_200",
            "pen_hr_per_pa_allowed_200", "hr_pf_overall", "elevation_m",
            "temp_c", "month", "game_number", "is_night"]

# tuning grid (8 configs, earliest fold only — pre-registered)
GRID = [{"num_leaves": nl, "min_data_in_leaf": md, "learning_rate": lr}
        for nl in (15, 31) for md in (200, 1000) for lr in (0.05, 0.1)]


def pa_class(n: pd.Series) -> np.ndarray:
    return np.digitize(n, CLASS_EDGES, right=True)  # 0..4


# ---------------------------------------------------------------------------
# frame construction
# ---------------------------------------------------------------------------
def _labels(seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        pa = pd.read_parquet(config.INTERIM_DIR / "pa" / f"season={s}.parquet",
                             columns=["game_pk", "batter", "game_type"])
        pa = pa[pa["game_type"] == "R"]
        g = pa.groupby(["game_pk", "batter"]).size().rename("n_pa").reset_index()
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


LEAGUE_OBP_FALLBACK = 0.315    # global constants for all-thin days
LEAGUE_PA_PG_FALLBACK = 38.0   # (opening week); documented in Phase 5C


def team_game_table(seasons: list[int]) -> pd.DataFrame:
    """Per (team_id, game_pk): game date, PA count, on-base count — from
    the PA table with the team side resolved via stored lineups."""
    rows = []
    for s in seasons:
        pa = pd.read_parquet(config.INTERIM_DIR / "pa" / f"season={s}.parquet",
                             columns=["game_pk", "batter", "outcome",
                                      "game_date", "game_type"])
        pa = pa[pa["game_type"] == "R"]
        lu = pd.read_parquet(
            config.SCHEDULE_DIR / f"season={s}" / "lineups.parquet",
            columns=["game_pk", "batter_id", "team_id"]).rename(
            columns={"batter_id": "batter"})
        m = pa.merge(lu, on=["game_pk", "batter"], how="inner")
        m["on_base"] = m["outcome"].isin(["hit", "HR", "BB", "HBP"])
        day = (m.groupby(["team_id", "game_date", "game_pk"])
               .agg(pa_n=("outcome", "size"), ob=("on_base", "sum"))
               .reset_index())
        day["season"] = s
        rows.append(day)
    day = pd.concat(rows, ignore_index=True)
    day["game_date"] = pd.to_datetime(day["game_date"])
    return day


def team_offense_for(queries: pd.DataFrame, day: pd.DataFrame
                     ) -> pd.DataFrame:
    """Trailing-30-day team OBP / PA-per-game for arbitrary
    (team_id, season, game_date) queries — games strictly before the
    query date, same season. Identical code path for training frames
    and live serving (Stage C3 parity); a query date later than every
    stored game (today) simply windows over the completed games."""
    q = (queries[["team_id", "season", "game_date"]]
         .drop_duplicates().reset_index(drop=True))
    q["qid"] = q.index
    j = q.merge(day, on=["team_id", "season"], how="left",
                suffixes=("", "_g"))
    inwin = (j["game_date_g"] < j["game_date"]) \
        & (j["game_date_g"] >= j["game_date"] - pd.Timedelta(days=30))
    j = j[inwin]
    agg = (j.groupby("qid")
           .agg(ob=("ob", "sum"), pa_n=("pa_n", "sum"),
                n_games=("game_pk", "nunique")))
    q = q.join(agg, on="qid")
    q["t_obp"] = q["ob"] / q["pa_n"]
    q["t_pa_pg"] = q["pa_n"] / q["n_games"]
    q["n_games"] = q["n_games"].fillna(0)
    # thin windows (< 15 games, early season): same-day mean of the
    # non-thin queried teams, else global fallback constants
    thick = q["n_games"] >= 15
    lg = (q[thick].groupby("game_date")[["t_obp", "t_pa_pg"]].mean()
          .rename(columns={"t_obp": "lg_obp", "t_pa_pg": "lg_pa_pg"}))
    q = q.join(lg, on="game_date")
    thin = ~thick
    q.loc[thin, "t_obp"] = q.loc[thin, "lg_obp"].fillna(LEAGUE_OBP_FALLBACK)
    q.loc[thin, "t_pa_pg"] = q.loc[thin, "lg_pa_pg"].fillna(
        LEAGUE_PA_PG_FALLBACK)
    return q[["team_id", "season", "game_date", "t_obp", "t_pa_pg"]]


def build_frame(seasons: list[int] | None = None) -> pd.DataFrame:
    seasons = seasons or list(range(FIRST_SEASON, config.current_season() + 1))
    slate_cols = ["batter", "game_pk", "official_date", "season",
                  "lineup_slot", "is_home", "pg_expected_bf",
                  "p_xwobacon_allowed_400", "p_xwobacon_allowed_1200",
                  "p_xwobacon_allowed_prev", "pen_k_rate_200",
                  "pen_hr_per_pa_allowed_200", "hr_pf_overall",
                  "elevation_m", "temp_c", "month", "game_number",
                  "is_night"]
    sl = pd.concat([pd.read_parquet(
        config.FEATURES_DIR / "slate" / f"season={s}.parquet",
        columns=slate_cols) for s in seasons], ignore_index=True)
    sl = attach_features(sl, seasons)
    lab = _labels(seasons)
    df = sl.merge(lab, on=["game_pk", "batter"], how="left")
    # games with NO PA rows at all (postponed / suspended / absent from
    # the PA table) have no label — drop the game, don't call it 0 PA;
    # a lineup batter with 0 PA in a game that WAS played is a genuine
    # (rare) outcome and stays in class <=2
    dead = ~df["game_pk"].isin(
        lab["game_pk"].unique())
    if dead.any():
        log.info("dropping %d rows from %d games absent from the PA table",
                 int(dead.sum()), df.loc[dead, "game_pk"].nunique())
        df = df[~dead]
    df["n_pa"] = df["n_pa"].fillna(0).astype(int)
    df["y"] = pa_class(df["n_pa"])
    return df


def attach_features(sl: pd.DataFrame, seasons: list[int]) -> pd.DataFrame:
    """Adds the built columns (team offense, starter-quality blend) to a
    slate-shaped frame. Serving uses this same function (Stage C3
    train/serve parity)."""
    sl = sl.copy()
    sl["px_allowed_blend"] = (sl["p_xwobacon_allowed_400"]
                              .fillna(sl["p_xwobacon_allowed_1200"])
                              .fillna(sl["p_xwobacon_allowed_prev"]))
    if "team_id" not in sl.columns:
        lu = pd.concat([pd.read_parquet(
            config.SCHEDULE_DIR / f"season={s}" / "lineups.parquet",
            columns=["game_pk", "batter_id", "team_id"]).rename(
            columns={"batter_id": "batter"}) for s in seasons],
            ignore_index=True).drop_duplicates(["game_pk", "batter"])
        sl = sl.merge(lu, on=["game_pk", "batter"], how="left")
    sl["game_date"] = pd.to_datetime(sl["official_date"])
    day = team_game_table(seasons)
    team = team_offense_for(sl, day)
    sl = sl.merge(team, on=["team_id", "season", "game_date"], how="left")
    return sl.rename(columns={"t_obp": "team_obp_30",
                              "t_pa_pg": "team_pa_pg_30"})


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def _fit(train: pd.DataFrame, cfg: dict, val: pd.DataFrame | None = None
         ) -> lgb.Booster:
    # deterministic training: the C3 boundary test refits season 2019
    # from the recorded window and asserts EXACT equality vs the stored
    # side table — bit-reproducibility is load-bearing here
    params = {"objective": "multiclass", "num_class": N_CLASS,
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


def _mlogloss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-12
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1))))


def baseline_probs(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Empirical class distribution by (lineup_slot, is_home), Laplace +1."""
    tab = (train.groupby(["lineup_slot", "is_home", "y"]).size()
           .unstack(fill_value=0).reindex(columns=range(N_CLASS), fill_value=0)
           + 1)
    tab = tab.div(tab.sum(axis=1), axis=0)
    idx = pd.MultiIndex.from_frame(test[["lineup_slot", "is_home"]])
    p = np.array(tab.reindex(idx).to_numpy())
    # unseen (slot, home) cells: global training distribution
    glob = (train["y"].value_counts().reindex(range(N_CLASS), fill_value=0)
            + 1)
    glob = (glob / glob.sum()).to_numpy()
    bad = np.isnan(p).any(axis=1)
    p[bad] = glob
    return p


def class_stats(train: pd.DataFrame) -> dict:
    """Class-conditional mean/var of actual PA, from a training window."""
    g = train.groupby("y")["n_pa"]
    m = g.mean().reindex(range(N_CLASS)).to_numpy()
    v = g.var(ddof=0).reindex(range(N_CLASS)).fillna(0).to_numpy()
    return {"m": m.tolist(), "v": v.tolist()}


def emit_outputs(p: np.ndarray, stats: dict) -> pd.DataFrame:
    m, v = np.array(stats["m"]), np.array(stats["v"])
    e = p @ m
    var = p @ (v + m ** 2) - e ** 2
    out = pd.DataFrame(p, columns=[f"pa_p_{c}" for c in CLASS_NAMES])
    out["pa_e"] = e
    out["pa_var"] = var
    out["pa_p_ge5"] = p[:, 3] + p[:, 4]
    return out


# ---------------------------------------------------------------------------
# tuning + rolling-origin evaluation
# ---------------------------------------------------------------------------
def tune(df: pd.DataFrame) -> dict:
    tr = df[df["season"] <= FIRST_TEST_YEAR - 1]
    va = df[df["season"] == FIRST_TEST_YEAR]
    best, best_ll = None, np.inf
    for cfg in GRID:
        b = _fit(tr, cfg, val=va)
        p = b.predict(va[FEATURES])
        ll = _mlogloss(va["y"].to_numpy(), p)
        log.info("tune %s -> val ll %.5f (iter %d)", cfg, ll,
                 b.best_iteration)
        if ll < best_ll:
            best, best_ll = {**cfg, "best_iter": b.best_iteration,
                             "val_ll": ll}, ll
    best["ref_rows"] = len(tr)
    log.info("frozen config: %s", best)
    return best


def _rounds(cfg: dict, n_rows: int) -> int:
    """Amendment C1-2: rows-proportional rounds scaling from the tuned
    fold (the Stage-10 / Phase-5B serving convention) — a fixed raw
    iteration count underfits as the training window grows (observed:
    fold-2022/2023 regressions vs baseline under fixed 81 rounds,
    pa_count_build.log of the first run)."""
    return max(1, round(cfg["best_iter"] * n_rows / cfg["ref_rows"]))


def evaluate(df: pd.DataFrame, cfg: dict) -> list[dict]:
    folds = []
    last = int(df["season"].max())
    for y in range(FIRST_TEST_YEAR, last + 1):
        tr = df[df["season"] < y]
        te = df[df["season"] == y]
        if te.empty:
            continue
        base_cfg = {k: cfg[k] for k in
                    ("num_leaves", "min_data_in_leaf", "learning_rate")}
        r = _rounds(cfg, len(tr))
        b = _fit(tr, {**base_cfg, "_rounds": r})
        p = b.predict(te[FEATURES])
        pb = baseline_probs(tr, te)
        yv = te["y"].to_numpy()
        folds.append({
            "test_year": y, "n": len(te),
            "ll_model": _mlogloss(yv, p),
            "ll_baseline": _mlogloss(yv, pb),
            "e_pa_mae": float(np.abs(
                emit_outputs(p, class_stats(tr))["pa_e"].to_numpy()
                - te["n_pa"].to_numpy()).mean()),
        })
        log.info("fold %d: model %.5f baseline %.5f (n=%d)", y,
                 folds[-1]["ll_model"], folds[-1]["ll_baseline"], len(te))
    return folds


# ---------------------------------------------------------------------------
# artifacts + side tables (boundary discipline, Stage C3)
# ---------------------------------------------------------------------------
def build_side_tables(df: pd.DataFrame, cfg: dict) -> None:
    SIDE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = {k: cfg[k] for k in
                ("num_leaves", "min_data_in_leaf", "learning_rate")}
    last = int(df["season"].max())
    early = list(range(FIRST_SEASON, FIRST_TEST_YEAR))

    for season in range(FIRST_SEASON, last + 1):
        te = df[df["season"] == season]
        if te.empty:
            continue
        if season >= FIRST_TEST_YEAR:                       # strictly forward
            tr = df[df["season"] < season]
            mode = "forward"
        else:                                               # earliest-window OOF
            tr = df[df["season"].isin([s for s in early if s != season])]
            mode = "oof"
        r = _rounds(cfg, len(tr))
        b = _fit(tr, {**base_cfg, "_rounds": r})
        p = b.predict(te[FEATURES])
        out = emit_outputs(p, class_stats(tr))
        out.insert(0, "batter", te["batter"].to_numpy())
        out.insert(1, "game_pk", te["game_pk"].to_numpy())
        out.to_parquet(SIDE_DIR / f"season={season}.parquet", index=False)
        meta = {"season": season, "mode": mode,
                "train_seasons": sorted(int(s) for s in
                                        tr["season"].unique()),
                "train_max_date": str(tr["official_date"].max()),
                "n_train": len(tr), "n_scored": len(te),
                "config": base_cfg, "num_iteration": r,
                "class_stats": class_stats(tr), "features": FEATURES}
        (SIDE_DIR / f"season={season}.json").write_text(
            json.dumps(meta, indent=1))
        log.info("side table season=%d (%s, train<=%s): %d rows", season,
                 mode, meta["train_max_date"], len(te))

    # serving model: trained on ALL completed seasons (< current), for
    # live scoring of the current season by predict (Stage C3)
    cur = config.current_season()
    tr = df[df["season"] < cur]
    r = _rounds(cfg, len(tr))
    b = _fit(tr, {**base_cfg, "_rounds": r})
    b.save_model(str(MODEL_DIR / "model.txt"))
    (MODEL_DIR / "meta.json").write_text(json.dumps({
        "role": "pa_count serving model (Phase 5C C1); scores only "
                "dates in the CURRENT season, strictly after its "
                "training window",
        "train_max_date": str(tr["official_date"].max()),
        "train_end_season": cur - 1, "n_train": len(tr),
        "config": base_cfg, "num_iteration": r,
        "class_stats": class_stats(tr), "features": FEATURES,
        "tuning": cfg}, indent=1))
    log.info("serving model: train<=%d (%d rows) -> %s", cur - 1, len(tr),
             MODEL_DIR)


@app.command()
def main(skip_tune: bool = typer.Option(False, "--skip-tune")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    df = build_frame()
    log.info("frame: %d rows, seasons %d-%d", len(df), df["season"].min(),
             df["season"].max())
    if skip_tune and (MODEL_DIR / "meta.json").exists():
        cfg = json.loads((MODEL_DIR / "meta.json").read_text())["tuning"]
    else:
        cfg = tune(df)
    folds = evaluate(df, cfg)
    build_side_tables(df, cfg)
    report = {"tuning": cfg, "folds": folds}
    (config.REPORTS_DIR / "pa_count_eval.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    app()
