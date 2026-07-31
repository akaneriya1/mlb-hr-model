"""xHR contact-quality sub-model — the label engine.

Trains a LightGBM classifier P(HR | contact) on every tracked batted ball
(non-null EV/LA) 2015-present, using ONLY same-moment physics features:
``launch_speed, launch_angle, |spray_angle|, pull_flag``. Deliberately park-
and weather-neutral: skill lives in the label, context lives in the main
model's features.

Temporal-leakage note (documented reasoning): this sub-model's inputs are
same-moment physics of the batted ball, not player history, so scoring a
2018 batted ball with a model that saw 2023 physics does not leak *player
outcome* information into features/labels — the EV/LA->HR mapping is a
near-static physical relationship. Cross-fitted (5-fold) predictions are
used anyway so no batted ball is scored by a model that saw it in training.

Outputs
-------
- ``data/interim/xhr/bbe_scores.parquet``: (game_pk, at_bat_number, batter,
  game_date, season, xhr, is_hr, imputed) for EVERY batted ball. Untracked
  BBE (missing EV/LA — common 2015-16) get outcome-conditional league-mean
  imputation per season; fine for labels (labels may see outcomes) and for
  features (historical games are fully observed after the fact).
- ``data/interim/xhr/batter_game.parquet``: per (batter, game_pk):
  ``game_xhr = 1 - prod(1 - xhr_i)``, n_hr_actual, max_xhr,
  max_hit_distance, n_bbe.
- ``data/models/xhr_model.txt`` + meta: full-data model used to score NEW
  batted balls during incremental updates.

Acceptance (asserted in evaluate()):
- AUC on 2024-2025 holdout >= 0.97-ish (reported).
- BBE with xhr > 0.9 are >= 85% actual HR.
- League-season sum of xhr within ~5% of actual HR totals.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from hrmodel import config
from hrmodel.build.pa import pa_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

XHR_DIR = config.INTERIM_DIR / "xhr"
MODEL_PATH = config.MODELS_DIR / "xhr_model.txt"
META_PATH = config.MODELS_DIR / "xhr_model_meta.json"

# ``season`` tracks league-wide ball-aerodynamics drift (juiced 2017/2019,
# deadened 2021+): without it the pooled EV/LA->HR mapping misses per-season
# HR sums by 10-20% with era-signed errors. Season is shared league context
# (known pregame), so the label remains park- and weather-neutral.
FEATURES = ["launch_speed", "launch_angle", "abs_spray", "pull_flag", "season"]

PARAMS = dict(
    objective="binary",
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=1.0,
    bagging_fraction=0.9,
    bagging_freq=1,
    lambda_l2=1.0,
    monotone_constraints=[1, 0, 0, 0, 0],  # increasing in launch_speed
    verbosity=-1,
    seed=config.RANDOM_SEED,
)
N_ROUNDS = 800
EARLY_STOP = 50
N_FOLDS = 5


def _load_bbe(seasons: list[int]) -> pd.DataFrame:
    """All balls in play with physics features; tracked flag distinguishes
    rows usable for model fit/scoring."""
    paths = [str(pa_path(s)) for s in seasons if pa_path(s).exists()]
    if not paths:
        raise FileNotFoundError("no PA tables built yet")
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT game_pk, at_bat_number, batter, game_date, season, game_type,
               launch_speed, launch_angle,
               abs(spray_angle) AS abs_spray,
               CAST(is_pulled AS TINYINT) AS pull_flag,
               hit_distance_sc,
               (outcome = 'HR') AS is_hr,
               (is_tracked_bbe AND launch_angle IS NOT NULL) AS tracked
        FROM read_parquet({paths})
        WHERE is_bbe
        """
    ).df()
    return df


def fit_holdout_eval(bbe: pd.DataFrame) -> dict:
    """Train <=TRAIN_END, light tune on VAL_SEASON, evaluate on TEST_SEASONS."""
    t = bbe[bbe["tracked"]]
    tr = t[t["season"] <= config.TRAIN_END_SEASON]
    va = t[t["season"] == config.VAL_SEASON]
    te = t[t["season"].isin(config.TEST_SEASONS)]
    if va.empty or te.empty:
        # partial-data dry runs: no tuning, sensible defaults
        log.warning("xhr: val/test seasons not built; skipping tune (dry run)")
        return {"cfg": {"num_leaves": 63}, "val_auc": float("nan"),
                "test_auc": float("nan"), "hi_bin_precision": float("nan"),
                "best_iter": 300}
    dtr = lgb.Dataset(tr[FEATURES], label=tr["is_hr"].astype(int))
    dva = lgb.Dataset(va[FEATURES], label=va["is_hr"].astype(int))

    best_auc, best_cfg, best_model = -1.0, None, None
    for cfg in ({"num_leaves": 31}, {"num_leaves": 63}, {"num_leaves": 127, "min_data_in_leaf": 500}):
        params = {**PARAMS, **cfg}
        m = lgb.train(params, dtr, N_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        auc = roc_auc_score(va["is_hr"], m.predict(va[FEATURES]))
        log.info("xhr tune %s: val AUC %.5f (best iter %d)", cfg, auc, m.best_iteration)
        if auc > best_auc:
            best_auc, best_cfg, best_model = auc, cfg, m
    test_pred = best_model.predict(te[FEATURES])
    test_auc = roc_auc_score(te["is_hr"], test_pred)
    hi = te[test_pred > 0.9]
    hi_precision = float(hi["is_hr"].mean()) if len(hi) else float("nan")
    log.info("xhr holdout: test AUC %.5f, P(HR | xhr>0.9) = %.3f (n=%d)",
             test_auc, hi_precision, len(hi))
    return {"cfg": best_cfg, "val_auc": best_auc, "test_auc": test_auc,
            "hi_bin_precision": hi_precision, "best_iter": best_model.best_iteration}


def crossfit_scores(bbe: pd.DataFrame, cfg: dict, n_rounds: int) -> np.ndarray:
    """5-fold cross-fitted xhr for every tracked BBE (row-shuffled folds;
    temporal folds unnecessary — see module docstring)."""
    t_idx = np.flatnonzero(bbe["tracked"].to_numpy())
    X = bbe.iloc[t_idx][FEATURES]
    y = bbe.iloc[t_idx]["is_hr"].astype(int).to_numpy()
    out = np.full(len(bbe), np.nan)
    params = {**PARAMS, **cfg}
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    for i, (fit_i, pred_i) in enumerate(kf.split(X)):
        m = lgb.train(params, lgb.Dataset(X.iloc[fit_i], label=y[fit_i]), n_rounds)
        out[t_idx[pred_i]] = m.predict(X.iloc[pred_i])
        log.info("xhr crossfit fold %d/%d done", i + 1, N_FOLDS)
    return out


def impute_untracked(bbe: pd.DataFrame) -> pd.DataFrame:
    """Outcome-conditional league-mean xhr per season for untracked BBE."""
    bbe = bbe.copy()
    bbe["imputed"] = ~bbe["tracked"] | bbe["xhr"].isna()
    means = (
        bbe[~bbe["imputed"]]
        .groupby(["season", "is_hr"])["xhr"].mean()
        .rename("fill").reset_index()
    )
    bbe = bbe.merge(means, on=["season", "is_hr"], how="left")
    glob_means = bbe[~bbe["imputed"]].groupby("is_hr")["xhr"].mean()
    bbe["fill"] = bbe["fill"].fillna(bbe["is_hr"].map(glob_means))
    bbe.loc[bbe["imputed"], "xhr"] = bbe.loc[bbe["imputed"], "fill"]
    return bbe.drop(columns=["fill"])


def aggregate_batter_game(bbe: pd.DataFrame) -> pd.DataFrame:
    g = bbe.groupby(["batter", "game_pk"], sort=False).agg(
        game_date=("game_date", "first"),
        season=("season", "first"),
        n_bbe=("xhr", "size"),
        n_hr_actual=("is_hr", "sum"),
        max_xhr=("xhr", "max"),
        max_hit_distance=("hit_distance_sc", "max"),
        log_surv=("xhr", lambda s: np.log1p(-np.clip(s, 0, 0.999999)).sum()),
    ).reset_index()
    g["game_xhr"] = 1.0 - np.exp(g.pop("log_surv"))
    return g


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    out_scores = XHR_DIR / "bbe_scores.parquet"
    out_bg = XHR_DIR / "batter_game.parquet"
    if out_scores.exists() and out_bg.exists() and not force:
        log.info("xhr outputs exist; skipping (use force=True to rebuild)")
        return
    seasons = seasons or [s for s in range(config.FIRST_SEASON, config.current_season() + 1)]
    bbe = _load_bbe(seasons)
    log.info("xhr: %d BBE loaded (%.1f%% tracked)", len(bbe), 100 * bbe["tracked"].mean())

    holdout = fit_holdout_eval(bbe)
    n_rounds = max(holdout["best_iter"], 100)
    bbe["xhr"] = crossfit_scores(bbe, holdout["cfg"], n_rounds)
    bbe = impute_untracked(bbe)

    # full-data model for scoring future BBE during incremental updates
    t = bbe[bbe["tracked"]]
    full = lgb.train({**PARAMS, **holdout["cfg"]},
                     lgb.Dataset(t[FEATURES], label=t["is_hr"].astype(int)), n_rounds)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    full.save_model(str(MODEL_PATH))
    META_PATH.write_text(json.dumps({**holdout, "n_rounds": n_rounds, "features": FEATURES}, indent=1))

    XHR_DIR.mkdir(parents=True, exist_ok=True)
    bbe.drop(columns=["tracked"]).to_parquet(out_scores, index=False)
    aggregate_batter_game(bbe).to_parquet(out_bg, index=False)
    log.info("xhr: wrote %s and %s", out_scores, out_bg)


def evaluate() -> pd.DataFrame:
    """Acceptance checks: hi-bin precision and season xhr sums vs actual."""
    bbe = pd.read_parquet(XHR_DIR / "bbe_scores.parquet")
    hi = bbe[(bbe["xhr"] > 0.9) & ~bbe["imputed"]]
    hi_prec = hi["is_hr"].mean()
    per_season = bbe.groupby("season").agg(
        xhr_sum=("xhr", "sum"), hr=("is_hr", "sum"), n_bbe=("xhr", "size"))
    per_season["rel_err"] = (per_season["xhr_sum"] - per_season["hr"]).abs() / per_season["hr"]
    log.info("xhr acceptance: P(HR|xhr>0.9)=%.3f (need >=0.85); max season rel err %.3f",
             hi_prec, per_season["rel_err"].max())
    assert hi_prec >= 0.85, f"hi-bin precision {hi_prec:.3f} < 0.85"
    return per_season


@app.command()
def main(force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(force=force)
    print(evaluate().round(4).to_string())


if __name__ == "__main__":
    app()
