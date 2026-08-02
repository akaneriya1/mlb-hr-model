"""Park-conditioned xHR sub-model (Phase 2, axis 1a).

Extends the xHR sub-model family with a venue-conditioned variant: the
same batted-ball physics as the base xHR (launch_speed [monotone+],
launch_angle, abs_spray, pull_flag, season) plus ``venue_id`` as a
categorical and the raw FIELD-frame spray angle (negative = LF). The
field-frame term is what makes venue conditioning meaningful: batter-frame
|spray|+pull cannot distinguish LF from RF across handedness, so an
asymmetric park (short RF porch) would be unrepresentable without it.
The park-NEUTRAL reference remains ``bbe_scores.parquet``'s xhr.

Boundary protocol (pre-registered; same as the Phase 1 stuff/embed
sub-models, audited in test_submodel_boundaries.py):

- Trained on tracked BBE of seasons <= TRAIN_END_SEASON (2022) ONLY.
- Early stopping via an internal random 10% split WITHIN <=2022 (no val
  season data is touched).
- <=2022 BBE are scored by 5-fold cross-fit (each fold's model fit on
  the other folds); 2023+ BBE are scored by the FROZEN all-<=2022 model.
- Every tracked BBE is scored under EVERY venue that appears in a built
  slate (venue set frozen at build time and recorded in meta). Venues
  unseen in <=2022 training fall through LightGBM's default categorical
  path and score ~neutral (documented limitation, e.g. parks that opened
  after 2022).

Outputs
-------
- ``data/interim/research/park_xhr_scores.parquet``: per tracked BBE:
  key columns, actual-venue score, neutral xhr, and one float32 column
  ``pv_{venue_id}`` per slate venue.
- ``data/models/research/park_xhr/``: frozen + fold models, meta.json
  with ``train_max_date`` (leakage-audited).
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

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.pa import pa_path
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

SCORES_PATH = config.INTERIM_DIR / "research" / "park_xhr_scores.parquet"
MODEL_DIR = config.MODELS_DIR / "research" / "park_xhr"

# base-xHR physics + field-frame spray + venue categorical
FEATURES = ["launch_speed", "launch_angle", "abs_spray", "pull_flag",
            "season", "spray_field", "venue_id"]
PARAMS = dict(
    objective="binary",
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=1.0,
    bagging_fraction=0.9,
    bagging_freq=1,
    lambda_l2=1.0,
    monotone_constraints=[1, 0, 0, 0, 0, 0, 0],  # increasing in launch_speed
    verbosity=-1,
    seed=config.RANDOM_SEED,
)
MAX_ROUNDS = 1200
EARLY_STOP = 60
N_FOLDS = 5


def slate_venues() -> list[int]:
    """Venue set frozen at build time: every non-null venue_id in a built
    slate season."""
    vs: set[int] = set()
    for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1):
        p = slate_path(s)
        if p.exists():
            v = pd.read_parquet(p, columns=["venue_id"])["venue_id"]
            vs |= set(v.dropna().astype(int).unique().tolist())
    return sorted(vs)


def _load_bbe() -> pd.DataFrame:
    """Tracked BBE (non-null EV/LA) with physics + actual venue + neutral
    xhr."""
    seasons = [s for s in range(config.FIRST_SEASON, config.current_season() + 1)
               if pa_path(s).exists()]
    paths = [str(pa_path(s)) for s in seasons]
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT game_pk, at_bat_number, batter, game_date, season,
               launch_speed, launch_angle,
               abs(spray_angle) AS abs_spray,
               spray_angle AS spray_field,
               CAST(is_pulled AS TINYINT) AS pull_flag,
               (outcome = 'HR') AS is_hr
        FROM read_parquet({paths})
        WHERE is_bbe AND is_tracked_bbe AND launch_angle IS NOT NULL
        """
    ).df()
    games = pdy.game_index()[["game_pk", "venue_id"]]
    df = df.merge(games, on="game_pk", how="left")
    df["venue_id"] = df["venue_id"].fillna(-1).astype(np.int32)
    neutral = pd.read_parquet(
        config.INTERIM_DIR / "xhr" / "bbe_scores.parquet",
        columns=["game_pk", "at_bat_number", "batter", "xhr"])
    n0 = len(df)
    df = df.merge(neutral, on=["game_pk", "at_bat_number", "batter"],
                  how="left")
    assert len(df) == n0, "neutral xhr join changed row count"
    return df


def _fit(X: pd.DataFrame, y: np.ndarray, n_rounds: int | None = None,
         seed_offset: int = 0) -> lgb.Booster:
    """One model; internal random 10% early-stop split when n_rounds is
    None (all data stays <=2022 — the split is for stopping only)."""
    params = {**PARAMS, "seed": config.RANDOM_SEED + seed_offset}
    if n_rounds is not None:
        return lgb.train(params, lgb.Dataset(X, label=y,
                                             categorical_feature=["venue_id"]),
                         n_rounds)
    rng = np.random.RandomState(config.RANDOM_SEED)
    val_mask = rng.rand(len(X)) < 0.1
    dtr = lgb.Dataset(X[~val_mask], label=y[~val_mask],
                      categorical_feature=["venue_id"])
    dva = lgb.Dataset(X[val_mask], label=y[val_mask], reference=dtr)
    return lgb.train(params, dtr, MAX_ROUNDS, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def build(force: bool = False) -> pd.DataFrame:
    if SCORES_PATH.exists() and not force:
        return pd.read_parquet(SCORES_PATH)
    bbe = _load_bbe()
    venues = slate_venues()
    train_mask = (bbe["season"] <= config.TRAIN_END_SEASON).to_numpy()
    train_max_date = str(bbe.loc[train_mask, "game_date"].max())
    log.info("park_xhr: %d tracked BBE (%d train <=%d, max date %s), "
             "%d slate venues", len(bbe), int(train_mask.sum()),
             config.TRAIN_END_SEASON, train_max_date, len(venues))

    X = bbe[FEATURES].copy()
    y = bbe["is_hr"].astype(int).to_numpy()

    # frozen model on all <=2022 (internal early-stop split)
    frozen = _fit(X[train_mask], y[train_mask])
    n_rounds = frozen.best_iteration
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frozen.save_model(str(MODEL_DIR / "frozen.txt"), num_iteration=n_rounds)

    # 5-fold cross-fit within <=2022 at the frozen model's round count
    rng = np.random.RandomState(config.RANDOM_SEED)
    fold = np.full(len(bbe), -1, dtype=np.int8)
    fold[train_mask] = rng.randint(0, N_FOLDS, size=int(train_mask.sum()))
    fold_models: list[lgb.Booster] = []
    for f in range(N_FOLDS):
        fit_rows = np.flatnonzero(train_mask & (fold != f))
        m = _fit(X.iloc[fit_rows], y[fit_rows], n_rounds=n_rounds,
                 seed_offset=f + 1)
        m.save_model(str(MODEL_DIR / f"fold{f}.txt"))
        fold_models.append(m)
        log.info("park_xhr fold %d/%d fit (%d rows)", f + 1, N_FOLDS,
                 len(fit_rows))

    # score every BBE under every slate venue with the row's proper model
    out = bbe[["game_pk", "at_bat_number", "batter", "game_date", "season",
               "venue_id", "is_hr"]].copy()
    out = out.rename(columns={"venue_id": "actual_venue"})
    future = np.flatnonzero(~train_mask)
    fold_rows = [np.flatnonzero(fold == f) for f in range(N_FOLDS)]
    Xv = X.copy()
    for v in venues:
        Xv["venue_id"] = np.int32(v)
        col = np.full(len(bbe), np.nan, dtype=np.float32)
        for f, rows in enumerate(fold_rows):
            col[rows] = fold_models[f].predict(Xv.iloc[rows])
        col[future] = frozen.predict(Xv.iloc[future], num_iteration=n_rounds)
        out[f"pv_{v}"] = col
        log.info("park_xhr scored venue %s", v)

    # actual-venue score (for diagnostics) + neutral reference
    av = out["actual_venue"].to_numpy()
    vcols = {v: out[f"pv_{v}"].to_numpy() for v in venues}
    actual = np.full(len(out), np.nan, dtype=np.float32)
    for v in venues:
        sel = av == v
        actual[sel] = vcols[v][sel]
    out["pxhr_actual"] = actual
    out["xhr_neutral"] = bbe["xhr"].to_numpy()

    # diagnostics on <=2022 OOF under the actual venue
    oof = train_mask & ~np.isnan(actual)
    auc_park = float(roc_auc_score(y[oof], actual[oof]))
    auc_neut = float(roc_auc_score(y[oof], bbe["xhr"].to_numpy()[oof]))
    meta = {
        "train_end_season": config.TRAIN_END_SEASON,
        "train_max_date": train_max_date,
        "features": FEATURES, "n_folds": N_FOLDS,
        "params": {k: v for k, v in PARAMS.items()
                   if k != "monotone_constraints"},
        "monotone_constraints": PARAMS["monotone_constraints"],
        "n_rounds": n_rounds, "venues": venues,
        "oof_auc_actual_venue": auc_park, "oof_auc_neutral": auc_neut,
        "n_train_bbe": int(train_mask.sum()),
    }
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("park_xhr: OOF AUC under actual venue %.5f (neutral %.5f), "
             "frozen best_iter %d", auc_park, auc_neut, n_rounds)

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SCORES_PATH, index=False)
    return out


@app.command()
def main(force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build(force=force)


if __name__ == "__main__":
    app()
