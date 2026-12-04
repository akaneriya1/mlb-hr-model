"""LightGBM training with blended labels + isotonic calibration.

Label: ``y_blend = alpha * hr_binary + (1 - alpha) * game_xhr`` trained with
``objective='cross_entropy'`` (accepts continuous targets in [0, 1]).
Early stopping and model selection are always scored against the REAL
target, ``hr_binary`` on the 2023 validation season (a binary label is a
special case of cross-entropy, so the validation Dataset simply carries
hr_binary as its label).

Temporal splits only: train <= 2022, val = 2023, test = 2024-2025 (frozen
for Stage 9 evaluation — this module never fits on test).

Procedure
---------
1. Random search (~40 configs) at alpha=0.65.
2. Alpha grid {1.0, 0.8, 0.65, 0.5, 0.35} on the top-3 configs (joint tune).
3. Isotonic calibration fit on validation predictions vs hr_binary.
4. Persist model + calibrator + feature list + config hash together.
5. An alpha=1.0 ablation model is always trained and persisted for the
   Stage 9 report.
6. ``--final`` (run only after test evaluation is frozen): retrain on all
   data through the latest built season for live inference — saved as a
   clearly separated artifact ``live/``.

Feature policy: all numeric slate columns except identifiers, labels, and
same-game outcomes (``actual_pa``, ``n_hr``, ``game_xhr``, ``hr_binary``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

MODEL_DIR = config.MODELS_DIR / "hr_model"

EXCLUDE_COLS = {
    # identifiers / strings / times
    "batter", "batter_name", "game_pk", "season", "game_type", "ts",
    "official_date", "team", "opponent", "team_id", "opp_team_id",
    "venue_id", "starter_id", "starter_hand", "b_side", "roof_type",
    # labels & same-game outcomes (leakage if used as features)
    "hr_binary", "n_hr", "game_xhr", "actual_pa", "y_blend",
}

BASE_PARAMS = dict(
    objective="cross_entropy",
    metric="cross_entropy",
    verbosity=-1,
    seed=config.RANDOM_SEED,
    feature_pre_filter=False,
)
N_SEARCH = 40
TOP_CONFIGS = 3
MAX_ROUNDS = 3000
EARLY_STOP = 100


def load_slate(seasons: range | list[int] | None = None) -> pd.DataFrame:
    seasons = seasons or range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
    frames = [pd.read_parquet(slate_path(s)) for s in seasons
              if slate_path(s).exists()]
    df = pd.concat(frames, ignore_index=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in EXCLUDE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
    return sorted(cols)


def _splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    te = df[df["season"].isin(config.TEST_SEASONS)]
    return tr, va, te


def _blend(df: pd.DataFrame, alpha: float) -> np.ndarray:
    # game_xhr can exceed noise range on multi-BBE games; clip defensively
    gx = np.clip(df["game_xhr"].to_numpy(), 0.0, 1.0)
    return alpha * df["hr_binary"].to_numpy() + (1 - alpha) * gx


def _sample_configs(rng: np.random.RandomState, n: int) -> list[dict]:
    cfgs = []
    for _ in range(n):
        cfgs.append(dict(
            num_leaves=int(rng.choice([31, 63, 95, 127, 191])),
            min_data_in_leaf=int(rng.choice([100, 250, 500, 1000, 2000])),
            learning_rate=float(rng.choice([0.02, 0.03, 0.05, 0.08])),
            feature_fraction=float(rng.choice([0.5, 0.65, 0.8, 1.0])),
            bagging_fraction=float(rng.choice([0.7, 0.85, 1.0])),
            bagging_freq=1,
            lambda_l2=float(rng.choice([0.0, 1.0, 5.0, 20.0])),
        ))
    return cfgs


def _fit(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str], alpha: float,
         cfg: dict) -> tuple[lgb.Booster, float]:
    dtr = lgb.Dataset(tr[feats], label=_blend(tr, alpha))
    dva = lgb.Dataset(va[feats], label=va["hr_binary"].astype(float), reference=dtr)
    m = lgb.train({**BASE_PARAMS, **cfg}, dtr, MAX_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    val_ll = log_loss(va["hr_binary"], m.predict(va[feats], num_iteration=m.best_iteration))
    return m, val_ll


def train(final: bool = False, quick: bool = False) -> dict:
    df = load_slate()
    feats = feature_columns(df)
    tr, va, te = _splits(df)
    log.info("slate: %d train / %d val / %d test rows, %d features",
             len(tr), len(va), len(te), len(feats))

    rng = np.random.RandomState(config.RANDOM_SEED)
    n_search = 8 if quick else N_SEARCH
    configs = _sample_configs(rng, n_search)

    stage1 = []
    for i, cfg in enumerate(configs):
        m, ll = _fit(tr, va, feats, config.ALPHA_DEFAULT, cfg)
        stage1.append((ll, cfg, m.best_iteration))
        log.info("search %d/%d: val logloss %.5f %s (iter %d)",
                 i + 1, n_search, ll, cfg, m.best_iteration)
    stage1.sort(key=lambda x: x[0])

    results = []
    for ll0, cfg, _ in stage1[:TOP_CONFIGS]:
        for alpha in config.ALPHA_GRID:
            m, ll = _fit(tr, va, feats, alpha, cfg)
            results.append({"alpha": alpha, "cfg": cfg, "val_logloss": ll,
                            "best_iter": m.best_iteration, "model": m})
            log.info("alpha %.2f cfg %s: val logloss %.5f", alpha, cfg, ll)
    best = min(results, key=lambda r: r["val_logloss"])
    log.info("BEST: alpha=%.2f val logloss %.5f cfg=%s",
             best["alpha"], best["val_logloss"], best["cfg"])

    # isotonic calibration on validation
    def calibrate_and_save(res: dict, subdir: str) -> dict:
        m = res["model"]
        val_pred = m.predict(va[feats], num_iteration=m.best_iteration)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(val_pred, va["hr_binary"])
        d = MODEL_DIR / subdir
        d.mkdir(parents=True, exist_ok=True)
        m.save_model(str(d / "model.txt"), num_iteration=m.best_iteration)
        with open(d / "calibrator.pkl", "wb") as f:
            pickle.dump(iso, f)
        cfg_hash = hashlib.sha256(
            json.dumps({"cfg": res["cfg"], "alpha": res["alpha"],
                        "features": feats}, sort_keys=True).encode()
        ).hexdigest()[:12]
        val_auc = roc_auc_score(va["hr_binary"], val_pred)
        meta = {"alpha": res["alpha"], "params": res["cfg"],
                "best_iter": res["best_iter"], "val_logloss": res["val_logloss"],
                "val_auc": val_auc, "config_hash": cfg_hash,
                "train_end": config.TRAIN_END_SEASON, "val": config.VAL_SEASON}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        (d / "features.json").write_text(json.dumps(feats))
        log.info("saved %s: val auc %.4f", d, val_auc)
        return meta

    meta = calibrate_and_save(best, "best")
    ablation = min((r for r in results if r["alpha"] == 1.0),
                   key=lambda r: r["val_logloss"])
    # NOTE: ablation_alpha1/ is a research artifact only. Production reads
    # its configuration from model/production_config.json, so re-running
    # `hrmodel train` can no longer change the production model.
    calibrate_and_save(ablation, "ablation_alpha1")

    # gain importance
    m = best["model"]
    imp = pd.DataFrame({"feature": feats, "gain": m.feature_importance("gain"),
                        "split": m.feature_importance("split")})
    imp.sort_values("gain", ascending=False).to_csv(
        MODEL_DIR / "feature_importance_gain.csv", index=False)

    if final:
        # retrain on everything through latest built season (post-freeze live model)
        alldf = df
        dall = lgb.Dataset(alldf[feats], label=_blend(alldf, best["alpha"]))
        mfinal = lgb.train({**BASE_PARAMS, **best["cfg"]}, dall,
                           best["best_iter"])
        d = MODEL_DIR / "live"
        d.mkdir(parents=True, exist_ok=True)
        mfinal.save_model(str(d / "model.txt"))
        # calibrator: reuse validation-fit isotonic (documented: no held-out
        # data exists after training on everything)
        with open(MODEL_DIR / "best" / "calibrator.pkl", "rb") as f:
            iso = pickle.load(f)
        with open(d / "calibrator.pkl", "wb") as f:
            pickle.dump(iso, f)
        (d / "features.json").write_text(json.dumps(feats))
        (d / "meta.json").write_text(json.dumps(
            {**meta, "live": True, "trained_through": int(alldf['season'].max())},
            indent=1))
        log.info("live model saved to %s", d)
    return meta


def load_model(subdir: str = "best"):
    d = MODEL_DIR / subdir
    m = lgb.Booster(model_file=str(d / "model.txt"))
    with open(d / "calibrator.pkl", "rb") as f:
        iso = pickle.load(f)
    feats = json.loads((d / "features.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    return m, iso, feats, meta


def predict_calibrated(df: pd.DataFrame, subdir: str = "best") -> np.ndarray:
    m, iso, feats, _ = load_model(subdir)
    for c in feats:
        if c not in df.columns:
            df[c] = np.nan
    raw = m.predict(df[feats])
    return iso.predict(raw)


@app.command()
def main(final: bool = typer.Option(False, "--final"),
         quick: bool = typer.Option(False, "--quick")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(final=final, quick=quick)


if __name__ == "__main__":
    app()
