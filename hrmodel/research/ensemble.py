"""Ensemble stage (Amendment 1 pipeline): LightGBM + XGBoost + CatBoost
on the seed-study-selected feature set.

Per protocol: modest tuning for each family (small fixed grids), early
stopping on val 2023 hr_binary, average LOGITS of the three best
per-family models, single isotonic calibration fit on val applied to
the winner. Ensemble vs best-single comparison on RAW (uncalibrated)
val predictions — isotonic-on-val scored on val is optimistic for
either candidate equally, so the raw comparison is the honest one.

Nothing here touches test rows; the frozen-test pass happens once, in
``model/final_eval.py``, after this stage persists the candidate to
``data/models/research/candidate/`` (3 model files + calibrator +
feature list + meta with the winner flag).
"""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
import typer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.research.ablation import group_b_cols, load_research_frame

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

CAND_DIR = config.MODELS_DIR / "research" / "candidate"
SEED_STUDY_JSON = config.REPORTS_DIR / "seed_study.json"
SEED = config.RANDOM_SEED
MAX_ROUNDS = 3000
EARLY_STOP = 100

LGB_GRID = [
    {"num_leaves": 31, "min_data_in_leaf": 1000, "learning_rate": 0.02,
     "feature_fraction": 0.65, "bagging_fraction": 0.7, "bagging_freq": 1,
     "lambda_l2": 1.0},
    {"num_leaves": 63, "min_data_in_leaf": 1000, "learning_rate": 0.02,
     "feature_fraction": 0.65, "bagging_fraction": 0.7, "bagging_freq": 1,
     "lambda_l2": 5.0},
    {"num_leaves": 31, "min_data_in_leaf": 500, "learning_rate": 0.03,
     "feature_fraction": 0.8, "bagging_fraction": 0.85, "bagging_freq": 1,
     "lambda_l2": 1.0},
    {"num_leaves": 31, "min_data_in_leaf": 2000, "learning_rate": 0.02,
     "feature_fraction": 1.0, "bagging_fraction": 0.7, "bagging_freq": 1,
     "lambda_l2": 5.0},
]
XGB_GRID = [
    {"max_depth": 6, "min_child_weight": 500, "eta": 0.03,
     "subsample": 0.8, "colsample_bytree": 0.65, "reg_lambda": 1.0},
    {"max_depth": 8, "min_child_weight": 1000, "eta": 0.02,
     "subsample": 0.7, "colsample_bytree": 0.65, "reg_lambda": 5.0},
    {"max_depth": 6, "min_child_weight": 1000, "eta": 0.02,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
    {"max_depth": 4, "min_child_weight": 500, "eta": 0.03,
     "subsample": 0.8, "colsample_bytree": 0.65, "reg_lambda": 1.0},
]
CB_GRID = [
    {"depth": 6, "l2_leaf_reg": 3.0, "learning_rate": 0.03},
    {"depth": 8, "l2_leaf_reg": 10.0, "learning_rate": 0.02},
    {"depth": 6, "l2_leaf_reg": 10.0, "learning_rate": 0.03,
     "rsm": 0.65},
    {"depth": 7, "l2_leaf_reg": 5.0, "learning_rate": 0.02,
     "rsm": 0.8},
]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_selected() -> tuple[str, pd.DataFrame, pd.DataFrame, list[str]]:
    s = json.loads(SEED_STUDY_JSON.read_text())
    name = s["decision"]["selected"]
    df, groups = load_research_frame()
    base = groups["base"]
    feats = {
        "base": base,
        "base+A+B8": base + groups["A"] + group_b_cols(8),
        "+C+A+B8": base + groups["C"] + groups["A"] + group_b_cols(8),
    }[name]
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    return name, tr, va, feats


def fit_lgb(tr, va, feats, y_tr, y_va) -> tuple[object, float, dict, int]:
    import lightgbm as lgb
    best = None
    for cfg in LGB_GRID:
        p = {"objective": "cross_entropy", "metric": "cross_entropy",
             "verbosity": -1, "seed": SEED, "feature_pre_filter": False, **cfg}
        m = lgb.train(p, lgb.Dataset(tr[feats], label=y_tr), MAX_ROUNDS,
                      valid_sets=[lgb.Dataset(va[feats], label=y_va)],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        pred = m.predict(va[feats], num_iteration=m.best_iteration)
        ll = log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6))
        log.info("lgb %s: val ll %.5f (iter %d)", cfg, ll, m.best_iteration)
        if best is None or ll < best[1]:
            best = (m, ll, cfg, m.best_iteration)
    return best


def fit_xgb(tr, va, feats, y_tr, y_va) -> tuple[object, float, dict, int]:
    import xgboost as xgb
    dtr = xgb.DMatrix(tr[feats], label=y_tr, missing=np.nan)
    dva = xgb.DMatrix(va[feats], label=y_va, missing=np.nan)
    best = None
    for cfg in XGB_GRID:
        p = {"objective": "binary:logistic", "eval_metric": "logloss",
             "tree_method": "hist", "seed": SEED, "nthread": 8, **cfg}
        m = xgb.train(p, dtr, MAX_ROUNDS, evals=[(dva, "val")],
                      early_stopping_rounds=EARLY_STOP, verbose_eval=False)
        pred = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
        ll = log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6))
        log.info("xgb %s: val ll %.5f (iter %d)", cfg, ll, m.best_iteration)
        if best is None or ll < best[1]:
            best = (m, ll, cfg, int(m.best_iteration))
    return best


def fit_cb(tr, va, feats, y_tr, y_va) -> tuple[object, float, dict, int]:
    from catboost import CatBoostClassifier, Pool
    ptr = Pool(tr[feats], label=y_tr)
    pva = Pool(va[feats], label=y_va)
    best = None
    for cfg in CB_GRID:
        m = CatBoostClassifier(
            iterations=MAX_ROUNDS, loss_function="Logloss",
            random_seed=SEED, od_type="Iter", od_wait=EARLY_STOP,
            verbose=False, thread_count=8, **cfg)
        m.fit(ptr, eval_set=pva, use_best_model=True)
        pred = m.predict_proba(va[feats])[:, 1]
        ll = log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6))
        log.info("cb %s: val ll %.5f (iter %d)", cfg, ll,
                 m.get_best_iteration())
        if best is None or ll < best[1]:
            best = (m, ll, cfg, int(m.get_best_iteration()))
    return best


def run() -> dict:
    name, tr, va, feats = load_selected()
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    log.info("ensemble on '%s': %d features, %d train / %d val",
             name, len(feats), len(tr), len(va))

    m_lgb, ll_lgb, cfg_lgb, it_lgb = fit_lgb(tr, va, feats, y_tr, y_va)
    m_xgb, ll_xgb, cfg_xgb, it_xgb = fit_xgb(tr, va, feats, y_tr, y_va)
    m_cb, ll_cb, cfg_cb, it_cb = fit_cb(tr, va, feats, y_tr, y_va)

    import xgboost as xgb
    p_lgb = m_lgb.predict(va[feats], num_iteration=it_lgb)
    p_xgb = m_xgb.predict(xgb.DMatrix(va[feats], missing=np.nan),
                          iteration_range=(0, it_xgb + 1))
    p_cb = m_cb.predict_proba(va[feats])[:, 1]
    p_ens = 1 / (1 + np.exp(-(_logit(p_lgb) + _logit(p_xgb) + _logit(p_cb)) / 3))

    singles = {"lgb": (ll_lgb, p_lgb), "xgb": (ll_xgb, p_xgb),
               "cb": (ll_cb, p_cb)}
    best_single = min(singles, key=lambda k: singles[k][0])
    ll_ens = log_loss(y_va, np.clip(p_ens, 1e-6, 1 - 1e-6))
    res = {
        "val_logloss": {"lgb": ll_lgb, "xgb": ll_xgb, "cb": ll_cb,
                        "ensemble": float(ll_ens)},
        "val_auc": {k: float(roc_auc_score(y_va, p)) for k, (_, p) in
                    {**singles, "ensemble": (None, p_ens)}.items()},
        "best_single": best_single,
    }
    winner = "ensemble" if ll_ens < singles[best_single][0] else best_single
    res["winner"] = winner
    log.info("val logloss: %s | winner: %s", res["val_logloss"], winner)

    p_win = p_ens if winner == "ensemble" else singles[winner][1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_win, y_va)

    CAND_DIR.mkdir(parents=True, exist_ok=True)
    m_lgb.save_model(str(CAND_DIR / "lgb.txt"), num_iteration=it_lgb)
    m_xgb.save_model(str(CAND_DIR / "xgb.json"))
    m_cb.save_model(str(CAND_DIR / "cb.cbm"))
    with open(CAND_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(iso, f)
    (CAND_DIR / "features.json").write_text(json.dumps(feats))
    meta = {"feature_set": name, "n_features": len(feats), "winner": winner,
            "configs": {"lgb": cfg_lgb, "xgb": cfg_xgb, "cb": cfg_cb},
            "best_iters": {"lgb": it_lgb, "xgb": it_xgb, "cb": it_cb},
            **res,
            "train_end": config.TRAIN_END_SEASON, "val": config.VAL_SEASON,
            "calibration": "isotonic fit on val predictions of the winner"}
    (CAND_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("candidate persisted to %s", CAND_DIR)
    return meta


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(), indent=1, default=str))


if __name__ == "__main__":
    app()
