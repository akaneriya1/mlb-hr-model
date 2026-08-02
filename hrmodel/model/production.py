"""Production model: alpha=1.0 retrain on ALL built slate data (Stage 10).

Promoted configuration (recorded in OVERNIGHT_REPORT.md): the pure-binary
label (alpha=1.0) with the ablation's tuned hyperparameters. Validation
preferred alpha=0.80 by only 0.00005 log loss (noise) and frozen test
independently preferred alpha=1.0, so the simpler label is the default.

Procedure (``retrain-production`` CLI redoes this end to end)
-------------------------------------------------------------
1. Load every built slate season (2016 .. latest) — all completed games.
2. Hyperparameters: ``ablation_alpha1/meta.json`` params, verbatim.
   Boosting rounds: the ablation's early-stopped ``best_iter`` scaled
   proportionally to the number of rows being fit (no holdout remains to
   early-stop against).
3. Calibration via 5-fold temporal-block cross-fitting: contiguous date
   blocks with ~equal row counts; for each fold, train on the other four
   and predict the held-out block; pool the out-of-fold predictions and
   fit the isotonic calibrator on pooled OOF vs ``hr_binary``. OOF ECE is
   reported overall and for the top decile (where daily picks come from).
4. Train the final model on 100% of rows and pair it with the OOF-fit
   calibrator. Persist model + calibrator + feature list + config hash +
   training-data end date to ``data/models/hr_model/production/``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.model.train import BASE_PARAMS, MODEL_DIR, feature_columns, load_slate

log = logging.getLogger(__name__)

N_FOLDS = 5


def _temporal_fold_ids(df: pd.DataFrame, n_folds: int = N_FOLDS) -> np.ndarray:
    """Contiguous date blocks with ~equal row counts; a date never
    straddles two folds."""
    dates = df["official_date"]
    counts = dates.value_counts().sort_index()
    cum = counts.cumsum() / counts.sum()
    date_fold = np.minimum((cum * n_folds).apply(np.ceil).astype(int) - 1,
                           n_folds - 1)
    return dates.map(date_fold).to_numpy()


def _ece_report(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """(overall ECE over quantile bins, |conf - acc| in the top decile)."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = (pd.DataFrame({"y": y, "p": p, "bin": q})
         .groupby("bin").agg(conf=("p", "mean"), acc=("y", "mean"), n=("y", "size")))
    ece = float((g["n"] / len(y) * (g["conf"] - g["acc"]).abs()).sum())
    top = g.loc[g.index.max()]
    return ece, float(abs(top["conf"] - top["acc"]))


def retrain_production() -> dict:
    abl_meta = json.loads((MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())
    params = abl_meta["params"]
    ref_iter, ref_rows = abl_meta["best_iter"], abl_meta.get("train_rows", 283464)

    df = load_slate().sort_values(["official_date", "game_pk"]).reset_index(drop=True)
    feats = feature_columns(df)
    saved_feats = json.loads((MODEL_DIR / "ablation_alpha1" / "features.json").read_text())
    if feats != saved_feats:
        raise RuntimeError("slate feature columns differ from the tuned model's "
                           "feature list — retune before promoting")
    y = df["hr_binary"].astype(float).to_numpy()

    def n_rounds(n_rows: int) -> int:
        return max(1, round(ref_iter * n_rows / ref_rows))

    fold = _temporal_fold_ids(df)
    oof = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        tr_idx, te_idx = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        dtr = lgb.Dataset(df.iloc[tr_idx][feats], label=y[tr_idx])
        m = lgb.train({**BASE_PARAMS, **params}, dtr, n_rounds(len(tr_idx)))
        oof[te_idx] = m.predict(df.iloc[te_idx][feats])
        log.info("fold %d/%d: fit %d rows (%d rounds), scored %d OOF rows",
                 k + 1, N_FOLDS, len(tr_idx), n_rounds(len(tr_idx)), len(te_idx))

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof, y)
    cal = iso.predict(oof)
    oof_ll = log_loss(y, np.clip(cal, 1e-6, 1 - 1e-6))
    oof_auc = roc_auc_score(y, oof)

    # Phase 2 (2026-08-02): top-end logit shrinkage above the raw p90,
    # g re-tuned every retrain by pooled held-out top-decile ECE over
    # the SAME temporal folds (calibration.tune_g_pooled — the blessed
    # pooled-g recipe; frozen-test evidence in phase2_final_eval.md).
    # Monotone, so rankings/top-K are unchanged by construction.
    from hrmodel.model.calibration import build_top_shrink
    calibrator, shrink_info = build_top_shrink(oof, y, fold, iso_full=iso)
    log.info("top-shrink calibrator: g %.2f (pooled eceT curve min %.5f, "
             "identity %.5f)", shrink_info["g"],
             min(shrink_info["g_curve_pooled_eceT"].values()),
             shrink_info["g_curve_pooled_eceT"]["1.00"])

    # Honest calibration estimate: the production calibrator is fit on ALL
    # pooled OOF (in-sample ECE against it is ~0 by construction), so ECE
    # is measured with leave-one-fold-out calibrators — fit isotonic on the
    # other folds' OOF predictions, score the held-out fold, pool.
    cal_cv = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        m_k, m_o = fold == k, fold != k
        iso_k = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso_k.fit(oof[m_o], y[m_o])
        cal_cv[m_k] = iso_k.predict(oof[m_k])
    ece, ece_top = _ece_report(y, cal_cv)
    ece_raw, ece_top_raw = _ece_report(y, oof)
    log.info("pooled OOF: logloss %.5f auc %.4f | cross-fit calibrated ECE "
             "%.5f (top decile %.5f) | raw ECE %.5f (top decile %.5f)",
             oof_ll, oof_auc, ece, ece_top, ece_raw, ece_top_raw)
    pd.DataFrame({"official_date": df["official_date"], "y": y,
                  "oof_raw": oof, "oof_cal_cv": cal_cv}).to_parquet(
        MODEL_DIR / "production_oof.parquet", index=False)

    rounds_full = n_rounds(len(df))
    dall = lgb.Dataset(df[feats], label=y)
    mfinal = lgb.train({**BASE_PARAMS, **params}, dall, rounds_full)
    log.info("final model: %d rows, %d rounds", len(df), rounds_full)

    d = MODEL_DIR / "production"
    d.mkdir(parents=True, exist_ok=True)
    mfinal.save_model(str(d / "model.txt"))
    with open(d / "calibrator.pkl", "wb") as f:
        pickle.dump(calibrator, f)
    with open(d / "calibrator_v1_isotonic.pkl", "wb") as f:
        pickle.dump(iso, f)  # plain isotonic kept alongside for reference
    (d / "features.json").write_text(json.dumps(feats))
    cfg_hash = hashlib.sha256(json.dumps(
        {"cfg": params, "alpha": 1.0, "features": feats}, sort_keys=True
    ).encode()).hexdigest()[:12]
    meta = {
        "alpha": 1.0, "params": params, "num_rounds": rounds_full,
        "scaled_from": {"best_iter": ref_iter, "rows": ref_rows},
        "n_rows": len(df), "n_folds": N_FOLDS,
        "train_data_end": str(df["official_date"].max()),
        "seasons": [int(s) for s in sorted(df["season"].unique())],
        "oof_logloss": oof_ll, "oof_auc": float(oof_auc),
        "oof_ece": ece, "oof_ece_top_decile": ece_top,
        "oof_ece_raw": ece_raw, "oof_ece_top_decile_raw": ece_top_raw,
        "ece_method": "leave-one-fold-out cross-fit calibrators",
        "config_hash": cfg_hash,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "calibration": ("isotonic on pooled 5-fold temporal-block OOF "
                        "predictions + top-end logit shrinkage (g re-tuned "
                        "per retrain by pooled held-out top-decile ECE)"),
        "calibrator_update": {"version": 2, "procedure": "iso_top_shrink",
                              **shrink_info,
                              "evidence": "data/reports/phase2_final_eval.md"},
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("production model saved to %s (data through %s)", d, meta["train_data_end"])
    return meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(retrain_production(), indent=1))
