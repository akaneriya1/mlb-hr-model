"""Production model: alpha=1.0 retrain on ALL built slate data (Stage 10).

Promoted configuration (recorded in OVERNIGHT_REPORT.md): the pure-binary
label (alpha=1.0) with the ablation's tuned hyperparameters. Validation
preferred alpha=0.80 by only 0.00005 log loss (noise) and frozen test
independently preferred alpha=1.0, so the simpler label is the default.

Procedure (``retrain-production`` CLI redoes this end to end)
-------------------------------------------------------------
1. Load every built slate season (2016 .. latest) — all completed games.
2. Hyperparameters, feature lists, boosting-round rule and calibration
   settings: ``model/production_config.json`` (tracked; the ONLY config
   source). Boosting rounds = the reference early-stopped ``best_iter``
   scaled proportionally to the number of rows being fit (no holdout
   remains to early-stop against).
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
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.model.train import BASE_PARAMS, MODEL_DIR, feature_columns, load_slate

log = logging.getLogger(__name__)

# Single tracked source of truth for the production configuration
# (hyperparameters, boosting-round rule, feature lists, calibration
# settings). Before 2026-12 these were read from ablation_alpha1/meta.json
# (overwritten by any `hrmodel train` run) and
# research/phase4_track1_candidate/meta.json — both untracked artifacts.
CONFIG_PATH = Path(__file__).with_name("production_config.json")


def load_production_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


N_FOLDS = load_production_config()["calibration"]["n_folds"]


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


def _join_track1(df: pd.DataFrame) -> pd.DataFrame:
    """Join the Phase 4 Track 1 side-tables (T/G/P2) onto the slate frame.
    Promoted 2026-08-05 (phase4_final_eval.md): production now trains on
    491 base + 11 Track 1 features."""
    from hrmodel.build.phase4_track1 import track1_path

    parts = []
    for s in sorted(df["season"].unique()):
        p = track1_path(int(s))
        if not p.exists():
            raise RuntimeError(
                f"track1 side-table missing for season {s} — run "
                "hrmodel.build.phase4_track1 before retraining")
        parts.append(pd.read_parquet(p))
    side = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    df = df.merge(side, on=["batter", "game_pk"], how="left",
                  validate="one_to_one")
    assert len(df) == n0, "track1 join changed row count"
    return df


def _preserve_prev() -> None:
    """Snapshot the current production artifact to production_prev/
    (byte-for-byte) before it is overwritten; served as the p_prev
    shadow column."""
    import shutil

    src = MODEL_DIR / "production"
    if not (src / "model.txt").exists():
        return
    dst = MODEL_DIR / "production_prev"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    log.info("previous production artifact preserved at %s", dst)


def retrain_production() -> dict:
    from hrmodel.build.phase4_track1 import FEATURE_COLS as T1_COLS
    from hrmodel.model.calibration import G_GRID

    pcfg = load_production_config()
    params = pcfg["lightgbm"]["params"]
    if pcfg["lightgbm"]["base_params"] != BASE_PARAMS:
        raise RuntimeError("train.BASE_PARAMS drifted from production_config.json")
    # boosting-round reference: the Phase 4 candidate's early stop on the
    # promoted 502-feature configuration (phase4_final_eval), scaled to
    # the full row count — the same convention Stage 10 used with the
    # ablation's best_iter for the 491 configuration.
    rounds_cfg = pcfg["boosting_rounds"]
    assert rounds_cfg["rule"] == "rows_proportional"
    ref_iter, ref_rows = rounds_cfg["ref_best_iter"], rounds_cfg["ref_rows"]
    if [float(g) for g in G_GRID] != pcfg["calibration"]["g_grid"]:
        raise RuntimeError("calibration.G_GRID drifted from production_config.json")

    df = load_slate().sort_values(["official_date", "game_pk"]).reset_index(drop=True)
    base_feats = feature_columns(df)
    if base_feats != pcfg["features"]["base"]:
        raise RuntimeError("slate feature columns differ from production_config.json "
                           "features.base — retune before promoting")
    if list(T1_COLS) != pcfg["features"]["track1"]:
        raise RuntimeError("phase4_track1.FEATURE_COLS differ from "
                           "production_config.json features.track1")
    df = _join_track1(df)
    feats = base_feats + T1_COLS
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

    _preserve_prev()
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
        "promoted_config": "base+T+G+P2 (Phase 4, 2026-08-05)",
        "promotion_evidence": "data/reports/phase4_final_eval.md",
        "scaled_from": {"best_iter": ref_iter, "rows": ref_rows,
                        "source": "phase4_track1_candidate"},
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
