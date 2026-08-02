"""Calibration procedures (Phase 2 promotion, 2026-08-02).

``TopShrinkCalibrator`` = single isotonic followed by scalar shrinkage
of calibrated logits above the raw-score 90th percentile:

    z' = z90 + g * (z - z90)   for raw >= thresh,   z = logit(iso(raw))

Drop-in compatible with the plain ``IsotonicRegression`` the predict CLI
loads (exposes ``predict``). Monotone (g > 0), so daily rankings and
top-K picks are unchanged by construction — only top-end probability
LEVELS shrink.

``tune_g_pooled`` implements the blessed recipe: g is selected by POOLED
held-out top-decile ECE over temporal-block cross-fit folds (per-fold
tuning on ~900-row top deciles is too noisy — Phase 2 hard stop #1
review). Frozen-test verdict (phase2_final_eval.md): top-decile ECE
0.01221 vs 0.01836 control, all bootstrap CIs excluding zero.

``promote-calibrator`` (CLI) performs the one-time production migration:
re-derives the shrinkage on production's existing temporal-block OOF
predictions, preserves the old calibrator as ``calibrator_v1_isotonic.pkl``,
and writes the versioned update. Weekly retrains re-tune g automatically
(``production.retrain_production`` uses the same recipe).
"""

from __future__ import annotations

import json
import logging
import pickle
import shutil

import numpy as np
import pandas as pd
import typer
from sklearn.isotonic import IsotonicRegression

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

G_GRID = np.round(np.arange(0.60, 1.0001, 0.05), 2)
TOP_FRAC = 0.10


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class TopShrinkCalibrator:
    """Isotonic + top-end logit shrinkage; ``predict`` is the interface
    the predict CLI expects of a calibrator."""

    version = 2
    procedure = "iso_top_shrink"

    def __init__(self, iso: IsotonicRegression, thresh: float, z90: float,
                 g: float):
        self.iso = iso
        self.thresh = float(thresh)
        self.z90 = float(z90)
        self.g = float(g)

    def predict(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        cal = self.iso.predict(raw)
        z = _logit(cal)
        shrunk = _sigmoid(self.z90 + self.g * (z - self.z90))
        return np.where(raw >= self.thresh, shrunk, cal)


def _top_decile_ece(y: np.ndarray, p: np.ndarray) -> float:
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    top = q == q.max()
    return float(abs(p[top].mean() - y[top].mean()))


def tune_g_pooled(raw: np.ndarray, y: np.ndarray, fold: np.ndarray,
                  grid: np.ndarray = G_GRID) -> tuple[float, dict]:
    """Pooled held-out top-decile ECE over the given fold ids; returns
    (g_star, curve). Per fold: isotonic + thresh/z90 fit on the OTHER
    folds, shrinkage applied to the held fold."""
    folds = np.unique(fold)
    per_fold = {}
    for k in folds:
        m = fold != k
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(raw[m], y[m])
        th = float(np.percentile(raw[m], 90))
        z90 = float(_logit(iso.predict([th]))[0])
        per_fold[k] = (iso, th, z90)
    curve = {}
    for g in grid:
        pooled = np.full(len(raw), np.nan)
        for k in folds:
            held = fold == k
            iso, th, z90 = per_fold[k]
            cal = iso.predict(raw[held])
            z = _logit(cal)
            shrunk = _sigmoid(z90 + float(g) * (z - z90))
            pooled[held] = np.where(raw[held] >= th, shrunk, cal)
        curve[f"{g:.2f}"] = _top_decile_ece(y, np.clip(pooled, 1e-6, 1 - 1e-6))
    g_star = float(min(curve, key=curve.get))
    return g_star, curve


def build_top_shrink(raw: np.ndarray, y: np.ndarray, fold: np.ndarray,
                     iso_full: IsotonicRegression | None = None,
                     ) -> tuple[TopShrinkCalibrator, dict]:
    """Full-data TopShrinkCalibrator with g from ``tune_g_pooled``."""
    g_star, curve = tune_g_pooled(raw, y, fold)
    if iso_full is None:
        iso_full = IsotonicRegression(out_of_bounds="clip", y_min=0.0,
                                      y_max=1.0)
        iso_full.fit(raw, y)
    thresh = float(np.percentile(raw, 90))
    z90 = float(_logit(iso_full.predict([thresh]))[0])
    # import by canonical path so pickles reference
    # hrmodel.model.calibration.TopShrinkCalibrator even when this module
    # runs as __main__ (a __main__-pickled instance broke the predict CLI)
    from hrmodel.model.calibration import TopShrinkCalibrator as _TSC
    cal = _TSC(iso_full, thresh, z90, g_star)
    info = {"g": g_star, "g_curve_pooled_eceT": curve, "thresh": thresh,
            "z90": z90, "grid": [float(g) for g in G_GRID]}
    return cal, info


@app.command("promote-calibrator")
def promote_calibrator() -> None:
    """One-time Phase 2 promotion: version production's calibrator to
    iso_top_shrink using the existing temporal-block OOF predictions.
    No model artifact is touched; the old calibrator is preserved."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    from hrmodel.model.production import _temporal_fold_ids

    prod_dir = config.MODELS_DIR / "hr_model" / "production"
    oof_df = pd.read_parquet(config.MODELS_DIR / "hr_model"
                             / "production_oof.parquet")
    raw = oof_df["oof_raw"].to_numpy(float)
    y = oof_df["y"].to_numpy(float)
    fold = _temporal_fold_ids(oof_df)
    with open(prod_dir / "calibrator.pkl", "rb") as f:
        iso_old = pickle.load(f)
    if isinstance(iso_old, TopShrinkCalibrator):
        raise RuntimeError("production calibrator is already versioned — "
                           "refusing to re-promote")

    cal, info = build_top_shrink(raw, y, fold, iso_full=iso_old)
    log.info("g curve on production OOF: %s -> g %.2f",
             {k: round(v, 5) for k, v in info["g_curve_pooled_eceT"].items()},
             info["g"])

    v1 = prod_dir / "calibrator_v1_isotonic.pkl"
    if not v1.exists():  # record-before-overwrite
        shutil.copy2(prod_dir / "calibrator.pkl", v1)
    with open(prod_dir / "calibrator.pkl", "wb") as f:
        pickle.dump(cal, f)
    meta_path = prod_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["calibrator_update"] = {
        "version": 2, "procedure": "iso_top_shrink", **info,
        "promoted_at": "2026-08-02",
        "evidence": "data/reports/phase2_final_eval.md",
        "previous": "calibrator_v1_isotonic.pkl",
        "note": ("isotonic component identical to v1 (reused object); "
                 "only the top-end shrinkage is new. Monotone -> daily "
                 "rankings unchanged."),
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    log.info("production calibrator versioned to v2 (g=%.2f); v1 preserved "
             "at %s", info["g"], v1)


if __name__ == "__main__":
    app()
