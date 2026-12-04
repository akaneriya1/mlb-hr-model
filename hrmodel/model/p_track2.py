"""p_track2 shadow model (Phase 4 Part 2, authorized 2026-08-05).

Deployed configuration: **+A3+W2** (491 base + AAA priors + wave-2 swing
metrics, 527 features), single seed-42 LightGBM trained on all slates
<= 2025 exactly as the B3 study evaluated it (early stop on the
2026 Mar-Jul holdout), calibrated on that SAME holdout's predictions by
the standard procedure (full isotonic + top-shrink, g by pooled
top-decile ECE over 5-fold contiguous date blocks within the holdout).

Recorded rationale (verbatim from the authorization): the rookie slice
was the pre-registered evaluation axis for A3 and its evidence
(+0.00047 @ 3.9x SE over +W2, overprediction halved) warrants live
testing; the tie-break governed selection, deployment is the designated
venue for slice-driven hypotheses.

The artifact is FROZEN at its <=2025/2026-Mar-Jul vintage (documented
in meta.json); weekly production retrains do NOT touch it. It is a
shadow column only — never used for ranking, sleepers, or market
edges. Promotion discussion requires >= 3 weeks of graded postmortem
days (Part 3).

``track2_predict(feats_df)`` computes the A3/W2 features LIVE for the
day's slate frame (frozen model, fresh strictly-as-of features) from
raw statcast + AAA stores, then applies the frozen calibrator.
"""

from __future__ import annotations

import json
import logging
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build.phase4_track2 import (
    A3_COLS,
    W2_COLS,
    _aaa_bbe_stream,
    _swing_stream,
    compute_for_slate,
    track2_path,
)
from hrmodel.build.slate import slate_path
from hrmodel.research.ablation import EARLY_STOP, MAX_ROUNDS, MODEL_DIR
from hrmodel.research.phase2_study import (
    G_GRID,
    N_CAL_FOLDS,
    _fit_iso,
    _logit,
    _shrink_top,
)
from hrmodel.model.production import _ece_report
from hrmodel.model.train import BASE_PARAMS

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

SHIP_DIR = config.MODELS_DIR / "research" / "p_track2"
SEED = 42
VAL2_START, VAL2_END = "2026-03-01", "2026-07-31"


def _load_frame() -> pd.DataFrame:
    frames = []
    for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1):
        if not slate_path(s).exists():
            continue
        df = pd.read_parquet(slate_path(s))
        side = pd.read_parquet(track2_path(s))
        n0 = len(df)
        df = df.merge(side, on=["batter", "game_pk"], how="left",
                      validate="one_to_one")
        assert len(df) == n0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def train_and_ship() -> dict:
    base = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "features.json").read_text())
    params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]
    feats = base + A3_COLS + W2_COLS
    df = _load_frame()
    tr = df[df["season"] <= 2025]
    va = df[(df["season"] == 2026) & (df["official_date"] >= VAL2_START)
            & (df["official_date"] <= VAL2_END)]
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    log.info("p_track2: %d train (<=2025) / %d holdout rows", len(tr), len(va))
    p = {**BASE_PARAMS, **params, "seed": SEED, "bagging_seed": SEED,
         "feature_fraction_seed": SEED, "data_random_seed": SEED}
    dtr = lgb.Dataset(tr[feats], label=y_tr)
    dva = lgb.Dataset(va[feats], label=y_va, reference=dtr)
    m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    raw = m.predict(va[feats], num_iteration=m.best_iteration)
    ll_raw = float(-(y_va * np.log(np.clip(raw, 1e-6, 1))
                     + (1 - y_va) * np.log(np.clip(1 - raw, 1e-6, 1))).mean())
    log.info("p_track2 seed-42 fit: best_iter %d, raw holdout ll %.5f",
             m.best_iteration, ll_raw)

    dates = pd.to_datetime(va["official_date"]).to_numpy()
    blocks = np.array_split(np.sort(np.unique(dates)), N_CAL_FOLDS)
    g_curve = {}
    for g in G_GRID:
        pooled = np.full(len(raw), np.nan)
        for blk in blocks:
            held = np.isin(dates, blk)
            iso = _fit_iso(raw[~held], y_va[~held])
            th = float(np.percentile(raw[~held], 90))
            z90 = float(_logit(iso.predict([th]))[0])
            pooled[held] = _shrink_top(iso.predict(raw[held]), raw[held],
                                       th, z90, float(g))
        _, ece_top = _ece_report(y_va, np.clip(pooled, 1e-6, 1 - 1e-6))
        g_curve[f"{g:.2f}"] = float(ece_top)
    g_ship = float(min(g_curve, key=g_curve.get))
    iso_full = _fit_iso(raw, y_va)
    thresh = float(np.percentile(raw, 90))
    z90 = float(_logit(iso_full.predict([thresh]))[0])
    art = {"iso": iso_full, "thresh": thresh, "z90": z90, "g": g_ship}
    meta = {"config": "+A3+W2", "seed": SEED,
            "best_iter": int(m.best_iteration), "n_features": len(feats),
            "train_end_season": 2025,
            "calibration_window": [VAL2_START, VAL2_END],
            "raw_holdout_logloss": ll_raw,
            "g_ship": g_ship, "g_curve_pooled_eceT": g_curve,
            "thresh": thresh, "z90": z90, "frozen_vintage": True,
            "rationale": ("rookie slice was the pre-registered evaluation "
                          "axis for A3; +0.00047 @ 3.9x SE over +W2 and "
                          "halved rookie overprediction warrant live "
                          "testing; tie-break governed selection, "
                          "deployment is the venue for slice-driven "
                          "hypotheses")}
    SHIP_DIR.mkdir(parents=True, exist_ok=True)
    m.save_model(str(SHIP_DIR / "model.txt"), num_iteration=m.best_iteration)
    with open(SHIP_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(art, f)
    (SHIP_DIR / "features.json").write_text(json.dumps(feats))
    (SHIP_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("p_track2 shipped -> %s (g_ship %.2f)", SHIP_DIR, g_ship)
    return meta


def track2_predict(feats_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(calibrated p_track2, career MLB BBE at prediction) for a live
    slate frame. Computes A3/W2 features strictly as-of from the raw
    stores; frozen model + calibrator. The career-BBE column feeds the
    postmortem rookie-slice grading (< 200 BBE)."""
    feats = json.loads((SHIP_DIR / "features.json").read_text())
    model = lgb.Booster(model_file=str(SHIP_DIR / "model.txt"))
    with open(SHIP_DIR / "calibrator.pkl", "rb") as f:
        art = pickle.load(f)

    from hrmodel.build.phase4_track1 import _arm_angle_per_game
    mlb_ev = pd.read_parquet(
        config.FEATURES_DIR / "events" / "batter_events.parquet",
        columns=["batter", "ts", "is_bbe"])
    side = compute_for_slate(feats_df, _swing_stream(), _aaa_bbe_stream(),
                             mlb_ev, _arm_angle_per_game())
    df = feats_df.merge(side, on=["batter", "game_pk"], how="left",
                        validate="one_to_one", suffixes=("", "_t2"))
    for c in feats:
        if c not in df.columns:
            df[c] = np.nan
    raw = model.predict(df[feats])
    p = _shrink_top(art["iso"].predict(raw), raw, art["thresh"],
                    art["z90"], art["g"])
    return (np.clip(p, 1e-6, 1 - 1e-6),
            df["a3_mlb_bbe_n"].to_numpy(np.float64))


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    train_and_ship()


if __name__ == "__main__":
    app()
