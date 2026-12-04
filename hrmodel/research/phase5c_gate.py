"""Phase 5C Stage C4: pre-registered gating for feature group S.

Gate (a) — seed gate (Amendment-1 rule, identical machinery to the
Phase 4 studies): 10 seeds (110-119), base(502 production features) vs
base+S(+9) on the classic split (train <= 2022, val 2023), production
params (ablation_alpha1) with early stopping per seed. PASS iff the
paired mean log-loss gap >= 0.0002 AND >= 2.5x the SE of the per-seed
paired differences. Diagnostics (AUC, top-decile ECE) reported either
way.

Gate (b) — rolling-origin confirmation, run ONLY on (a) PASS: folds
train < Y -> test Y, Y = 2019..2026 (2026 partial), both configs with
the production config and the production rounds-scaling convention
(ablation best_iter scaled by row count — no early stopping, no
peeking). Require: favorable mean Δll, base+S wins >= 5 of 8 folds,
and the pooled-across-folds day-block bootstrap 95% CI on Δll
excluding zero (same estimator as the Phase 5B hybrid gate:
hybrid._day_sums / _boot_ci).

HARD STOP: this module only ever writes reports. No production
artifact is touched regardless of outcome.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.research.group_s import GROUP_S, side_table_frame
from hrmodel.model.hybrid import _boot_ci, _day_sums, _row_ll
from hrmodel.research.phase4_study import (EARLY_STOP, GAP_GATE, MAX_ROUNDS,
                                        SE_MULT, SEEDS, _ece_report)
from hrmodel.model.train import BASE_PARAMS, MODEL_DIR, load_slate

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_JSON = config.REPORTS_DIR / "phase5c_gate.json"
FIRST_TEST_YEAR = 2019
REF_ROWS = 283464          # production rounds-scaling convention


def _params() -> dict:
    return json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]


def _ref_iter() -> int:
    return json.loads((config.MODELS_DIR / "research"
                       / "phase4_track1_candidate" / "meta.json"
                       ).read_text())["best_iter"]


def _load_frame() -> tuple[pd.DataFrame, list[str]]:
    """Production training frame (slate + track1 = 502 features) + the
    group-S side-table columns (cross-fit/forward per Stage C3)."""
    from hrmodel.build.phase4_track1 import FEATURE_COLS as T1_COLS
    from hrmodel.model.production import _join_track1
    from hrmodel.model.train import feature_columns

    df = load_slate().sort_values(
        ["official_date", "game_pk"]).reset_index(drop=True)
    base_feats = feature_columns(df) + T1_COLS
    df = _join_track1(df)
    n0 = len(df)
    s = side_table_frame(sorted(df["season"].unique().tolist()))
    df = df.merge(s, on=["batter", "game_pk"], how="left",
                  validate="one_to_one")
    assert len(df) == n0, "group-S join changed row count"
    cov = df[GROUP_S].notna().mean()
    log.info("group-S coverage on the training frame: %s",
             {k: round(float(v), 4) for k, v in cov.items()})
    return df, base_feats


# ---------------------------------------------------------------------------
# Gate (a): seed gate
# ---------------------------------------------------------------------------
def seed_gate(df: pd.DataFrame, base_feats: list[str]) -> dict:
    params = _params()
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    results = {}
    for name, feats in (("base", base_feats),
                        ("base_S", base_feats + GROUP_S)):
        per_seed = []
        for seed in SEEDS:
            p = {**BASE_PARAMS, **params, "seed": seed,
                 "bagging_seed": seed, "feature_fraction_seed": seed,
                 "data_random_seed": seed}
            dtr = lgb.Dataset(tr[feats], label=y_tr)
            dva = lgb.Dataset(va[feats], label=y_va, reference=dtr)
            m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(EARLY_STOP,
                                                        verbose=False)])
            pred = m.predict(va[feats], num_iteration=m.best_iteration)
            ll = float(log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6)))
            _, ece_top = _ece_report(y_va, pred)
            per_seed.append({"seed": seed, "logloss": ll,
                             "auc": float(roc_auc_score(y_va, pred)),
                             "ece_top": float(ece_top),
                             "best_iter": int(m.best_iteration)})
            log.info("%s seed %d: ll %.5f auc %.4f eceT %.5f iter %d",
                     name, seed, ll, per_seed[-1]["auc"], ece_top,
                     m.best_iteration)
        results[name] = {
            "per_seed": per_seed,
            "mean": {k: float(np.mean([s[k] for s in per_seed]))
                     for k in ("logloss", "auc", "ece_top")},
            "n_features": len(feats)}
    base_ll = np.array([s["logloss"] for s in results["base"]["per_seed"]])
    cand_ll = np.array([s["logloss"] for s in results["base_S"]["per_seed"]])
    diffs = cand_ll - base_ll
    gap = float(-diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    passes = bool(gap >= GAP_GATE and gap >= SE_MULT * se)
    verdict = {"mean_gap": gap, "se_paired": se,
               "gap_over_se": gap / se if se > 0 else float("inf"),
               "gap_gate": GAP_GATE, "se_mult": SE_MULT, "passes": passes}
    log.info("SEED GATE: gap %+.5f, SE %.5f (%.1fx) -> %s", gap, se,
             gap / se if se else float("nan"),
             "PASS" if passes else "FAIL")
    return {"results": results, "verdict": verdict}


# ---------------------------------------------------------------------------
# Gate (b): rolling-origin confirmation
# ---------------------------------------------------------------------------
def rolling_gate(df: pd.DataFrame, base_feats: list[str]) -> dict:
    params = _params()
    ref_iter = _ref_iter()
    folds, pooled = [], []
    last = int(df["season"].max())
    for y in range(FIRST_TEST_YEAR, last + 1):
        tr = df[df["season"] < y]
        te = df[df["season"] == y]
        if te.empty:
            continue
        rounds = max(1, round(ref_iter * len(tr) / REF_ROWS))
        y_tr = tr["hr_binary"].astype(float).to_numpy()
        y_te = te["hr_binary"].astype(float).to_numpy()
        preds = {}
        for name, feats in (("base", base_feats),
                            ("base_S", base_feats + GROUP_S)):
            m = lgb.train({**BASE_PARAMS, **params},
                          lgb.Dataset(tr[feats], label=y_tr), rounds)
            preds[name] = m.predict(te[feats])
        ll_b = _row_ll(y_te, preds["base"])
        ll_c = _row_ll(y_te, preds["base_S"])
        ds = _day_sums(te["official_date"].to_numpy(), ll_c, ll_b)
        est, lo, hi = _boot_ci(ds)
        folds.append({"test_year": y, "n": len(te), "rounds": rounds,
                      "ll_base": float(ll_b.mean()),
                      "ll_base_S": float(ll_c.mean()),
                      "dll": est, "ci_lo": lo, "ci_hi": hi,
                      "win": bool(est < 0)})
        pooled.append(ds)
        log.info("fold %d: base %.5f base+S %.5f dll %+.5f [%.5f, %.5f]",
                 y, folds[-1]["ll_base"], folds[-1]["ll_base_S"],
                 est, lo, hi)
    est, lo, hi = _boot_ci(pd.concat(pooled, ignore_index=True))
    wins = sum(f["win"] for f in folds)
    mean_dll = float(np.mean([f["dll"] for f in folds]))
    passes = bool(mean_dll < 0 and wins >= 5 and hi < 0)
    verdict = {"mean_dll": mean_dll, "wins": wins, "n_folds": len(folds),
               "pooled_dll": est, "pooled_ci": [lo, hi],
               "rule": "mean dll favorable AND wins >= 5/8 AND pooled "
                       "day-block 95% CI excludes zero",
               "passes": passes}
    log.info("ROLLING GATE: mean dll %+.5f, wins %d/%d, pooled %+.5f "
             "[%.5f, %.5f] -> %s", mean_dll, wins, len(folds), est, lo,
             hi, "PASS" if passes else "FAIL")
    return {"folds": folds, "verdict": verdict}


@app.command()
def main(stage: str = typer.Option("all", "--stage")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    df, base_feats = _load_frame()
    out = {}
    if REPORT_JSON.exists():
        out = json.loads(REPORT_JSON.read_text())
    if stage in ("all", "seed"):
        out["seed_gate"] = seed_gate(df, base_feats)
    run_rolling = stage == "rolling" or (
        stage == "all" and out["seed_gate"]["verdict"]["passes"])
    if run_rolling:
        out["rolling_gate"] = rolling_gate(df, base_feats)
    elif stage == "all":
        out["rolling_gate"] = {
            "skipped": "seed gate FAILED — pre-registered rule stops "
                       "here; sub-models remain for the future simulator"}
    REPORT_JSON.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v.get("verdict", v) for k, v in out.items()},
                     indent=1))


if __name__ == "__main__":
    app()
