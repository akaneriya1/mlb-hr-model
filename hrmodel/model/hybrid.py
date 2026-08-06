"""Phase 5B: market-residual hybrid — tuning, rolling-origin evaluation,
pre-registered deployment gate, and (gate-conditional) serving artifact.

Model: LightGBM residual on ``base_margin`` (init_score), objective
cross_entropy, labels hr_binary. Predictions are ALWAYS computed as
sigmoid(base_margin + booster raw margin) — LightGBM's ``predict`` does
not re-apply init_score. Features = 502 production features +
market-quality block + is_closing + p_indep_oof (base_margin is the
offset, never a tree feature).

Tuning (pre-registered): 12 configs sampled without replacement
(seed 42) from the 16-cell grid num_leaves {15,31} x min_data_in_leaf
{500,2000} x lr {0.02,0.05} x lambda_l2 {1,5}, selected INSIDE fold 1's
train era only — internal temporal split train <= 2023-08-31 /
val 2023-09-01..2023-12-31, early stopping (patience 100, max 3000) on
val hr_binary log loss. Config + best_iter frozen for all folds;
per-fold rounds = best_iter scaled by train-row ratio.

Folds: F1 train 2023-05-03..2023-12-31, test 2024; F2 train <= 2024,
test 2025; F3 train <= 2025, test 2026-03..2026-07-31.

Baselines per fold, per cutoff, on the IDENTICAL test rows:
(i) calibrated-market — isotonic fit per cutoff on the fold's train-era
    consensus vs hr_binary (the fair de-shaded market);
(ii) independent production-config model — 502 features, production
    hyperparameters, trained on ALL slate rows in the fold's train
    window (market-blind), reference iteration from the same internal
    fold-1 split (Amendment 5B-2), production calibration recipe.

Calibration everywhere = production recipe: 5-fold temporal-block OOF
within the model's own train era, pooled isotonic + top-shrink auto-g
(``build_top_shrink``).

Deployment gate (mechanical, pre-registered): hybrid beats BOTH
baselines on log loss in >= 2 of 3 folds at EACH cutoff, AND the
pooled-across-folds day-block bootstrap 95% CI on the log-loss delta
excludes zero against each baseline at each cutoff. Everything ->
``data/reports/hybrid_eval.md`` (+ .json). Gate fails -> report, stop,
no deployment.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import logging
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.model.calibration import build_top_shrink
from hrmodel.model.hybrid_data import MQ_COLS, OUT_PATH as DATASET_PATH
from hrmodel.model.production import _ece_report, _temporal_fold_ids
from hrmodel.model.train import BASE_PARAMS, MODEL_DIR

log = logging.getLogger(__name__)

HYBRID_DIR = config.MODELS_DIR / "hybrid"
REPORT_MD = config.REPORTS_DIR / "hybrid_eval.md"
REPORT_JSON = config.REPORTS_DIR / "hybrid_eval.json"

TUNE_TRAIN_END = "2023-08-31"
TUNE_VAL_END = "2023-12-31"
FOLDS = (("F1", "2023-12-31", "2024-01-01", "2024-12-31"),
         ("F2", "2024-12-31", "2025-01-01", "2025-12-31"),
         ("F3", "2025-12-31", "2026-03-01", "2026-07-31"))
CUTOFFS = ("morning", "closing")
N_CAL_FOLDS = 5
N_BOOT = 2000
MAX_ROUNDS = 3000
EARLY_STOP = 100

GRID = [dict(num_leaves=nl, min_data_in_leaf=mdl, learning_rate=lr,
             lambda_l2=l2)
        for nl, mdl, lr, l2 in itertools.product(
            (15, 31), (500, 2000), (0.02, 0.05), (1.0, 5.0))]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def hybrid_features(prod_feats: list[str]) -> list[str]:
    return prod_feats + MQ_COLS + ["is_closing", "p_indep_oof"]


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    prod_feats = json.loads(
        (MODEL_DIR / "production" / "features.json").read_text())
    df = pd.read_parquet(DATASET_PATH)
    return df, prod_feats


def load_slate_window(end: str) -> pd.DataFrame:
    """All slate rows (market join NOT required) 2023-05-03..end with the
    502 production features — the independent baseline's train frame."""
    from hrmodel.model.production import _join_track1
    from hrmodel.model.train import load_slate

    s = load_slate([2023, 2024, 2025, 2026])
    s = s[(s["official_date"] >= "2023-05-03")
          & (s["official_date"] <= end)].copy()
    return _join_track1(s)


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------
def fit_residual(tr: pd.DataFrame, feats: list[str], params: dict,
                 rounds: int) -> lgb.Booster:
    dtr = lgb.Dataset(tr[feats], label=tr["hr_binary"].astype(float),
                      init_score=tr["base_margin"].to_numpy())
    return lgb.train({**BASE_PARAMS, **params}, dtr, rounds)


def predict_residual(model: lgb.Booster, df: pd.DataFrame,
                     feats: list[str]) -> np.ndarray:
    margin = model.predict(df[feats], raw_score=True)
    return _sigmoid(df["base_margin"].to_numpy() + margin)


def crossfit_calibrator(tr: pd.DataFrame, feats: list[str], params: dict,
                        rounds_for, residual: bool):
    """Production recipe on the model's own train era: 5 temporal-block
    folds, OOF predictions, pooled isotonic + top-shrink auto-g.
    ``rounds_for(n_rows)`` supplies the boosting rounds; ``residual``
    switches between the hybrid (init_score) and plain fits."""
    fold = _temporal_fold_ids(tr, N_CAL_FOLDS)
    oof = np.full(len(tr), np.nan)
    y = tr["hr_binary"].astype(float).to_numpy()
    for k in range(N_CAL_FOLDS):
        tr_idx = np.flatnonzero(fold != k)
        te_idx = np.flatnonzero(fold == k)
        sub = tr.iloc[tr_idx]
        n_rounds = rounds_for(len(tr_idx))
        if residual:
            m = fit_residual(sub, feats, params, n_rounds)
            oof[te_idx] = predict_residual(m, tr.iloc[te_idx], feats)
        else:
            dtr = lgb.Dataset(sub[feats], label=sub["hr_binary"].astype(float))
            m = lgb.train({**BASE_PARAMS, **params}, dtr, n_rounds)
            oof[te_idx] = m.predict(tr.iloc[te_idx][feats])
    cal, info = build_top_shrink(oof, y, fold)
    pooled_ll = log_loss(y, np.clip(cal.predict(oof), 1e-6, 1 - 1e-6))
    return cal, {"oof_logloss": float(pooled_ll), **info}


# ---------------------------------------------------------------------------
# Tuning (fold-1 internal split only)
# ---------------------------------------------------------------------------
def tune_hybrid(df: pd.DataFrame, feats: list[str]) -> dict:
    tr = df[df["official_date"] <= TUNE_TRAIN_END]
    va = df[(df["official_date"] > TUNE_TRAIN_END)
            & (df["official_date"] <= TUNE_VAL_END)]
    rng = np.random.RandomState(config.RANDOM_SEED)
    configs = [GRID[i] for i in rng.permutation(len(GRID))[:12]]
    dtr = lgb.Dataset(tr[feats], label=tr["hr_binary"].astype(float),
                      init_score=tr["base_margin"].to_numpy())
    results = []
    for i, cfg in enumerate(configs):
        dva = lgb.Dataset(va[feats], label=va["hr_binary"].astype(float),
                          init_score=va["base_margin"].to_numpy(),
                          reference=dtr)
        m = lgb.train({**BASE_PARAMS, **cfg}, dtr, MAX_ROUNDS,
                      valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOP,
                                                    verbose=False)])
        ll = float(m.best_score["valid_0"]["cross_entropy"])
        results.append({"cfg": cfg, "val_logloss": ll,
                        "best_iter": int(m.best_iteration)})
        log.info("tune %d/12: ll %.5f iter %d %s", i + 1, ll,
                 m.best_iteration, cfg)
    best = min(results, key=lambda r: r["val_logloss"])
    log.info("FROZEN hybrid config: %s (ll %.5f, iter %d, %d tune rows)",
             best["cfg"], best["val_logloss"], best["best_iter"], len(tr))
    return {"selected": best, "all": results, "n_tune_rows": len(tr),
            "n_val_rows": len(va)}


def indep_ref_iter(slate23: pd.DataFrame, prod_feats: list[str],
                   prod_params: dict) -> dict:
    """Amendment 5B-2: the independent baseline's reference iteration,
    from the SAME internal fold-1 temporal split (early stop on val
    hr_binary, production config)."""
    tr = slate23[slate23["official_date"] <= TUNE_TRAIN_END]
    va = slate23[(slate23["official_date"] > TUNE_TRAIN_END)
                 & (slate23["official_date"] <= TUNE_VAL_END)]
    dtr = lgb.Dataset(tr[prod_feats], label=tr["hr_binary"].astype(float))
    dva = lgb.Dataset(va[prod_feats], label=va["hr_binary"].astype(float),
                      reference=dtr)
    m = lgb.train({**BASE_PARAMS, **prod_params}, dtr, MAX_ROUNDS,
                  valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    ll = float(m.best_score["valid_0"]["cross_entropy"])
    log.info("indep reference: iter %d @ %d rows (val ll %.5f)",
             m.best_iteration, len(tr), ll)
    return {"best_iter": int(m.best_iteration), "n_rows": len(tr),
            "val_logloss": ll}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ece, ece_top = _ece_report(y, pc)
    return {"logloss": float(log_loss(y, pc)),
            "brier": float(np.mean((pc - y) ** 2)),
            "auc": float(roc_auc_score(y, pc)),
            "ece_top_decile": float(ece_top)}


def _day_sums(dates: np.ndarray, ll_a: np.ndarray,
              ll_b: np.ndarray) -> pd.DataFrame:
    """Per-day paired sums of (ll_a - ll_b) and row counts."""
    return (pd.DataFrame({"date": dates, "d": ll_a - ll_b, "n": 1.0})
            .groupby("date").sum().reset_index())


def _boot_ci(day_sums: pd.DataFrame,
             n_boot: int = N_BOOT) -> tuple[float, float, float]:
    d = day_sums["d"].to_numpy(float)
    n = day_sums["n"].to_numpy(float)
    est = float(d.sum() / n.sum())
    if len(d) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    stats = d[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1e-9)
    return est, float(np.quantile(stats, 0.025)), \
        float(np.quantile(stats, 0.975))


def _row_ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(pc) + (1 - y) * np.log(1 - pc))


# ---------------------------------------------------------------------------
# Rolling-origin evaluation
# ---------------------------------------------------------------------------
def evaluate() -> dict:
    df, prod_feats = load_dataset()
    feats = hybrid_features(prod_feats)
    prod_params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]

    tuning = tune_hybrid(df, feats)
    cfg = tuning["selected"]["cfg"]
    ref_iter, ref_rows = tuning["selected"]["best_iter"], tuning["n_tune_rows"]

    slate_full = load_slate_window("2025-12-31")
    slate23 = slate_full[slate_full["official_date"] <= TUNE_VAL_END]
    indep_ref = indep_ref_iter(slate23, prod_feats, prod_params)

    def hybrid_rounds(n): return max(1, round(ref_iter * n / ref_rows))
    def indep_rounds(n): return max(1, round(
        indep_ref["best_iter"] * n / indep_ref["n_rows"]))

    folds_out = {}
    pooled = {b: {c: [] for c in CUTOFFS}
              for b in ("market", "indep")}
    for name, tr_end, te_start, te_end in FOLDS:
        tr = df[df["official_date"] <= tr_end]
        te = df[(df["official_date"] >= te_start)
                & (df["official_date"] <= te_end)].copy()
        log.info("%s: %d train rows / %d test rows", name, len(tr), len(te))

        # hybrid: final fit + cross-fit calibration on its train era
        m_h = fit_residual(tr, feats, cfg, hybrid_rounds(len(tr)))
        cal_h, cal_h_info = crossfit_calibrator(
            tr, feats, cfg, lambda n: hybrid_rounds(n), residual=True)
        te["p_hybrid"] = cal_h.predict(predict_residual(m_h, te, feats))

        # baseline (i): calibrated market, isotonic per cutoff on train era
        for c in CUTOFFS:
            trc = tr[tr["cutoff"] == c]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0,
                                     y_max=1.0)
            iso.fit(trc["implied_prob"], trc["hr_binary"].astype(float))
            mask = te["cutoff"] == c
            te.loc[mask, "p_market"] = iso.predict(
                te.loc[mask, "implied_prob"])

        # baseline (ii): independent production-config model on ALL slate
        # rows of the train window (market-blind)
        str_ = slate_full[slate_full["official_date"] <= tr_end]
        d_i = lgb.Dataset(str_[prod_feats],
                          label=str_["hr_binary"].astype(float))
        m_i = lgb.train({**BASE_PARAMS, **prod_params}, d_i,
                        indep_rounds(len(str_)))
        cal_i, cal_i_info = crossfit_calibrator(
            str_, prod_feats, prod_params,
            lambda n: indep_rounds(n), residual=False)
        te["p_indep"] = cal_i.predict(m_i.predict(te[prod_feats]))

        y_all = te["hr_binary"].astype(float).to_numpy()
        fold_res = {"n_train": len(tr), "n_test": len(te),
                    "n_train_indep": len(str_),
                    "rounds_hybrid": hybrid_rounds(len(tr)),
                    "rounds_indep": indep_rounds(len(str_)),
                    "cal_hybrid": cal_h_info, "cal_indep": cal_i_info,
                    "cutoffs": {}}
        for c in CUTOFFS:
            sub = te[te["cutoff"] == c]
            y = sub["hr_binary"].astype(float).to_numpy()
            dts = sub["official_date"].to_numpy()
            res = {"n": len(sub),
                   "hybrid": _metrics(y, sub["p_hybrid"].to_numpy()),
                   "market": _metrics(y, sub["p_market"].to_numpy()),
                   "indep": _metrics(y, sub["p_indep"].to_numpy()),
                   "raw_consensus_logloss": float(log_loss(
                       y, np.clip(sub["implied_prob"], 1e-6, 1 - 1e-6)))}
            ll_h = _row_ll(y, sub["p_hybrid"].to_numpy())
            for b in ("market", "indep"):
                ll_b = _row_ll(y, sub[f"p_{b}"].to_numpy())
                ds = _day_sums(dts, ll_h, ll_b)
                est, lo, hi = _boot_ci(ds)
                res[f"d_ll_{b}"] = {"est": est, "lo": lo, "hi": hi}
                # Brier delta CI as pre-registered
                db = _day_sums(dts,
                               (sub["p_hybrid"].to_numpy() - y) ** 2,
                               (sub[f"p_{b}"].to_numpy() - y) ** 2)
                eb, lb, hb = _boot_ci(db)
                res[f"d_brier_{b}"] = {"est": eb, "lo": lb, "hi": hb}
                pooled[b][c].append(ds)
            fold_res["cutoffs"][c] = res
        folds_out[name] = fold_res

    # pooled-across-folds CIs + the mechanical gate
    gate = {"per_cutoff": {}, "pass": True}
    for c in CUTOFFS:
        wins = {b: sum(
            folds_out[f]["cutoffs"][c]["hybrid"]["logloss"]
            < folds_out[f]["cutoffs"][c][b]["logloss"]
            for f, *_ in FOLDS) for b in ("market", "indep")}
        pooled_ci = {}
        for b in ("market", "indep"):
            ds = pd.concat(pooled[b][c], ignore_index=True)
            est, lo, hi = _boot_ci(ds)
            pooled_ci[b] = {"est": est, "lo": lo, "hi": hi,
                            "excludes_zero_in_favor": bool(hi < 0)}
        ok = all(wins[b] >= 2 for b in wins) and \
            all(pooled_ci[b]["excludes_zero_in_favor"] for b in pooled_ci)
        gate["per_cutoff"][c] = {"fold_wins": wins, "pooled": pooled_ci,
                                 "pass": bool(ok)}
        gate["pass"] = gate["pass"] and ok

    out = {"tuning": tuning, "indep_ref": indep_ref, "frozen_config": cfg,
           "folds": folds_out, "gate": gate,
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    REPORT_JSON.write_text(json.dumps(out, indent=1))
    _write_report(out)
    log.info("GATE: %s", "PASS" if gate["pass"] else "FAIL")
    return out


def _write_report(out: dict) -> None:
    L = ["# Hybrid (market-residual) rolling-origin evaluation — Phase 5B",
         "",
         f"_Generated {out['generated_at']}. Pre-registered design +"
         " amendments: OVERNIGHT_REPORT.md Phase 5B Stages 1-3._",
         "",
         f"Frozen config (tuned inside fold 1 only): "
         f"`{out['frozen_config']}`, best_iter "
         f"{out['tuning']['selected']['best_iter']} @ "
         f"{out['tuning']['n_tune_rows']} rows "
         f"(val ll {out['tuning']['selected']['val_logloss']:.5f}); "
         f"indep reference iter {out['indep_ref']['best_iter']} @ "
         f"{out['indep_ref']['n_rows']} rows (Amendment 5B-2).",
         ""]
    for fname, fr in out["folds"].items():
        L += [f"## {fname} — {fr['n_train']} hybrid train rows "
              f"({fr['rounds_hybrid']} rounds), {fr['n_train_indep']} "
              f"indep train rows ({fr['rounds_indep']} rounds), "
              f"{fr['n_test']} test rows", ""]
        for c, res in fr["cutoffs"].items():
            L += [f"### {c} (n={res['n']})", "",
                  "| model | log loss | Brier | AUC | top-dec ECE |",
                  "|---|---|---|---|---|"]
            for b in ("hybrid", "market", "indep"):
                m = res[b]
                L.append(f"| {b} | {m['logloss']:.5f} | {m['brier']:.5f} "
                         f"| {m['auc']:.4f} | {m['ece_top_decile']:.5f} |")
            L += ["",
                  f"raw (uncalibrated) consensus log loss: "
                  f"{res['raw_consensus_logloss']:.5f}", ""]
            for b in ("market", "indep"):
                d = res[f"d_ll_{b}"]
                db = res[f"d_brier_{b}"]
                L.append(f"- Δ log loss hybrid−{b}: **{d['est']:+.5f}** "
                         f"[{d['lo']:+.5f}, {d['hi']:+.5f}]; Δ Brier "
                         f"{db['est']:+.5f} [{db['lo']:+.5f}, "
                         f"{db['hi']:+.5f}] (day-block bootstrap 95% CI)")
            L.append("")
    L += ["## Deployment gate (mechanical, pre-registered)", ""]
    g = out["gate"]
    for c, gc in g["per_cutoff"].items():
        L.append(f"### {c}")
        L.append(f"- fold wins (of 3, on log loss): vs market "
                 f"{gc['fold_wins']['market']}, vs indep "
                 f"{gc['fold_wins']['indep']} (need >= 2 vs BOTH)")
        for b, p in gc["pooled"].items():
            L.append(f"- pooled Δll vs {b}: {p['est']:+.5f} "
                     f"[{p['lo']:+.5f}, {p['hi']:+.5f}] — "
                     + ("excludes 0 in hybrid's favor"
                        if p["excludes_zero_in_favor"] else
                        "does NOT exclude 0 in hybrid's favor"))
        L.append(f"- cutoff verdict: {'PASS' if gc['pass'] else 'FAIL'}")
        L.append("")
    L += [f"## GATE VERDICT: **{'PASS' if g['pass'] else 'FAIL'}**", "",
          "_Gate: beat BOTH baselines on log loss in >= 2 of 3 folds at "
          "each cutoff, with the pooled-across-folds day-block 95% CI "
          "excluding zero against each baseline at each cutoff. "
          "Deployment (shadow + display only) proceeds only on PASS; "
          "no promotion of anything in this phase._", ""]
    REPORT_MD.write_text("\n".join(L))
    log.info("report -> %s", REPORT_MD)


# ---------------------------------------------------------------------------
# Serving (gate-conditional; shadow + display only — never a promotion)
# ---------------------------------------------------------------------------
# Snapshot rules (documented in meta and enforced in hybrid_predict):
# - live file present (today's collector run) -> that latest snapshot;
#   is_closing per row = 1 iff snapshot age <= CLOSING_AGE_MIN minutes
#   before first pitch (a morning collector run scores as morning-class,
#   a near-game run as closing-class);
# - else the historical archive: prefer closing else morning per
#   (game, batter); is_closing from the snapshot's own label;
# - movement prior = latest strictly-earlier snapshot class available
#   (open capture < morning < closing), exactly as in training;
# - p_indep at serving = the live production prediction p_hr (the
#   OOF-vs-live regime documented in hybrid_data.py);
# - no snapshot joined -> p_hybrid NaN (rendered "—", off Board 5).
CLOSING_AGE_MIN = 90.0


def train_serving() -> dict:
    """Train the serving hybrid on ALL qualifying rows through DATA_END
    with the frozen config; production calibration recipe; persist to
    data/models/hybrid/. Refuses to run unless the pre-registered gate
    passed."""
    ev = json.loads(REPORT_JSON.read_text())
    assert ev["gate"]["pass"], \
        "deployment gate did not PASS — refusing to train serving hybrid"
    df, prod_feats = load_dataset()
    feats = hybrid_features(prod_feats)
    cfg = ev["frozen_config"]
    ref_iter = ev["tuning"]["selected"]["best_iter"]
    ref_rows = ev["tuning"]["n_tune_rows"]

    def rounds_for(n): return max(1, round(ref_iter * n / ref_rows))

    cal, cal_info = crossfit_calibrator(df, feats, cfg, rounds_for,
                                        residual=True)
    rounds = rounds_for(len(df))
    m = fit_residual(df, feats, cfg, rounds)
    HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    m.save_model(str(HYBRID_DIR / "model.txt"))
    with open(HYBRID_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(cal, f)
    (HYBRID_DIR / "features.json").write_text(json.dumps(feats))
    cfg_hash = hashlib.sha256(json.dumps(
        {"cfg": cfg, "features": feats, "init_score": "base_margin"},
        sort_keys=True).encode()).hexdigest()[:12]
    meta = {
        "role": ("market-hybrid SHADOW + Board 5 display only — "
                 "pre-registered Phase 5B rule: no promotion, ever, in "
                 "this phase; excluded from market-edge tables, drift "
                 "grading, and sleeper/radar logic by definition"),
        "params": cfg, "num_rounds": rounds, "n_rows": len(df),
        "config_hash": cfg_hash,
        "data_start": "2023-05-03", "data_end": "2026-07-31",
        "init_score": "base_margin = logit(devigged consensus at the "
                      "row's snapshot); predictions = sigmoid(base_margin"
                      " + booster margin), then calibrator",
        "scaled_from": {"best_iter": ref_iter, "rows": ref_rows,
                        "source": "fold-1 internal tuning split"},
        "calibration": ("production recipe: 5-fold temporal-block OOF "
                        "isotonic + top-shrink auto-g"),
        "cal_info": cal_info,
        "snapshot_rules": {
            "live": f"latest live snapshot; is_closing = snapshot age "
                    f"<= {CLOSING_AGE_MIN:.0f} min before first pitch",
            "archive": "closing preferred, else morning, per (game, "
                       "batter); is_closing from the snapshot label",
            "movement_prior": "latest strictly-earlier snapshot class "
                              "(open < morning < closing)",
            "p_indep_serving": "live production p_hr (train-time column "
                               "is the stored temporal-block OOF)",
            "no_snapshot": "p_hybrid NaN, shown as '—', off Board 5"},
        "gate_evidence": "data/reports/hybrid_eval.md",
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (HYBRID_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("serving hybrid saved to %s (%d rows, %d rounds, cal g %.2f)",
             HYBRID_DIR, len(df), rounds, cal_info["g"])
    return meta


def _hybrid_market_join(date: str, games: pd.DataFrame) -> pd.DataFrame:
    """Market frame for serving: (game_pk, batter) + implied_prob + the
    mq_* block, from the latest stored snapshot matching the run (live
    file if present, else archive closing-else-morning). Empty frame
    when nothing joins."""
    from hrmodel.market.daily_collect import live_path, open_path
    from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH
    from hrmodel.market.ingest_odds import ODDS_DIR

    fp = (games.set_index("game_pk")["ts"]
          if "ts" in games.columns else None)

    imp = None
    if live_path(date).exists():
        imp = pd.read_parquet(live_path(date))
        imp["snapshot"] = "live"
    elif IMPLIED_PATH.exists():
        arch = pd.read_parquet(IMPLIED_PATH)
        arch = arch[arch["official_date"] == date]
        if not arch.empty:
            arch = (arch.sort_values("snapshot")   # closing < morning
                    .drop_duplicates(["game_pk", "batter_id"],
                                     keep="first"))
            imp = arch
    if imp is None or imp.empty:
        return pd.DataFrame()

    for c in ("book_disp", "best_p_devig", "devig_fallback", "n_books",
              "n_books_no"):
        if c not in imp.columns:
            imp[c] = np.nan
    out = imp.rename(columns={"batter_id": "batter"})[
        ["game_pk", "batter", "snapshot", "implied_prob", "n_books",
         "book_disp", "best_p_devig", "devig_fallback", "n_books_no"]
        + (["pulled_at"] if "pulled_at" in imp.columns else [])].copy()
    out = out.rename(columns={"n_books": "mq_n_books",
                              "book_disp": "mq_book_disp",
                              "devig_fallback": "mq_devig_fallback"})
    out["mq_best_vs_consensus"] = out["best_p_devig"] - out["implied_prob"]

    # snapshot timestamp: live pull time, else the raw archive's
    # per-(game, snapshot) request timestamp
    if "pulled_at" in out.columns:
        out["snap_ts"] = pd.to_datetime(out["pulled_at"], utc=True)
    else:
        raw_p = ODDS_DIR / f"date={date}.parquet"
        if raw_p.exists():
            t = (pd.read_parquet(raw_p,
                                 columns=["game_pk", "snapshot",
                                          "snapshot_ts"])
                 .drop_duplicates(["game_pk", "snapshot"]))
            t["snap_ts"] = pd.to_datetime(t["snapshot_ts"], utc=True)
            out = out.merge(t[["game_pk", "snapshot", "snap_ts"]],
                            on=["game_pk", "snapshot"], how="left")
        else:
            out["snap_ts"] = pd.NaT
    if fp is not None:
        out["mq_snapshot_age_min"] = (
            (out["game_pk"].map(fp) - out["snap_ts"])
            .dt.total_seconds() / 60.0)
    else:
        out["mq_snapshot_age_min"] = np.nan
    out["is_closing"] = np.where(
        out["snapshot"] == "closing", 1,
        np.where(out["snapshot"] == "morning", 0,
                 (out["mq_snapshot_age_min"] <= CLOSING_AGE_MIN)
                 .astype(int)))

    # movement prior: open capture, then archive morning where the row's
    # class is closing (training's earliest-earlier-class rule)
    prior = pd.Series(np.nan, index=out.index)
    if open_path(date).exists():
        op = (pd.read_parquet(open_path(date),
                              columns=["game_pk", "batter_id",
                                       "implied_prob"])
              .drop_duplicates(["game_pk", "batter_id"])
              .rename(columns={"batter_id": "batter",
                               "implied_prob": "open_prob"}))
        prior = out.merge(op, on=["game_pk", "batter"],
                          how="left")["open_prob"]
    if IMPLIED_PATH.exists():
        arch = pd.read_parquet(IMPLIED_PATH,
                               columns=["game_pk", "batter_id", "snapshot",
                                        "implied_prob", "official_date"])
        am = arch[(arch["official_date"] == date)
                  & (arch["snapshot"] == "morning")]
        if not am.empty:
            am = (am.drop_duplicates(["game_pk", "batter_id"])
                  .rename(columns={"batter_id": "batter",
                                   "implied_prob": "am_prob"}))
            amj = out.merge(am[["game_pk", "batter", "am_prob"]],
                            on=["game_pk", "batter"], how="left")["am_prob"]
            prior = prior.where(~((out["is_closing"] == 1)
                                  & amj.notna()), amj)
    out["mq_has_prior"] = prior.notna().astype(int)
    out["mq_move_from_prior"] = out["implied_prob"] - prior
    return out.drop(columns=["best_p_devig", "snap_ts", "snapshot"]
                    + (["pulled_at"] if "pulled_at" in out.columns
                       else []))


def hybrid_predict(feats_df: pd.DataFrame, date: str,
                   games: pd.DataFrame) -> tuple[np.ndarray, int]:
    """(p_hybrid array aligned to feats_df, n rows with a joined
    snapshot). feats_df must already carry p_hr (the serving p_indep)
    and the production features. NaN where no snapshot joins."""
    m = lgb.Booster(model_file=str(HYBRID_DIR / "model.txt"))
    with open(HYBRID_DIR / "calibrator.pkl", "rb") as f:
        cal = pickle.load(f)
    feats = json.loads((HYBRID_DIR / "features.json").read_text())

    mk = _hybrid_market_join(date, games)
    out = np.full(len(feats_df), np.nan)
    if mk.empty:
        return out, 0
    df = feats_df.merge(mk, on=["game_pk", "batter"], how="left",
                        suffixes=("", "_hyb"))
    assert len(df) == len(feats_df), "hybrid market join changed row count"
    # Phase 5C Stage C0: quarantined quotes (single-book, no No side,
    # extreme divergence from the serving p_indep) must not feed
    # base_margin — treat them as no-snapshot rows (p_hybrid = NaN)
    from hrmodel.market.devig import quarantine_mask
    q = quarantine_mask(df["implied_prob"], df["p_hr"], df["mq_n_books"],
                        pd.to_numeric(df["n_books_no"],
                                      errors="coerce").fillna(0) > 0)
    if q.any():
        log.warning("hybrid join: %d quarantined market row(s) excluded",
                    int(q.sum()))
        df.loc[q, "implied_prob"] = np.nan
    ok = df["implied_prob"].notna().to_numpy()
    if ok.sum() == 0:
        return out, 0
    sub = df.loc[ok].copy()
    sub["base_margin"] = np.log(
        np.clip(sub["implied_prob"], 1e-5, 1 - 1e-5)
        / (1 - np.clip(sub["implied_prob"], 1e-5, 1 - 1e-5)))
    sub["p_indep_oof"] = sub["p_hr"]     # serving regime (meta note)
    for c in feats:
        if c not in sub.columns:
            sub[c] = np.nan
    out[ok] = cal.predict(predict_residual(m, sub, feats))
    return out, int(ok.sum())


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        train_serving()
    else:
        evaluate()
