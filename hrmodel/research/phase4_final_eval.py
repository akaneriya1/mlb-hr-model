"""Phase 4 Part 1 — the ONE Track 1 frozen-test pass (authorized
2026-08-05; rule recorded verbatim in OVERNIGHT_REPORT.md).

Candidate: base+T+G+P2 (502 features), seed-42, train <= 2022,
calibrated by the standard procedure — full-val isotonic + top-shrink
with g selected by POOLED top-decile ECE over 5-fold contiguous
date-block cross-fit within 2023 val (the Phase 2 ship recipe), fit on
the candidate's OWN val predictions. Reference: production configuration
exactly as Stage 9 scored it (ablation_alpha1 + its val calibrator);
reproduction asserted against 0.34729 before anything else.

ONE pass over frozen test 2024-2025: full Stage-9 metrics for both,
paired date-blocked bootstrap (10k, seed 42) on d = candidate - prod
for log loss, Brier, AUC, top-decile ECE, Q5 overshoot (market join),
and the thin-history slice (< 200 career MLB BBE) log loss.

Pre-registered promotion rule, mechanical:
PROMOTE iff  d test log loss 95% CI excludes zero in the candidate's
favor  AND  d top-decile ECE <= +0.003  AND  d Q5 overshoot <= +0.003.

Refuses to rerun once the report exists (no test iteration).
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
from hrmodel.build.phase4_track1 import (
    FEATURE_COLS as T1_COLS,
    track1_path,
)
from hrmodel.build.phase4_track2 import track2_path
from hrmodel.build.slate import slate_path
from hrmodel.research.ablation import EARLY_STOP, MAX_ROUNDS, MODEL_DIR
from hrmodel.research.ablation import _logit as mkt_logit
from hrmodel.research.ablation import _val_market, q5_overshoot
from hrmodel.research.decision_bootstrap import _prep_auc, weighted_auc
from hrmodel.model.evaluate import _metrics, ece, topk_daily
from hrmodel.research.final_eval import top_decile_gap
from hrmodel.research.phase2_final_eval import _weighted_top_gap
from hrmodel.research.phase2_study import (
    G_GRID,
    N_CAL_FOLDS,
    _fit_iso,
    _logit,
    _shrink_top,
)
from hrmodel.model.production import _ece_report
from hrmodel.model.train import BASE_PARAMS, load_model

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_MD = config.REPORTS_DIR / "phase4_final_eval.md"
REPORT_JSON = config.REPORTS_DIR / "phase4_final_eval.json"
CAND_DIR = config.MODELS_DIR / "research" / "phase4_track1_candidate"

N_BOOT = 10_000
SEED = config.RANDOM_SEED
CAL_SEED = 42
REPORTED_PROD_LL = 0.34729
ECE_SLACK = 0.003
Q5_SLACK = 0.003
THIN_BBE = 200.0


def _load(seasons) -> pd.DataFrame:
    frames = []
    for s in seasons:
        if not slate_path(s).exists():
            continue
        df = pd.read_parquet(slate_path(s))
        side = pd.read_parquet(track1_path(s))
        n0 = len(df)
        df = df.merge(side, on=["batter", "game_pk"], how="left",
                      validate="one_to_one")
        assert len(df) == n0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_candidate() -> tuple[lgb.Booster, dict, list[str]]:
    """Seed-42 fit + standard calibrator; persisted with meta."""
    base = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "features.json").read_text())
    params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]
    feats = base + T1_COLS
    df = _load(range(config.SLATE_FIRST_SEASON, config.VAL_SEASON + 1))
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    p = {**BASE_PARAMS, **params, "seed": CAL_SEED, "bagging_seed": CAL_SEED,
         "feature_fraction_seed": CAL_SEED, "data_random_seed": CAL_SEED}
    dtr = lgb.Dataset(tr[feats], label=y_tr)
    dva = lgb.Dataset(va[feats], label=y_va, reference=dtr)
    m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    raw = m.predict(va[feats], num_iteration=m.best_iteration)
    log.info("candidate: best_iter %d, raw val ll %.5f", m.best_iteration,
             float(-(y_va * np.log(np.clip(raw, 1e-6, 1))
                     + (1 - y_va) * np.log(np.clip(1 - raw, 1e-6, 1))).mean()))

    # standard calibrator: full-val isotonic + pooled-g top shrink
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
    meta = {"config": "base+T+G+P2", "seed": CAL_SEED,
            "best_iter": int(m.best_iteration), "n_features": len(feats),
            "train_end_season": config.TRAIN_END_SEASON,
            "g_ship": g_ship, "g_curve_pooled_eceT": g_curve,
            "thresh": thresh, "z90": z90}
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    m.save_model(str(CAND_DIR / "model.txt"),
                 num_iteration=m.best_iteration)
    with open(CAND_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(art, f)
    (CAND_DIR / "features.json").write_text(json.dumps(feats))
    (CAND_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("g curve %s -> g_ship %.2f",
             {k: round(v, 5) for k, v in g_curve.items()}, g_ship)
    return m, art, feats


def evaluate(force: bool = False) -> dict:
    if REPORT_MD.exists() and not force:
        raise RuntimeError(
            f"{REPORT_MD} exists — the single Phase 4 Track 1 test pass "
            "already ran. Refusing to rerun.")

    model, art, feats = build_candidate()

    te = _load(config.TEST_SEASONS)
    # thin-history flag from the track2 side-tables (career MLB BBE as-of)
    thin_parts = []
    for s in config.TEST_SEASONS:
        thin_parts.append(pd.read_parquet(
            track2_path(s), columns=["batter", "game_pk", "a3_mlb_bbe_n"]))
    te = te.merge(pd.concat(thin_parts, ignore_index=True),
                  on=["batter", "game_pk"], how="left",
                  validate="one_to_one")
    y = te["hr_binary"].to_numpy(float)
    dates = te["official_date"].to_numpy()
    thin = (te["a3_mlb_bbe_n"] < THIN_BBE).to_numpy()
    log.info("frozen test: %d rows (%d thin-history), HR rate %.4f",
             len(te), int(thin.sum()), y.mean())

    # production reference, reproduction asserted
    pm, pi, pf, _ = load_model("ablation_alpha1")
    p_prod = np.clip(pi.predict(pm.predict(te[pf])), 1e-6, 1 - 1e-6)
    ll_prod = float(-(y * np.log(p_prod)
                      + (1 - y) * np.log(1 - p_prod)).mean())
    assert abs(ll_prod - REPORTED_PROD_LL) < 5e-5, "production not reproduced"
    log.info("production reproduced: ll %.5f", ll_prod)

    # candidate, scored once
    raw_te = model.predict(te[feats])
    p_cand = np.clip(_shrink_top(art["iso"].predict(raw_te), raw_te,
                                 art["thresh"], art["z90"], art["g"]),
                     1e-6, 1 - 1e-6)

    configs = {"candidate_TGP2": p_cand, "production_ref": p_prod}
    close = _val_market()
    res = {}
    for name, p in configs.items():
        te["_p"] = p
        r = _metrics(y, p)
        r["ece"] = ece(y, p)
        r["top_decile_gap"] = top_decile_gap(y, p)
        r["top_decile_ece"] = abs(r["top_decile_gap"])
        r.update(topk_daily(te, "_p"))
        r["q5_overshoot"], r["n_market_join"] = q5_overshoot(te, p, close)
        r["thin_logloss"] = float(-(y[thin] * np.log(p[thin])
                                    + (1 - y[thin])
                                    * np.log(1 - p[thin])).mean())
        r["thin_gap"] = float(p[thin].mean() - y[thin].mean())
        res[name] = r
    te = te.drop(columns=["_p"])

    # --- paired date-blocked bootstrap on d = cand - prod ------------------
    udates, date_idx = np.unique(dates, return_inverse=True)
    D = len(udates)
    n_per_date = np.bincount(date_idx, minlength=D).astype(float)
    n_thin_date = np.bincount(date_idx, weights=thin.astype(float),
                              minlength=D)
    per_date, tops, q5s, aucprep = {}, {}, {}, {}
    jc = te.reset_index(drop=True)
    jc["_row"] = np.arange(len(jc))
    jc = jc[["_row", "game_pk", "batter", "hr_binary",
             "official_date"]].merge(
        close, on=["game_pk", "batter"], how="inner").dropna(
        subset=["implied_prob"])
    rows = jc["_row"].to_numpy()
    yc = jc["hr_binary"].to_numpy(float)
    jdate_idx = np.searchsorted(udates, jc["official_date"].to_numpy())
    for name, p in (("cand", p_cand), ("prod", p_prod)):
        llr = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        per_date[name] = {
            "ll": np.bincount(date_idx, weights=llr, minlength=D),
            "br": np.bincount(date_idx, weights=(p - y) ** 2, minlength=D),
            "ll_thin": np.bincount(date_idx, weights=llr * thin,
                                   minlength=D)}
        o = np.argsort(-p, kind="mergesort")
        tops[name] = (p[o], y[o], date_idx[o])
        pj = p[rows]
        div = mkt_logit(pj) - mkt_logit(jc["implied_prob"].to_numpy())
        oq = np.argsort(-div, kind="mergesort")
        q5s[name] = (pj[oq], yc[oq], jdate_idx[oq])
        aucprep[name] = (p, _prep_auc(p))

    rng = np.random.RandomState(SEED)
    metrics_b = ("logloss", "brier", "auc", "ece_top", "q5_overshoot",
                 "thin_logloss")
    deltas = {m: np.empty(N_BOOT) for m in metrics_b}
    for b in range(N_BOOT):
        mult = np.bincount(rng.randint(0, D, size=D),
                           minlength=D).astype(float)
        n_tot = float(mult @ n_per_date)
        n_thin_tot = float(mult @ n_thin_date)
        w = mult[date_idx]
        v = {}
        for name in ("cand", "prod"):
            s = per_date[name]
            ps, ys, di = tops[name]
            conf, acc = _weighted_top_gap(ps, ys, mult[di], 0.10)
            pq, yq, dq = q5s[name]
            confq, accq = _weighted_top_gap(pq, yq, mult[dq], 0.20)
            _, (order, gid) = aucprep[name]
            v[name] = {
                "logloss": float(mult @ s["ll"]) / n_tot,
                "brier": float(mult @ s["br"]) / n_tot,
                "auc": weighted_auc(y, order, gid, w),
                "ece_top": abs(conf - acc),
                "q5_overshoot": confq - accq,
                "thin_logloss": float(mult @ s["ll_thin"]) / max(
                    n_thin_tot, 1.0)}
        for m in metrics_b:
            deltas[m][b] = v["cand"][m] - v["prod"][m]
        if (b + 1) % 2000 == 0:
            log.info("bootstrap %d/%d", b + 1, N_BOOT)
    boot = {}
    for m, d in deltas.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        boot[m] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)]}
        log.info("delta (cand-prod) %s: %+.5f [%+.5f, %+.5f]",
                 m, d.mean(), lo, hi)

    # --- mechanical promotion rule ----------------------------------------
    d_ece = (res["candidate_TGP2"]["top_decile_ece"]
             - res["production_ref"]["top_decile_ece"])
    d_q5 = (res["candidate_TGP2"]["q5_overshoot"]
            - res["production_ref"]["q5_overshoot"])
    gates = {
        "logloss_ci_excludes_zero": {
            "ci95": boot["logloss"]["ci95"],
            "pass": bool(boot["logloss"]["ci95"][1] < 0.0)},
        "ece_top_slack": {"delta": d_ece, "gate": ECE_SLACK,
                          "pass": bool(d_ece <= ECE_SLACK)},
        "q5_slack": {"delta": d_q5, "gate": Q5_SLACK,
                     "pass": bool(d_q5 <= Q5_SLACK)}}
    promote = all(g["pass"] for g in gates.values())
    decision = "PROMOTE" if promote else "DO NOT PROMOTE"
    log.info("DECISION (mechanical): %s", decision)

    summary = {"n_test_rows": int(len(te)), "n_dates": int(D),
               "n_thin_rows": int(thin.sum()),
               "candidate_meta": json.loads(
                   (CAND_DIR / "meta.json").read_text()),
               "metrics": res,
               "bootstrap_cand_minus_prod": boot,
               "gates": gates, "decision": decision}
    _write(summary)
    return summary


def _write(s: dict) -> None:
    r = s["metrics"]
    lines = [
        "# Phase 4 final evaluation — ONE Track 1 frozen-test pass "
        "(2024-2025)",
        f"\nTest rows {s['n_test_rows']:,} over {s['n_dates']} dates; "
        f"thin-history slice {s['n_thin_rows']:,} rows. Candidate g_ship "
        f"{s['candidate_meta']['g_ship']:.2f}, best_iter "
        f"{s['candidate_meta']['best_iter']}.",
        "\n## Headline metrics\n",
        "| config | log loss | Brier | AUC | ECE | top-dec ECE | "
        "Q5 overshoot | thin ll | thin gap | top5 | top10 | top20 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in r.items():
        lines.append(
            f"| {name} | {m['log_loss']:.5f} | {m['brier']:.5f} | "
            f"{m['auc']:.4f} | {m['ece']:.5f} | {m['top_decile_ece']:.5f} | "
            f"{m['q5_overshoot']:+.4f} | {m['thin_logloss']:.5f} | "
            f"{m['thin_gap']:+.4f} | {m['top5_hit_rate']:.4f} | "
            f"{m['top10_hit_rate']:.4f} | {m['top20_hit_rate']:.4f} |")
    lines += [f"\n## Paired date-blocked bootstrap, cand - prod "
              f"({N_BOOT:,} resamples)\n",
              "| metric | mean delta | 95% CI |", "|---|---|---|"]
    for m, d in s["bootstrap_cand_minus_prod"].items():
        lines.append(f"| {m} | {d['mean']:+.5f} | [{d['ci95'][0]:+.5f}, "
                     f"{d['ci95'][1]:+.5f}] |")
    lines.append("\n## Promotion gates (mechanical, pre-registered)\n")
    for k, g in s["gates"].items():
        det = (f"CI {g['ci95']}" if "ci95" in g
               else f"delta {g['delta']:+.5f} (slack {g['gate']})")
        lines.append(f"- {k}: {det} -> **{'PASS' if g['pass'] else 'FAIL'}**")
    lines.append(f"\n## DECISION: **{s['decision']}**")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines))
    REPORT_JSON.write_text(json.dumps(s, indent=1, default=str))
    log.info("wrote %s", REPORT_MD)


@app.command()
def main(force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    evaluate(force=force)


if __name__ == "__main__":
    app()
