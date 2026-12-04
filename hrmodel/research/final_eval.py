"""Hard stop #2 — the ONE frozen-test pass for the Phase 1 candidate.

Loads the frozen 2024-2025 test slate + research side-tables, scores it
ONCE with the persisted candidate (ensemble logit-average or best
single, per ``candidate/meta.json``), applies the val-fit isotonic
calibrator, and reports:

- T1: test log loss vs production configuration's Stage 9 number
  (0.34729, the alpha=1.0 artifact this candidate must beat).
- T2: top-decile ECE and the Q5 overshoot (mean model p minus realized
  in the top divergence quintile vs de-vigged closing consensus;
  production's Stage-4 scorecard showed 0.167 vs 0.138 = +0.029).
- T3 (stretch): test AUC >= 0.6317 (the model+market blend AUC),
  market-blind.
- Full Stage-9-style metrics (log loss / Brier / AUC / ECE, top-K daily
  hit rates, slices) reusing evaluate.py's helpers.
- Market scorecard rerun (headline metrics, divergence quintiles
  closing+morning, flat-stake sim with bootstrap CIs) reusing
  clv_eval's machinery with the candidate's predictions.

NO promotion, NO retraining — output only. This module must be run
exactly once for the candidate; it refuses to overwrite an existing
report unless --force is passed (so an accidental rerun cannot quietly
become test iteration).
"""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.research.embed import embed_feats_path
from hrmodel.research.extras import extras_path
from hrmodel.build.slate import slate_path
from hrmodel.research.stuff import stuff_feats_path
from hrmodel.market.clv_eval import divergence_table, simulate
from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH
from hrmodel.research.ensemble import CAND_DIR, _logit
from hrmodel.model.evaluate import _metrics, baselines, ece, slices, topk_daily

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_MD = config.REPORTS_DIR / "final_eval_phase1.md"
REPORT_JSON = config.REPORTS_DIR / "final_eval_phase1.json"

# production reference numbers (Stage 9 + market step 4, from
# OVERNIGHT_REPORT.md — the alpha=1.0 configuration production serves)
PROD_TEST_LOGLOSS = 0.34729
PROD_TEST_AUC = 0.6326
BLEND_TEST_AUC = 0.6317          # T3 stretch target
PROD_Q5_MODEL = 0.167
PROD_Q5_REALIZED = 0.138
PROD_MKT_MODEL_LL = 0.35550      # joined-subset numbers from step 4
PROD_MKT_CLOSE_LL = 0.35793

KEY = ["batter", "game_pk"]


def load_frame(seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        df = pd.read_parquet(slate_path(s))
        for path_fn in (extras_path, stuff_feats_path, embed_feats_path):
            side = pd.read_parquet(path_fn(s))
            n0 = len(df)
            df = df.merge(side, on=KEY, how="left", validate="one_to_one")
            assert len(df) == n0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def candidate_predict(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(raw, calibrated) candidate predictions for a joined frame."""
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    meta = json.loads((CAND_DIR / "meta.json").read_text())
    feats = json.loads((CAND_DIR / "features.json").read_text())
    for c in feats:
        if c not in df.columns:
            df[c] = np.nan
    X = df[feats]

    m_lgb = lgb.Booster(model_file=str(CAND_DIR / "lgb.txt"))
    p_lgb = m_lgb.predict(X)
    if meta["winner"] == "ensemble" or meta["winner"] != "lgb":
        m_xgb = xgb.Booster()
        m_xgb.load_model(str(CAND_DIR / "xgb.json"))
        it = meta["best_iters"]["xgb"]
        p_xgb = m_xgb.predict(xgb.DMatrix(X, missing=np.nan),
                              iteration_range=(0, it + 1))
        m_cb = CatBoostClassifier()
        m_cb.load_model(str(CAND_DIR / "cb.cbm"))
        p_cb = m_cb.predict_proba(X)[:, 1]
    if meta["winner"] == "ensemble":
        raw = 1 / (1 + np.exp(-(_logit(p_lgb) + _logit(p_xgb)
                                + _logit(p_cb)) / 3))
    elif meta["winner"] == "lgb":
        raw = p_lgb
    elif meta["winner"] == "xgb":
        raw = p_xgb
    else:
        raw = p_cb
    with open(CAND_DIR / "calibrator.pkl", "rb") as f:
        iso = pickle.load(f)
    return raw, iso.predict(raw)


def top_decile_gap(y: np.ndarray, p: np.ndarray) -> float:
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    top = q == q.max()
    return float(p[top].mean() - y[top].mean())


def evaluate(force: bool = False) -> dict:
    if REPORT_MD.exists() and not force:
        raise RuntimeError(
            f"{REPORT_MD} exists — the single test pass already ran. "
            "Refusing to rerun (no test iteration); --force to override "
            "only with explicit authorization.")
    meta = json.loads((CAND_DIR / "meta.json").read_text())
    te = load_frame([s for s in config.TEST_SEASONS if slate_path(s).exists()])
    tr_va = load_frame([s for s in range(config.SLATE_FIRST_SEASON,
                                         config.VAL_SEASON + 1)
                        if slate_path(s).exists()])
    y = te["hr_binary"].to_numpy()
    log.info("frozen test: %d rows, HR rate %.4f (single pass)", len(te), y.mean())

    raw, cal = candidate_predict(te)
    te["p_hr"] = cal
    res = _metrics(y, cal)
    res["ece"] = ece(y, cal)
    res["top_decile_gap"] = top_decile_gap(y, cal)

    # Stage-9-style blocks
    base = baselines(tr_va, te)
    base_res = {name: _metrics(y, p) for name, p in base.items()}
    for name, p in base.items():
        te[f"pred_{name}"] = p
    topk_model = topk_daily(te, "p_hr")
    topk_c = topk_daily(te, "pred_c_hrpa_expected_pa")
    sl = slices(te, "p_hr")

    # market scorecard rerun with candidate predictions
    imp = pd.read_parquet(IMPLIED_PATH)
    wide = imp.pivot_table(
        index=["game_pk", "batter_id"], columns="snapshot",
        values=["implied_prob", "best_price", "best_price_implied", "n_books"],
        aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index().rename(columns={"batter_id": "batter"})
    tem = te.merge(wide, on=["game_pk", "batter"], how="left")
    tem["p_model"] = tem["p_hr"]
    j = tem.dropna(subset=["implied_prob_closing", "implied_prob_morning"]).copy()
    yj = j["hr_binary"].to_numpy()
    mkt = {
        "model": _metrics(yj, j["p_model"]),
        "morning_market": _metrics(yj, j["implied_prob_morning"]),
        "closing_market": _metrics(yj, j["implied_prob_closing"]),
        "blend_50_50": _metrics(yj, 0.5 * j["p_model"]
                                + 0.5 * j["implied_prob_closing"]),
    }
    div_close = divergence_table(j, "implied_prob_closing")
    div_morn = divergence_table(j, "implied_prob_morning")
    sim = simulate(j)
    q5row = div_close.iloc[-1]
    q5_overshoot = float(q5row["p_model"] - q5row["realized"])

    targets = {
        "T1_test_logloss": {"candidate": res["log_loss"],
                            "production": PROD_TEST_LOGLOSS,
                            "pass": bool(res["log_loss"] < PROD_TEST_LOGLOSS)},
        "T2_q5_overshoot": {"candidate": q5_overshoot,
                            "production": PROD_Q5_MODEL - PROD_Q5_REALIZED,
                            "pass": bool(q5_overshoot
                                         < PROD_Q5_MODEL - PROD_Q5_REALIZED)},
        "T2_top_decile_gap": {"candidate": res["top_decile_gap"]},
        "T3_test_auc": {"candidate": res["auc"], "target": BLEND_TEST_AUC,
                        "pass": bool(res["auc"] >= BLEND_TEST_AUC)},
    }
    summary = {
        "candidate_meta": meta, "n_test_rows": int(len(te)),
        "metrics": res, "targets": targets, "baselines": base_res,
        "topk_model": topk_model, "topk_baseline_c": topk_c,
        "market_metrics": mkt,
        "divergence_closing": div_close.to_dict("records"),
        "divergence_morning": div_morn.to_dict("records"),
        "simulation": sim.to_dict("records"),
        "coverage_joined": float(len(j) / len(te)),
    }
    _write(summary, sl)
    return summary


def _write(s: dict, sl: pd.DataFrame) -> None:
    t = s["targets"]
    m = s["metrics"]
    lines = [
        "# Phase 1 final evaluation — ONE frozen-test pass (2024-2025)",
        f"\nCandidate: {s['candidate_meta']['winner']} on feature set "
        f"'{s['candidate_meta']['feature_set']}' "
        f"({s['candidate_meta']['n_features']} features); trained <=2022, "
        "early-stopped + calibrated on 2023. Test scored ONCE.",
        f"\nTest rows: {s['n_test_rows']:,}",
        "\n## Targets\n",
        f"- **T1 (beat production test log loss)**: candidate "
        f"{t['T1_test_logloss']['candidate']:.5f} vs production "
        f"{t['T1_test_logloss']['production']:.5f} -> "
        f"**{'PASS' if t['T1_test_logloss']['pass'] else 'FAIL'}**",
        f"- **T2 (shrink Q5 overshoot)**: candidate "
        f"{t['T2_q5_overshoot']['candidate']:+.4f} vs production +0.029 -> "
        f"**{'PASS' if t['T2_q5_overshoot']['pass'] else 'FAIL'}**; "
        f"top-decile |conf-acc| {t['T2_top_decile_gap']['candidate']:+.4f}",
        f"- **T3 stretch (test AUC >= {t['T3_test_auc']['target']})**: "
        f"candidate {t['T3_test_auc']['candidate']:.4f} -> "
        f"**{'PASS' if t['T3_test_auc']['pass'] else 'FAIL'}**",
        "\n## Headline metrics\n",
        f"log loss {m['log_loss']:.5f} | Brier {m['brier']:.5f} | "
        f"AUC {m['auc']:.4f} | ECE {m['ece']:.5f}",
        "\n## Baselines\n",
        "| baseline | log loss | Brier | AUC |", "|---|---|---|---|",
    ]
    for name, r in s["baselines"].items():
        lines.append(f"| {name} | {r['log_loss']:.5f} | {r['brier']:.5f} | "
                     f"{r['auc']:.4f} |")
    lines += ["\n## Top-K daily hit rates\n",
              "| K | candidate | baseline (c) |", "|---|---|---|"]
    for k in (5, 10, 20):
        lines.append(f"| {k} | {s['topk_model'][f'top{k}_hit_rate']:.4f} | "
                     f"{s['topk_baseline_c'][f'top{k}_hit_rate']:.4f} |")
    lines += ["\n## Market scorecard (joined subset, "
              f"{s['coverage_joined']:.1%} of test)\n",
              "| predictor | log loss | Brier | AUC |", "|---|---|---|---|"]
    for name, r in s["market_metrics"].items():
        lines.append(f"| {name} | {r['log_loss']:.5f} | {r['brier']:.5f} | "
                     f"{r['auc']:.4f} |")
    lines += ["\n### Divergence quintiles vs closing\n",
              pd.DataFrame(s["divergence_closing"]).round(4).to_markdown(index=False),
              "\n### Divergence quintiles vs morning\n",
              pd.DataFrame(s["divergence_morning"]).round(4).to_markdown(index=False),
              "\n### Flat-stake simulation (bootstrap 95% CIs)\n",
              pd.DataFrame(s["simulation"]).round(4).to_markdown(index=False),
              "\n## Slices\n", sl.round(4).to_markdown(index=False),
              "\n**NO promotion, NO retraining — awaiting authorization.**"]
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
