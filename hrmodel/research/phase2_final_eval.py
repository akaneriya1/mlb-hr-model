"""Phase 2 — the ONE frozen-test pass (amended protocol, 2026-08-02).

Three scored configurations of the SAME test rows:
  (1) ctl : seed-42 base(491) research model + control single isotonic
            (the full-val isotonic inside the shipped artifact);
  (2) shr : same model + iso_top_shrink (thresh/z90 from the artifact,
            g = 0.90 pooled-selected — the shipped calibrator);
  (3) prod: production reference (ablation_alpha1 + its val calibrator,
            exactly as Stage 9 scored it; reproduction asserted).

Reported: full Stage-9 metrics for all three; paired date-blocked
bootstrap CIs (Phase-1 machinery, 10k resamples, seed 42) on (2)-(1)
for log loss, Brier, top-decile ECE, and Q5 overshoot (market join);
market scorecard rerun for (2).

Pre-registered promotion rule, applied mechanically to (2) vs (1) point
estimates: PROMOTE the procedure iff top-decile ECE improves by
>= 0.0017 AND d log loss <= +0.0001 AND Q5 overshoot does not worsen.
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
from hrmodel.build.slate import slate_path
from hrmodel.market.clv_eval import divergence_table, simulate
from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH
from hrmodel.research.ablation import _logit as mkt_logit
from hrmodel.research.ablation import q5_overshoot
from hrmodel.model.evaluate import _metrics, baselines, ece, slices, topk_daily
from hrmodel.research.final_eval import top_decile_gap
from hrmodel.research.phase2_study import SHIP_DIR, _shrink_top
from hrmodel.model.train import load_model

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_MD = config.REPORTS_DIR / "phase2_final_eval.md"
REPORT_JSON = config.REPORTS_DIR / "phase2_final_eval.json"

N_BOOT = 10_000
SEED = config.RANDOM_SEED
REPORTED_PROD_LL = 0.34729
ECE_GATE = 0.0017
LL_SLACK = 0.0001


def _load_slates(seasons) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(slate_path(s)) for s in seasons
                      if slate_path(s).exists()], ignore_index=True)


def _weighted_top_gap(p_sorted, y_sorted, w_sorted, frac):
    """|weighted conf - weighted acc| over the top `frac` of weight,
    rows pre-sorted by the bucketing score descending."""
    cw = np.cumsum(w_sorted)
    tot = cw[-1]
    k = min(int(np.searchsorted(cw, frac * tot, side="right")) + 1, len(cw))
    ww = w_sorted[:k]
    return (float(np.dot(ww, p_sorted[:k]) / ww.sum()),
            float(np.dot(ww, y_sorted[:k]) / ww.sum()))


def evaluate(force: bool = False) -> dict:
    if REPORT_MD.exists() and not force:
        raise RuntimeError(
            f"{REPORT_MD} exists — the single Phase 2 test pass already "
            "ran. Refusing to rerun; --force only with authorization.")

    te = _load_slates(config.TEST_SEASONS)
    tr_va = _load_slates(range(config.SLATE_FIRST_SEASON,
                               config.VAL_SEASON + 1))
    y = te["hr_binary"].to_numpy(float)
    dates = te["official_date"].to_numpy()
    log.info("frozen test: %d rows, HR rate %.4f (single pass, 3 configs "
             "of the same predictions)", len(te), y.mean())

    # --- the three configurations -----------------------------------------
    feats = json.loads((SHIP_DIR / "features.json").read_text())
    model = lgb.Booster(model_file=str(SHIP_DIR / "model.txt"))
    with open(SHIP_DIR / "calibrator.pkl", "rb") as f:
        art = pickle.load(f)
    raw = model.predict(te[feats])
    p_ctl = np.clip(art["iso"].predict(raw), 1e-6, 1 - 1e-6)
    p_shr = np.clip(_shrink_top(art["iso"].predict(raw), raw, art["thresh"],
                                art["z90"], art["g"]), 1e-6, 1 - 1e-6)
    pm, pi, pf, _ = load_model("ablation_alpha1")
    for c in pf:
        if c not in te.columns:
            te[c] = np.nan
    p_prod = np.clip(pi.predict(pm.predict(te[pf])), 1e-6, 1 - 1e-6)
    ll_prod = float(-(y * np.log(p_prod) + (1 - y) * np.log(1 - p_prod)).mean())
    assert abs(ll_prod - REPORTED_PROD_LL) < 5e-5, "production not reproduced"
    log.info("production reproduced: ll %.5f (reported %.5f)", ll_prod,
             REPORTED_PROD_LL)

    configs = {"ctl_single_iso": p_ctl, "shr_g090": p_shr,
               "production_ref": p_prod}

    # --- Stage-9 metrics for all three ------------------------------------
    res = {}
    for name, p in configs.items():
        te["_p"] = p
        r = _metrics(y, p)
        r["ece"] = ece(y, p)
        r["top_decile_gap"] = top_decile_gap(y, p)
        r["top_decile_ece"] = abs(r["top_decile_gap"])
        r.update(topk_daily(te, "_p"))
        res[name] = r
    te = te.drop(columns=["_p"])
    base = baselines(tr_va, te)
    base_res = {n: _metrics(y, p) for n, p in base.items()}
    te["p_hr"] = p_shr
    sl = slices(te, "p_hr")

    # --- market join + Q5 for (1) and (2), scorecard for (2) --------------
    imp = pd.read_parquet(IMPLIED_PATH)
    wide = imp.pivot_table(
        index=["game_pk", "batter_id"], columns="snapshot",
        values=["implied_prob", "best_price", "best_price_implied", "n_books"],
        aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index().rename(columns={"batter_id": "batter"})
    tem = te.merge(wide, on=["game_pk", "batter"], how="left")
    j = tem.dropna(subset=["implied_prob_closing",
                           "implied_prob_morning"]).copy()
    yj = j["hr_binary"].to_numpy(float)
    close = imp[imp["snapshot"] == "closing"][
        ["game_pk", "batter_id", "implied_prob"]].rename(
        columns={"batter_id": "batter"}).drop_duplicates(["game_pk", "batter"])
    q5 = {}
    for name, p in (("ctl_single_iso", p_ctl), ("shr_g090", p_shr),
                    ("production_ref", p_prod)):
        q5[name], n_join = q5_overshoot(te.assign(), p, close)
        res[name]["q5_overshoot"] = q5[name]
    j["p_model"] = j["p_hr"]
    mkt = {"model_shr": _metrics(yj, j["p_model"]),
           "morning_market": _metrics(yj, j["implied_prob_morning"]),
           "closing_market": _metrics(yj, j["implied_prob_closing"]),
           "blend_50_50": _metrics(yj, 0.5 * j["p_model"]
                                   + 0.5 * j["implied_prob_closing"])}
    div_close = divergence_table(j, "implied_prob_closing")
    div_morn = divergence_table(j, "implied_prob_morning")
    sim = simulate(j)

    # --- paired date-blocked bootstrap on (2)-(1) --------------------------
    udates, date_idx = np.unique(dates, return_inverse=True)
    D = len(udates)
    per_date = {}
    for name, p in (("ctl", p_ctl), ("shr", p_shr)):
        llr = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        per_date[name] = {
            "ll": np.bincount(date_idx, weights=llr, minlength=D),
            "br": np.bincount(date_idx, weights=(p - y) ** 2, minlength=D)}
    n_per_date = np.bincount(date_idx, minlength=D).astype(float)

    # fixed sort orders for weighted top-decile / Q5 per config
    tops = {}
    for name, p in (("ctl", p_ctl), ("shr", p_shr)):
        o = np.argsort(-p, kind="mergesort")
        tops[name] = (p[o], y[o], date_idx[o])
    # Q5 bootstrap on the SAME closing-only join the gate metric uses
    jc = te.reset_index(drop=True)
    jc["_row"] = np.arange(len(jc))
    jc = jc[["_row", "game_pk", "batter", "hr_binary",
             "official_date"]].merge(close, on=["game_pk", "batter"],
                                     how="inner").dropna(
        subset=["implied_prob"])
    rows = jc["_row"].to_numpy()
    yc = jc["hr_binary"].to_numpy(float)
    jdate_idx = np.searchsorted(udates, jc["official_date"].to_numpy())
    q5s = {}
    for name, pcol in (("ctl", p_ctl), ("shr", p_shr)):
        pj = pcol[rows]
        div = mkt_logit(pj) - mkt_logit(jc["implied_prob"].to_numpy())
        o = np.argsort(-div, kind="mergesort")
        q5s[name] = (pj[o], yc[o], jdate_idx[o])

    rng = np.random.RandomState(SEED)
    deltas = {m: np.empty(N_BOOT) for m in
              ("logloss", "brier", "ece_top", "q5_overshoot")}
    for b in range(N_BOOT):
        mult = np.bincount(rng.randint(0, D, size=D),
                           minlength=D).astype(float)
        n_tot = float(mult @ n_per_date)
        v = {}
        for name in ("ctl", "shr"):
            s = per_date[name]
            ps, ys, di = tops[name]
            conf, acc = _weighted_top_gap(ps, ys, mult[di], 0.10)
            pq, yq, dq = q5s[name]
            confq, accq = _weighted_top_gap(pq, yq, mult[dq], 0.20)
            v[name] = {"logloss": float(mult @ s["ll"]) / n_tot,
                       "brier": float(mult @ s["br"]) / n_tot,
                       "ece_top": abs(conf - acc),
                       "q5_overshoot": confq - accq}
        for m in deltas:
            deltas[m][b] = v["shr"][m] - v["ctl"][m]
        if (b + 1) % 2000 == 0:
            log.info("bootstrap %d/%d", b + 1, N_BOOT)
    boot = {}
    for m, d in deltas.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        boot[m] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)]}
        log.info("delta (shr-ctl) %s: %+.5f [%+.5f, %+.5f]", m, d.mean(),
                 lo, hi)

    # --- mechanical promotion rule -----------------------------------------
    d_ece = res["shr_g090"]["top_decile_ece"] - res["ctl_single_iso"]["top_decile_ece"]
    d_ll = res["shr_g090"]["log_loss"] - res["ctl_single_iso"]["log_loss"]
    d_q5 = q5["shr_g090"] - q5["ctl_single_iso"]
    gates = {"ece_top_improves_gate": {"delta": d_ece, "gate": -ECE_GATE,
                                       "pass": bool(d_ece <= -ECE_GATE)},
             "logloss_slack_gate": {"delta": d_ll, "gate": LL_SLACK,
                                    "pass": bool(d_ll <= LL_SLACK)},
             "q5_not_worse_gate": {"delta": d_q5,
                                   "pass": bool(d_q5 <= 0.0)}}
    promote = all(g["pass"] for g in gates.values())
    decision = "PROMOTE" if promote else "DO NOT PROMOTE"
    log.info("DECISION (mechanical): %s — %s", decision,
             {k: (round(v['delta'], 5), v['pass']) for k, v in gates.items()})

    summary = {"n_test_rows": int(len(te)), "n_dates": int(D),
               "n_market_join": int(len(j)),
               "coverage_joined": float(len(j) / len(te)),
               "calibrator_meta": json.loads(
                   (SHIP_DIR / "meta.json").read_text()),
               "metrics": res, "baselines": base_res,
               "bootstrap_shr_minus_ctl": boot, "gates": gates,
               "decision": decision, "market_metrics": mkt,
               "divergence_closing": div_close.to_dict("records"),
               "divergence_morning": div_morn.to_dict("records"),
               "simulation": sim.to_dict("records")}
    _write(summary, sl)
    return summary


def _write(s: dict, sl: pd.DataFrame) -> None:
    r = s["metrics"]
    lines = [
        "# Phase 2 final evaluation — ONE frozen-test pass (2024-2025), "
        "three configurations",
        f"\nTest rows {s['n_test_rows']:,} over {s['n_dates']} dates; "
        f"market join {s['n_market_join']:,} ({s['coverage_joined']:.1%}).",
        "\n## Headline metrics (top-decile ECE and Q5 front and center)\n",
        "| config | log loss | Brier | AUC | ECE | **top-dec ECE** | "
        "top-dec gap | **Q5 overshoot** | top5 | top10 | top20 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in r.items():
        lines.append(
            f"| {name} | {m['log_loss']:.5f} | {m['brier']:.5f} | "
            f"{m['auc']:.4f} | {m['ece']:.5f} | **{m['top_decile_ece']:.5f}**"
            f" | {m['top_decile_gap']:+.5f} | **{m['q5_overshoot']:+.4f}** | "
            f"{m['top5_hit_rate']:.4f} | {m['top10_hit_rate']:.4f} | "
            f"{m['top20_hit_rate']:.4f} |")
    lines += ["\n## Paired date-blocked bootstrap, (2) shr - (1) ctl "
              f"({N_BOOT:,} resamples)\n",
              "| metric | mean delta | 95% CI |", "|---|---|---|"]
    for m, d in s["bootstrap_shr_minus_ctl"].items():
        lines.append(f"| {m} | {d['mean']:+.5f} | [{d['ci95'][0]:+.5f}, "
                     f"{d['ci95'][1]:+.5f}] |")
    lines += ["\n## Promotion gates (mechanical, pre-registered)\n"]
    for k, g in s["gates"].items():
        extra = f" (gate {g['gate']})" if "gate" in g else ""
        lines.append(f"- {k}: delta {g['delta']:+.5f}{extra} -> "
                     f"**{'PASS' if g['pass'] else 'FAIL'}**")
    lines.append(f"\n## DECISION: **{s['decision']}**")
    lines += ["\n## Baselines\n", "| baseline | log loss | Brier | AUC |",
              "|---|---|---|---|"]
    for name, m in s["baselines"].items():
        lines.append(f"| {name} | {m['log_loss']:.5f} | {m['brier']:.5f} | "
                     f"{m['auc']:.4f} |")
    lines += ["\n## Market scorecard for (2) (joined subset)\n",
              "| predictor | log loss | Brier | AUC |", "|---|---|---|---|"]
    for name, m in s["market_metrics"].items():
        lines.append(f"| {name} | {m['log_loss']:.5f} | {m['brier']:.5f} | "
                     f"{m['auc']:.4f} |")
    lines += ["\n### Divergence quintiles vs closing\n",
              pd.DataFrame(s["divergence_closing"]).round(4).to_markdown(index=False),
              "\n### Divergence quintiles vs morning\n",
              pd.DataFrame(s["divergence_morning"]).round(4).to_markdown(index=False),
              "\n### Flat-stake simulation (bootstrap 95% CIs)\n",
              pd.DataFrame(s["simulation"]).round(4).to_markdown(index=False),
              "\n## Slices (config 2)\n", sl.round(4).to_markdown(index=False)]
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
