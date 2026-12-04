"""Canonical holdout evaluation of the CURRENT production configuration.

``python -m hrmodel evaluate`` (the default since 2026-12).

What is scored, and why not the production artifact itself
-----------------------------------------------------------
The deployed artifact (``data/models/hr_model/production/``) is trained on
every season through 2026, including 2024-25, so scoring it on 2024-25
would be in-sample. The honest headline is the production *configuration*
evaluated out of time: ``data/models/research/phase4_track1_candidate/``
is exactly that configuration — the same 502 features, the same LightGBM
hyperparameters and seed, the same isotonic + top-shrink calibration
recipe — trained on seasons <= 2022 and calibrated on 2023, never fit on
2024-25. This module asserts that equivalence against
``model/production_config.json`` before scoring, and asserts that its
log loss reproduces the recorded Phase 4 test pass.

No model is trained here. Everything is inference on persisted artifacts
plus the de-vigged odds archive.

Outputs
-------
- ``docs/results/holdout_2024_25.{md,json}`` (tracked, small)
- ``docs/figures/*.png`` (via :mod:`hrmodel.model.figures`)

Caveat recorded in the report: 2024-25 was consulted in four research
phases, so these numbers carry selection optimism; the set is retired as
an arbiter for new decisions (README, "Known limitations").
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from hrmodel import config
from hrmodel import metrics as M
from hrmodel.build.phase4_track1 import track1_path
from hrmodel.build.slate import slate_path
from hrmodel.model.calibration import TopShrinkCalibrator
from hrmodel.model.evaluate import baselines
from hrmodel.model.production import load_production_config

log = logging.getLogger(__name__)

HOLDOUT_DIR = config.MODELS_DIR / "research" / "phase4_track1_candidate"
PRODUCTION_DIR = config.MODELS_DIR / "hr_model" / "production"
RESULTS_DIR = config.PROJECT_ROOT / "docs" / "results"
FIGURES_DIR = config.PROJECT_ROOT / "docs" / "figures"
REPORTED_LL = 0.34695497593591085   # data/reports/phase4_final_eval.json
N_BOOT = 10_000

BASELINE_LABELS = {
    "a_base_rate": "(a) league base rate",
    "b_hrpa_only": "(b) batter HR/PA x mean PA",
    "c_hrpa_expected_pa": "(c) batter HR/PA x expected PA (slot)",
    "d_prev_season_rank": "(d) previous-season HR rank",
}


class DataNotAvailable(RuntimeError):
    pass


def _require(path: Path, what: str) -> None:
    if not path.exists():
        raise DataNotAvailable(
            f"{what} not found at {path.relative_to(config.PROJECT_ROOT)} — "
            "this command requires the local data/ directory (not included "
            "in the repository; see README 'Data not included').")


def load_holdout_model():
    """(booster, calibrator, features) for the production configuration's
    out-of-time twin; verifies it matches production_config.json."""
    _require(HOLDOUT_DIR / "model.txt", "holdout model artifact")
    booster = lgb.Booster(model_file=str(HOLDOUT_DIR / "model.txt"))
    with open(HOLDOUT_DIR / "calibrator.pkl", "rb") as f:
        art = pickle.load(f)   # dict: iso, thresh, z90, g (phase4_final_eval)
    cal = TopShrinkCalibrator(art["iso"], art["thresh"], art["z90"], art["g"])
    feats = json.loads((HOLDOUT_DIR / "features.json").read_text())
    meta = json.loads((HOLDOUT_DIR / "meta.json").read_text())

    pcfg = load_production_config()
    assert feats == pcfg["features"]["base"] + pcfg["features"]["track1"], \
        "holdout twin features differ from production_config.json"
    assert meta["best_iter"] == pcfg["boosting_rounds"]["ref_best_iter"]
    assert meta["seed"] == pcfg["lightgbm"]["base_params"]["seed"]
    # hyperparameters live in the parameter block of model.txt
    _check_params(booster, pcfg["lightgbm"]["params"])
    return booster, cal, feats, {**meta, "g": art["g"]}


def _check_params(booster: lgb.Booster, params: dict) -> None:
    """Parse the parameter block LightGBM writes into model.txt."""
    text = booster.model_to_string()
    block = text[text.find("parameters:"):text.find("end of parameters")]
    found = {}
    for line in block.splitlines():
        if line.startswith("[") and ": " in line:
            k, v = line.strip("[]").split(": ", 1)
            found[k] = v
    for k, v in params.items():
        assert float(found[k]) == float(v), f"holdout twin param {k}={found[k]} != {v}"


def _load_seasons(seasons, columns=None) -> pd.DataFrame:
    frames = []
    for s in seasons:
        _require(slate_path(s), f"slate season {s}")
        frames.append(pd.read_parquet(slate_path(s), columns=columns))
    return pd.concat(frames, ignore_index=True)


def load_test_frame(feats: list[str]) -> pd.DataFrame:
    te = _load_seasons(config.TEST_SEASONS)
    parts = []
    for s in config.TEST_SEASONS:
        _require(track1_path(s), f"Track 1 side-table season {s}")
        parts.append(pd.read_parquet(track1_path(s)))
    n0 = len(te)
    te = te.merge(pd.concat(parts, ignore_index=True), on=["batter", "game_pk"],
                  how="left", validate="one_to_one")
    assert len(te) == n0
    missing = [c for c in feats if c not in te.columns]
    assert not missing, f"features missing from test frame: {missing[:5]}"
    return te


def load_market() -> pd.DataFrame:
    from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH

    _require(IMPLIED_PATH, "de-vigged odds archive")
    imp = pd.read_parquet(IMPLIED_PATH)
    wide = imp.pivot_table(
        index=["game_pk", "batter_id"], columns="snapshot",
        values=["implied_prob", "best_price", "best_price_implied", "n_books"],
        aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    return wide.reset_index().rename(columns={"batter_id": "batter"})


def _row(y, p, df=None) -> dict:
    r = M.basic_metrics(y, p)
    if np.unique(p).size < 2:
        # constant predictor (base-rate baseline): one bin, no top decile
        r["ece"] = float(abs(np.mean(p) - np.mean(y)))
        r["top_decile_ece"] = r["top_decile_gap"] = float("nan")
    else:
        r["ece"], r["top_decile_ece"] = M.ece_report(y, p)
        r["top_decile_gap"] = M.top_decile_gap(y, p)
    if df is not None:
        df = df.assign(_p=p)
        r.update(M.topk_daily(df, "_p"))
    return r


def run(n_boot: int = N_BOOT, figures: bool = True) -> dict:
    booster, cal, feats, meta = load_holdout_model()
    te = load_test_frame(feats)
    y = te["hr_binary"].to_numpy(float)
    raw = booster.predict(te[feats])
    te["p_model"] = M.clip_probs(cal.predict(raw))
    ll = M.basic_metrics(y, te["p_model"])["log_loss"]
    log.info("holdout twin scored: %d rows, log loss %.5f (recorded %.5f)",
             len(te), ll, REPORTED_LL)
    assert abs(ll - REPORTED_LL) < 5e-6, "recorded Phase 4 test pass not reproduced"

    tr_va = _load_seasons(
        range(config.SLATE_FIRST_SEASON, config.VAL_SEASON + 1),
        columns=["hr_binary", "actual_pa", "b_hr_per_pa_prev", "b_hr_per_pa_prev_n"])
    base = baselines(tr_va, te)
    for k, v in base.items():
        te[k] = v

    # ---- full holdout -------------------------------------------------
    full = {"model": _row(y, te["p_model"].to_numpy(), te)}
    for k in BASELINE_LABELS:
        full[k] = _row(y, te[k].to_numpy(), te)

    # ---- market-joined subset (rows with BOTH snapshots) ----------------
    te = te.merge(load_market(), on=["game_pk", "batter"], how="left")
    j = te.dropna(subset=["implied_prob_morning", "implied_prob_closing"]).copy()
    j["p_blend"] = 0.5 * j["p_model"] + 0.5 * j["implied_prob_closing"]
    yj = j["hr_binary"].to_numpy(float)
    joined = {"model": _row(yj, j["p_model"].to_numpy(), j)}
    for k in BASELINE_LABELS:
        joined[k] = _row(yj, j[k].to_numpy(), j)
    joined["market_morning"] = _row(yj, j["implied_prob_morning"].to_numpy(), j)
    joined["market_closing"] = _row(yj, j["implied_prob_closing"].to_numpy(), j)
    joined["blend_50_50"] = _row(yj, j["p_blend"].to_numpy(), j)
    q5 = M.divergence_quintile_overshoot(yj, j["p_model"].to_numpy(),
                                         j["implied_prob_closing"].to_numpy())

    # ---- NEW: paired date-block bootstrap vs the market ------------------
    log.info("bootstrap (%d resamples, %d dates)...", n_boot,
             j["official_date"].nunique())
    boot = M.paired_date_block_bootstrap(
        yj, j["official_date"].to_numpy(),
        {"model": j["p_model"].to_numpy(),
         "blend": j["p_blend"].to_numpy(),
         "closing": j["implied_prob_closing"].to_numpy(),
         "morning": j["implied_prob_morning"].to_numpy()},
        [("model", "closing"), ("blend", "closing"), ("model", "morning")],
        n_boot=n_boot, seed=config.RANDOM_SEED,
        progress=lambda i: log.info("bootstrap %d/%d", i, n_boot))

    # ---- betting simulation (existing methodology, current config) ------
    from hrmodel.market.clv_eval import simulate
    sim = simulate(j)

    # ---- slices for figures ---------------------------------------------
    monthly = []
    for mth, g in te.groupby("month"):
        monthly.append({"month": int(mth), "n": int(len(g)),
                        "hr_rate": float(g["hr_binary"].mean()),
                        "auc": M.basic_metrics(g["hr_binary"], g["p_model"])["auc"]})

    summary = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "scored_artifact": str(HOLDOUT_DIR.relative_to(config.PROJECT_ROOT)),
        "holdout_twin_meta": {k: meta[k] for k in ("config", "seed", "best_iter",
                                                   "train_end_season", "g")},
        "test_seasons": list(config.TEST_SEASONS),
        "n_rows": int(len(te)), "n_dates": int(te["official_date"].nunique()),
        "hr_rate": float(y.mean()),
        "n_joined": int(len(j)), "n_joined_dates": int(j["official_date"].nunique()),
        "joined_share": float(len(j) / len(te)),
        "full": full, "joined": joined,
        "q5_divergence_overshoot_vs_closing": q5,
        "bootstrap": boot,
        "betting_simulation": json.loads(sim.to_json(orient="records")),
        "monthly": monthly,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "holdout_2024_25.json").write_text(json.dumps(summary, indent=1))
    (RESULTS_DIR / "holdout_2024_25.md").write_text(render_markdown(summary))
    log.info("wrote %s", RESULTS_DIR / "holdout_2024_25.md")

    if figures:
        from hrmodel.model import figures as F
        F.render_all(te, j, summary, FIGURES_DIR, PRODUCTION_DIR)
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt_table(rows: dict, cols: list[tuple[str, str, str]], labels: dict) -> list[str]:
    head = "| model | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    out = [head, sep]
    for key, label in labels.items():
        r = rows[key]
        out.append(f"| {label} | " + " | ".join(
            format(r[c[0]], c[2]) for c in cols) + " |")
    return out


def render_markdown(s: dict) -> str:
    cols = [("log_loss", "log loss", ".5f"), ("brier", "Brier", ".5f"),
            ("auc", "AUC", ".4f"), ("ece", "ECE", ".4f"),
            ("top_decile_ece", "top-decile ECE", ".4f")]
    topk = [("top5_hit_rate", "top-5", ".3f"), ("top10_hit_rate", "top-10", ".3f"),
            ("top20_hit_rate", "top-20", ".3f")]
    full_labels = {"model": "**hrmodel (production config)**",
                   **BASELINE_LABELS}
    joined_labels = {"model": "**hrmodel (production config)**",
                     "market_morning": "market, morning (de-vigged consensus)",
                     "market_closing": "market, closing (de-vigged consensus)",
                     "blend_50_50": "50/50 blend: model + closing",
                     **BASELINE_LABELS}
    b = s["bootstrap"]

    def brow(key, m="logloss", f="+.5f"):
        d = b[key][m]
        return (f"| {key} | {d['delta']:{f}} | [{d['ci95'][0]:{f}}, "
                f"{d['ci95'][1]:{f}}] | {d['share_below_zero']:.3f} |")

    L = [
        "# Canonical holdout report — production configuration, 2024-2025",
        "",
        f"_Generated {s['generated']} by `python -m hrmodel evaluate` "
        "(hrmodel/model/canonical_eval.py). No model was trained to produce it._",
        "",
        "**What is scored.** The production configuration (502 features, "
        "production hyperparameters, isotonic + top-end shrink calibration) "
        f"as its out-of-time twin `{s['scored_artifact']}`: trained on "
        f"seasons <= {s['holdout_twin_meta']['train_end_season']}, calibrated "
        f"on 2023 (g = {s['holdout_twin_meta']['g']:.2f}), never fit on "
        "2024-25. The deployed artifact itself trains on 2024-25 and cannot "
        "be evaluated on them. Equivalence to `model/production_config.json` "
        "and reproduction of the recorded Phase 4 test log loss are asserted "
        "on every run.",
        "",
        "**Selection caveat.** 2024-25 was consulted in four research "
        "phases, so these numbers carry some selection optimism; the set is "
        "retired as an arbiter for new decisions.",
        "",
        f"## Full holdout — {s['n_rows']:,} player-games over "
        f"{s['n_dates']} dates, HR rate {s['hr_rate']:.4f}",
        "",
        *_fmt_table(s["full"], cols + topk, full_labels),
        "",
        "Top-K = share of each day's K highest-ranked batters who homered "
        "(pooled over days).",
        "",
        f"## Versus the betting market — {s['n_joined']:,} rows "
        f"({s['joined_share']:.1%}) with both morning and closing "
        f"de-vigged prices, {s['n_joined_dates']} dates",
        "",
        *_fmt_table(s["joined"], cols, joined_labels),
        "",
        "## Paired date-block bootstrap vs the market (new analysis)",
        "",
        f"{b['_meta']['n_boot']:,} resamples of game dates with replacement "
        f"(seed {b['_meta']['seed']}), the same methodology as the "
        "pre-registered promotion gates. Delta = first minus second; "
        "negative = first has lower log loss. `P(<0)` = share of resamples "
        "below zero.",
        "",
        "| comparison | Δ log loss | 95% CI | P(<0) |",
        "|---|---:|---:|---:|",
        brow("model - closing"), brow("blend - closing"), brow("model - morning"),
        "",
        "| comparison | Δ Brier | 95% CI | P(<0) |",
        "|---|---:|---:|---:|",
        brow("model - closing", "brier", "+.6f"), brow("blend - closing", "brier", "+.6f"),
        brow("model - morning", "brier", "+.6f"),
        "",
        "| comparison | Δ AUC | 95% CI | P(<0) |",
        "|---|---:|---:|---:|",
        brow("model - closing", "auc", "+.4f"), brow("blend - closing", "auc", "+.4f"),
        brow("model - morning", "auc", "+.4f"),
        "",
        "**How to read this.** The log-loss and Brier edges are robust "
        "(every resample below zero), but the AUC difference vs the closing "
        "market is not distinguishable from zero: the model and the market "
        "rank batters about equally well. Most of the edge is calibration — "
        f"the de-vigged consensus has ECE {s['joined']['market_closing']['ece']:.4f} "
        f"vs the model's {s['joined']['model']['ece']:.4f}, and even baseline (c) "
        f"scores {s['joined']['c_hrpa_expected_pa']['log_loss']:.5f} vs the "
        f"closing market's {s['joined']['market_closing']['log_loss']:.5f} on "
        "these rows. The defensible claim is 'better-calibrated probabilities "
        "than the de-vigged closing consensus', not 'better information than "
        "the market'. The blend's significant AUC gain says the two carry "
        "partly different information.",
        "",
        "## Calibration at the top",
        "",
        f"- Top predicted decile: mean predicted minus observed = "
        f"{s['full']['model']['top_decile_gap']:+.4f} (positive = overconfident).",
        f"- 'Q5 overshoot' (quintile where the model sits furthest ABOVE the "
        f"closing market): {s['q5_divergence_overshoot_vs_closing']:+.4f}.",
        "",
        "## Flat-stake betting simulation (existing methodology, "
        "market/clv_eval.simulate)",
        "",
        "1 unit on Yes at the snapshot's best posted price when the model "
        "exceeds that price's raw implied probability by more than the "
        "threshold. Bootstrap 95% CIs resample bets.",
        "",
        "| snapshot | threshold | bets | win rate | ROI | ROI 95% CI | mean CLV | CLV 95% CI |",
        "|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in s["betting_simulation"]:
        clv = "—" if r.get("clv_mean") is None else f"{r['clv_mean']:+.4f}"
        L.append(f"| {r['snapshot']} | {r['threshold']:.2f} | {r['n_bets']:,} | "
                 f"{r['win_rate']:.3f} | {r['roi']:+.3f} | {r['roi_ci95']} | "
                 f"{clv} | {r.get('clv_ci95', 'n/a')} |")
    L += ["", "## Monthly discrimination", "",
          "| month | n | HR rate | AUC |", "|---:|---:|---:|---:|"]
    for r in s["monthly"]:
        L.append(f"| {r['month']} | {r['n']:,} | {r['hr_rate']:.4f} | {r['auc']:.4f} |")
    L += ["", "Figures: `docs/figures/`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run()
