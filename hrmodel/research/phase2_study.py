"""Phase 2 study — half-life curve, 10-seed configuration study,
calibration repair. All rules pre-registered in OVERNIGHT_REPORT.md
before any run; everything here touches train (<=2022) + val (2023) only.

Stages (each restartable, each persists its own JSON):

1. ``halflife``: exponential recency weights w = 0.5^(age_days/HL) on
   train rows (age vs the max train official_date), HL grid
   {730, 1095, 1460, inf}, production config, base(491) features,
   3 seeds (42-44). Best HL = argmin mean val logloss.
2. ``seeds``: 10 fresh seeds 110..119 on base / base+P / base+HL* /
   base+P+HL* (HL configs skipped when HL* = inf). Selection: best mean
   val logloss iff >=0.0002 better than base AND >=2.5x SE(paired);
   tie-break toward simpler (complexity = axes added; a passing simpler
   config wins unless the argmin beats it by >=0.0001).
3. ``calib``: seed-42 models of the axes-1-2 selection AND base control;
   candidates (i) single isotonic, (ii) two-regime isotonic split at the
   raw p90 (boundary-monotone), (iii) isotonic + scalar logit shrinkage
   above p90 (g in {0.60..1.00 step 0.05}, tuned on fit-portion
   top-decile ECE). Judged by 5-fold contiguous-date-block cross-fit
   within val, metrics pooled on held-out blocks. Selection: among
   candidates with logloss <= control+0.0001 AND Q5 overshoot <=
   control+0.002, argmin top-decile ECE; keep control unless beaten by
   >=0.0005 absolute.

Output: ``data/reports/phase2_{halflife,seeds,calib}.json`` +
``data/reports/phase2_study.md``.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.research.phase2_features import FEATURE_COLS as P_COLS
from hrmodel.research.phase2_features import phase2_path
from hrmodel.build.slate import slate_path
from hrmodel.research.ablation import (
    EARLY_STOP,
    MAX_ROUNDS,
    MODEL_DIR,
    _val_market,
    q5_overshoot,
)
from hrmodel.model.production import _ece_report
from hrmodel.model.train import BASE_PARAMS

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

HL_GRID = (730.0, 1095.0, 1460.0, float("inf"))
HL_SEEDS = (42, 43, 44)
STUDY_SEEDS = tuple(range(110, 120))
GAP_GATE = 0.0002
SE_MULT = 2.5
SIMPLER_TIE = 0.0001
CAL_LL_SLACK = 0.0001
CAL_Q5_SLACK = 0.002
CAL_ECE_MIN_WIN = 0.0005
CAL_SEED = 42
G_GRID = np.round(np.arange(0.60, 1.0001, 0.05), 2)
N_CAL_FOLDS = 5

JSON_HL = config.REPORTS_DIR / "phase2_halflife.json"
JSON_SEEDS = config.REPORTS_DIR / "phase2_seeds.json"
JSON_CAL = config.REPORTS_DIR / "phase2_calib.json"
REPORT_MD = config.REPORTS_DIR / "phase2_study.md"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_frame() -> tuple[pd.DataFrame, list[str]]:
    """Slate 2016..VAL joined with the phase2 side-table."""
    frames = []
    for s in range(config.SLATE_FIRST_SEASON, config.VAL_SEASON + 1):
        if not slate_path(s).exists():
            continue
        df = pd.read_parquet(slate_path(s))
        p = phase2_path(s)
        if not p.exists():
            raise FileNotFoundError(f"phase2 side-table missing: {p}")
        side = pd.read_parquet(p)
        n0 = len(df)
        df = df.merge(side, on=["batter", "game_pk"], how="left",
                      validate="one_to_one")
        assert len(df) == n0, f"phase2 join changed row count, season {s}"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    base_feats = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "features.json").read_text())
    missing = [c for c in base_feats if c not in df.columns]
    assert not missing, f"base features missing: {missing[:5]}"
    return df, base_feats


def recency_weights(tr: pd.DataFrame, half_life: float) -> np.ndarray | None:
    if not np.isfinite(half_life):
        return None
    d = pd.to_datetime(tr["official_date"])
    age_days = (d.max() - d).dt.days.to_numpy(float)
    return np.power(0.5, age_days / half_life)


def fit_cfg(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str],
            params: dict, market: pd.DataFrame, seeds: tuple[int, ...],
            weights: np.ndarray | None = None) -> dict:
    """ablation.fit_rung + optional train-row sample weights (val always
    unweighted). Diagnostics on RAW val predictions."""
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    per_seed = []
    for seed in seeds:
        p = {**BASE_PARAMS, **params, "seed": seed, "bagging_seed": seed,
             "feature_fraction_seed": seed, "data_random_seed": seed}
        dtr = lgb.Dataset(tr[feats], label=y_tr, weight=weights)
        dva = lgb.Dataset(va[feats], label=y_va, reference=dtr)
        m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        pred = m.predict(va[feats], num_iteration=m.best_iteration)
        ll = float(log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6)))
        auc = float(roc_auc_score(y_va, pred))
        _, ece_top = _ece_report(y_va, pred)
        q5, n_join = q5_overshoot(va, pred, market)
        per_seed.append({"seed": seed, "logloss": ll, "auc": auc,
                         "ece_top": ece_top, "q5_overshoot": q5,
                         "best_iter": int(m.best_iteration),
                         "n_market_join": n_join})
        log.info("  seed %d: ll %.5f auc %.4f eceT %.5f q5 %.4f (iter %d)",
                 seed, ll, auc, ece_top, q5, m.best_iteration)
    mean = {k: float(np.mean([s[k] for s in per_seed]))
            for k in ("logloss", "auc", "ece_top", "q5_overshoot")}
    mean["logloss_sd"] = float(np.std([s["logloss"] for s in per_seed]))
    return {"mean": mean, "per_seed": per_seed, "n_features": len(feats)}


def _setup() -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict,
                      pd.DataFrame]:
    params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]
    df, base_feats = load_frame()
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    market = _val_market()
    log.info("phase2 study: %d train / %d val rows; base %d feats, P %d",
             len(tr), len(va), len(base_feats), len(P_COLS))
    return tr, va, base_feats, params, market


# ---------------------------------------------------------------------------
# Stage 1: half-life curve
# ---------------------------------------------------------------------------
def run_halflife() -> dict:
    tr, va, base_feats, params, market = _setup()
    curve = {}
    for hl in HL_GRID:
        name = "inf" if not np.isfinite(hl) else str(int(hl))
        log.info("half-life %s", name)
        w = recency_weights(tr, hl)
        curve[name] = fit_cfg(tr, va, base_feats, params, market,
                              HL_SEEDS, weights=w)
    best = min(curve, key=lambda k: curve[k]["mean"]["logloss"])
    out = {"grid": list(curve), "seeds": list(HL_SEEDS), "curve": curve,
           "best_hl": best}
    JSON_HL.parent.mkdir(parents=True, exist_ok=True)
    JSON_HL.write_text(json.dumps(out, indent=1))
    log.info("HALF-LIFE CURVE: %s; best = %s",
             {k: round(v["mean"]["logloss"], 5) for k, v in curve.items()},
             best)
    return out


# ---------------------------------------------------------------------------
# Stage 2: 10-seed configuration study
# ---------------------------------------------------------------------------
def _configs(base_feats: list[str], best_hl: str) -> dict[str, dict]:
    cfgs = {
        "base": {"feats": base_feats, "hl": float("inf"), "complexity": 0},
        "base+P": {"feats": base_feats + list(P_COLS), "hl": float("inf"),
                   "complexity": 1},
    }
    if best_hl != "inf":
        hl = float(best_hl)
        cfgs[f"base+HL{best_hl}"] = {"feats": base_feats, "hl": hl,
                                     "complexity": 1}
        cfgs[f"base+P+HL{best_hl}"] = {"feats": base_feats + list(P_COLS),
                                       "hl": hl, "complexity": 2}
    return cfgs


def run_seeds() -> dict:
    best_hl = json.loads(JSON_HL.read_text())["best_hl"]
    tr, va, base_feats, params, market = _setup()
    cfgs = _configs(base_feats, best_hl)
    results = {}
    for name, c in cfgs.items():
        log.info("config %s: %d feats, hl=%s", name, len(c["feats"]), c["hl"])
        w = recency_weights(tr, c["hl"])
        results[name] = fit_cfg(tr, va, c["feats"], params, market,
                                STUDY_SEEDS, weights=w)

    base_ll = np.array([s["logloss"] for s in results["base"]["per_seed"]])
    stats = {}
    for name in cfgs:
        if name == "base":
            continue
        ll = np.array([s["logloss"] for s in results[name]["per_seed"]])
        diffs = ll - base_ll
        gap = float(-diffs.mean())
        se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
        passes = gap >= GAP_GATE and gap >= SE_MULT * se
        stats[name] = {"mean_gap": gap, "se_paired": se,
                       "gap_over_se": gap / se if se > 0 else float("inf"),
                       "complexity": cfgs[name]["complexity"],
                       "passes": bool(passes)}
        log.info("%s: gap %+.5f, SE %.5f (%.1fx) -> %s", name, gap, se,
                 gap / se if se else float("nan"),
                 "PASS" if passes else "FAIL")

    passing = [n for n, s in stats.items() if s["passes"]]
    if not passing:
        decision = {"selected": "base",
                    "why": "no configuration passed both gates"}
    else:
        argmin = min(passing, key=lambda n: results[n]["mean"]["logloss"])
        selected, why = argmin, "best mean val logloss among passing configs"
        for n in passing:  # pre-registered simplicity tie-break
            if (stats[n]["complexity"] < stats[argmin]["complexity"]
                    and results[n]["mean"]["logloss"]
                    - results[argmin]["mean"]["logloss"] < SIMPLER_TIE):
                selected = n
                why = (f"simpler passing config within {SIMPLER_TIE} of the "
                       f"argmin ({argmin})")
        decision = {"selected": selected, "why": why}
    log.info("SEED-STUDY DECISION: %s (%s)", decision["selected"],
             decision["why"])
    out = {"seeds": list(STUDY_SEEDS), "best_hl": best_hl,
           "gap_gate": GAP_GATE, "se_mult": SE_MULT,
           "simpler_tie": SIMPLER_TIE,
           "configs": {n: {"n_features": r["n_features"],
                           "hl": ("inf" if not np.isfinite(cfgs[n]["hl"])
                                  else cfgs[n]["hl"]),
                           "mean": r["mean"], "per_seed": r["per_seed"]}
                       for n, r in results.items()},
           "stats": stats, "decision": decision}
    JSON_SEEDS.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Stage 3: calibration repair
# ---------------------------------------------------------------------------
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _fit_iso(raw: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip").fit(raw, y)


def _cal_single_iso(raw_f, y_f, raw_h):
    iso = _fit_iso(raw_f, y_f)
    return iso.predict(raw_h), {}


def _cal_two_regime(raw_f, y_f, raw_h):
    # Regime 1 = the FULL-data isotonic, used below the raw p90; regime
    # 2 = a dedicated top-decile isotonic, floored at the full fit's p90
    # value so the boundary stays monotone. The anchor comes from the
    # full fit because a truncated isotonic's EDGE blocks are junk: two
    # earlier variants anchored on them and degenerated (lower-iso
    # terminal block 0.40 pinned the top decile high; upper-iso first
    # block 0.0 pinned everything low — runs preserved in
    # phase2_calib_run1_degenerate.json / the study log).
    thresh = float(np.percentile(raw_f, 90))
    iso_full = _fit_iso(raw_f, y_f)
    hi_m = raw_f >= thresh
    iso_hi = _fit_iso(raw_f[hi_m], y_f[hi_m])
    b = float(iso_full.predict([thresh])[0])
    out = np.where(raw_h < thresh, iso_full.predict(raw_h),
                   np.maximum(iso_hi.predict(raw_h), b))
    return out, {"thresh": thresh, "anchor": b}


def _shrink_top(cal: np.ndarray, raw: np.ndarray, thresh: float,
                z90: float, g: float) -> np.ndarray:
    z = _logit(cal)
    z_new = np.where(raw >= thresh, z90 + g * (z - z90), z)
    return np.where(raw >= thresh, _sigmoid(z_new), cal)


def _cal_iso_shrink(raw_f, y_f, raw_h):
    iso = _fit_iso(raw_f, y_f)
    thresh = float(np.percentile(raw_f, 90))
    z90 = float(_logit(iso.predict([thresh]))[0])
    cal_f = iso.predict(raw_f)
    best_g, best_ece = 1.0, np.inf
    for g in G_GRID:  # tuned on FIT-portion top-decile ECE
        _, ece_top = _ece_report(y_f, np.clip(
            _shrink_top(cal_f, raw_f, thresh, z90, float(g)), 1e-6, 1 - 1e-6))
        if ece_top < best_ece:
            best_ece, best_g = ece_top, float(g)
    out = _shrink_top(iso.predict(raw_h), raw_h, thresh, z90, best_g)
    return out, {"thresh": thresh, "z90": z90, "g": best_g}


CANDIDATES = {"single_iso": _cal_single_iso,
              "two_regime_iso": _cal_two_regime,
              "iso_top_shrink": _cal_iso_shrink}
SIMPLICITY = {"single_iso": 0, "iso_top_shrink": 1, "two_regime_iso": 2}


def _crossfit_cal(va: pd.DataFrame, raw: np.ndarray, y: np.ndarray,
                  market: pd.DataFrame) -> dict:
    """5-fold contiguous-date-block cross-fit of each candidate within
    val; metrics pooled over held-out blocks."""
    dates = pd.to_datetime(va["official_date"]).to_numpy()
    uniq = np.sort(np.unique(dates))
    blocks = np.array_split(uniq, N_CAL_FOLDS)
    res = {}
    for name, fn in CANDIDATES.items():
        pooled = np.full(len(raw), np.nan)
        fold_params = []
        for blk in blocks:
            held = np.isin(dates, blk)
            cal, info = fn(raw[~held], y[~held], raw[held])
            pooled[held] = cal
            fold_params.append(info)
        pooled = np.clip(pooled, 1e-6, 1 - 1e-6)
        ll = float(log_loss(y, pooled))
        ece, ece_top = _ece_report(y, pooled)
        q5, n_join = q5_overshoot(va, pooled, market)
        res[name] = {"logloss": ll, "ece": ece, "ece_top": ece_top,
                     "q5_overshoot": q5, "n_market_join": n_join,
                     "fold_params": fold_params}
        log.info("calib %s: ll %.5f eceT %.5f q5 %.4f", name, ll, ece_top, q5)
    return res


def run_calib() -> dict:
    seeds_out = json.loads(JSON_SEEDS.read_text())
    selected = seeds_out["decision"]["selected"]
    best_hl = seeds_out["best_hl"]
    tr, va, base_feats, params, market = _setup()
    cfgs = _configs(base_feats, best_hl)
    y_va = va["hr_binary"].astype(float).to_numpy()

    out = {"cal_seed": CAL_SEED, "n_folds": N_CAL_FOLDS,
           "rule": {"ll_slack": CAL_LL_SLACK, "q5_slack": CAL_Q5_SLACK,
                    "ece_min_win": CAL_ECE_MIN_WIN},
           "models": {}}
    to_run = ["base"] if selected == "base" else ["base", selected]
    for name in to_run:
        c = cfgs[name]
        log.info("calib target model: %s (seed %d)", name, CAL_SEED)
        w = recency_weights(tr, c["hl"])
        p = {**BASE_PARAMS, **params, "seed": CAL_SEED,
             "bagging_seed": CAL_SEED, "feature_fraction_seed": CAL_SEED,
             "data_random_seed": CAL_SEED}
        dtr = lgb.Dataset(tr[c["feats"]],
                          label=tr["hr_binary"].astype(float).to_numpy(),
                          weight=w)
        dva = lgb.Dataset(va[c["feats"]], label=y_va, reference=dtr)
        m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOP,
                                                    verbose=False)])
        raw = m.predict(va[c["feats"]], num_iteration=m.best_iteration)
        cand = _crossfit_cal(va, raw, y_va, market)

        ctl = cand["single_iso"]
        admissible = {
            n: r for n, r in cand.items()
            if r["logloss"] <= ctl["logloss"] + CAL_LL_SLACK
            and r["q5_overshoot"] <= ctl["q5_overshoot"] + CAL_Q5_SLACK}
        pick = min(admissible,
                   key=lambda n: (admissible[n]["ece_top"], SIMPLICITY[n]))
        if ctl["ece_top"] - cand[pick]["ece_top"] < CAL_ECE_MIN_WIN:
            pick = "single_iso"
        out["models"][name] = {"raw_val_logloss": float(
            log_loss(y_va, np.clip(raw, 1e-6, 1 - 1e-6))),
            "best_iter": int(m.best_iteration),
            "candidates": cand, "selected_procedure": pick}
        log.info("CALIB DECISION for %s: %s", name, pick)
    JSON_CAL.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Ship the selected calibrator (fit on all val; g via cross-fit pooled ECE)
# ---------------------------------------------------------------------------
SHIP_DIR = config.MODELS_DIR / "research" / "phase2_calibrator"


def run_ship() -> dict:
    """Persist the selected procedure fit on all of val. For
    iso_top_shrink, in-sample g-tuning is structurally biased to 1.0
    (isotonic is in-sample perfect), so g_ship = argmin POOLED held-out
    top-decile ECE over the same 5-fold date blocks that judged the
    procedure — deterministic, uses all of val, matches the judged
    quantity. The g curve is recorded for the hard-stop report."""
    import pickle

    cal_out = json.loads(JSON_CAL.read_text())
    seeds_out = json.loads(JSON_SEEDS.read_text())
    selected_model = seeds_out["decision"]["selected"]
    proc = cal_out["models"][selected_model]["selected_procedure"]
    tr, va, base_feats, params, market = _setup()
    c = _configs(base_feats, seeds_out["best_hl"])[selected_model]
    y_va = va["hr_binary"].astype(float).to_numpy()
    w = recency_weights(tr, c["hl"])
    p = {**BASE_PARAMS, **params, "seed": CAL_SEED,
         "bagging_seed": CAL_SEED, "feature_fraction_seed": CAL_SEED,
         "data_random_seed": CAL_SEED}
    dtr = lgb.Dataset(tr[c["feats"]],
                      label=tr["hr_binary"].astype(float).to_numpy(), weight=w)
    dva = lgb.Dataset(va[c["feats"]], label=y_va, reference=dtr)
    m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    raw = m.predict(va[c["feats"]], num_iteration=m.best_iteration)

    meta = {"model_config": selected_model, "procedure": proc,
            "cal_seed": CAL_SEED, "best_iter": int(m.best_iteration)}
    iso_full = _fit_iso(raw, y_va)
    artifact: dict = {"iso": iso_full}
    if proc == "iso_top_shrink":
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
        thresh = float(np.percentile(raw, 90))
        z90 = float(_logit(iso_full.predict([thresh]))[0])
        meta.update({"g_ship": g_ship, "g_curve_pooled_eceT": g_curve,
                     "thresh": thresh, "z90": z90})
        artifact.update({"thresh": thresh, "z90": z90, "g": g_ship})
        log.info("g curve (pooled held-out eceT): %s -> g_ship %.2f",
                 {k: round(v, 5) for k, v in g_curve.items()}, g_ship)
    SHIP_DIR.mkdir(parents=True, exist_ok=True)
    m.save_model(str(SHIP_DIR / "model.txt"),
                 num_iteration=m.best_iteration)
    with open(SHIP_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(artifact, f)
    (SHIP_DIR / "features.json").write_text(json.dumps(c["feats"]))
    (SHIP_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("shipped %s calibrator for %s -> %s", proc, selected_model,
             SHIP_DIR)
    return meta


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report() -> None:
    hl = json.loads(JSON_HL.read_text())
    sd = json.loads(JSON_SEEDS.read_text())
    cal = json.loads(JSON_CAL.read_text()) if JSON_CAL.exists() else None
    lines = ["# Phase 2 study — val 2023 (pre-registered rules)",
             "\n## Half-life curve (3 seeds 42-44, base features, "
             "production config)",
             "\n| half-life (d) | mean val logloss (sd) | mean AUC | eceT | q5 |",
             "|---|---|---|---|---|"]
    for k, r in hl["curve"].items():
        m = r["mean"]
        lines.append(f"| {k} | {m['logloss']:.5f} ({m['logloss_sd']:.5f}) | "
                     f"{m['auc']:.4f} | {m['ece_top']:.5f} | "
                     f"{m['q5_overshoot']:.4f} |")
    lines.append(f"\n**Best half-life: {hl['best_hl']}**")

    lines += ["\n## Seed study (10 seeds 110-119)",
              "\n| config | n_feat | HL | mean logloss | mean AUC | eceT | q5 |",
              "|---|---|---|---|---|---|---|"]
    for n, r in sd["configs"].items():
        m = r["mean"]
        lines.append(f"| {n} | {r['n_features']} | {r['hl']} | "
                     f"{m['logloss']:.5f} | {m['auc']:.4f} | "
                     f"{m['ece_top']:.5f} | {m['q5_overshoot']:.4f} |")
    lines += ["\n| config | mean gap vs base | SE | gap/SE | passes |",
              "|---|---|---|---|---|"]
    for n, st in sd["stats"].items():
        lines.append(f"| {n} | {st['mean_gap']:+.5f} | {st['se_paired']:.5f} "
                     f"| {st['gap_over_se']:.1f}x | **{st['passes']}** |")
    lines.append(f"\n**Axes 1-2 DECISION: {sd['decision']['selected']}** — "
                 f"{sd['decision']['why']}")
    lines.append("\n### Per-seed val logloss\n")
    lines.append("| seed | " + " | ".join(sd["configs"]) + " |")
    lines.append("|---|" + "---|" * len(sd["configs"]))
    for i, seed in enumerate(sd["seeds"]):
        row = [f"{sd['configs'][n]['per_seed'][i]['logloss']:.5f}"
               for n in sd["configs"]]
        lines.append(f"| {seed} | " + " | ".join(row) + " |")

    if cal:
        lines.append("\n## Calibration repair (5-fold date-block cross-fit "
                     "within val, held-out pooled)")
        for mname, mres in cal["models"].items():
            lines.append(f"\n### model: {mname} (raw val logloss "
                         f"{mres['raw_val_logloss']:.5f})\n")
            lines.append("| procedure | logloss | ECE | top-decile ECE | "
                         "q5 overshoot |")
            lines.append("|---|---|---|---|---|")
            for n, r in mres["candidates"].items():
                lines.append(f"| {n} | {r['logloss']:.5f} | {r['ece']:.5f} | "
                             f"{r['ece_top']:.5f} | {r['q5_overshoot']:.4f} |")
            lines.append(f"\n**Selected: {mres['selected_procedure']}**")
    REPORT_MD.write_text("\n".join(lines))
    log.info("wrote %s", REPORT_MD)


@app.command()
def main(stage: str = typer.Option("all", "--stage")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if stage in ("halflife", "all"):
        run_halflife()
    if stage in ("seeds", "all"):
        run_seeds()
    if stage in ("calib", "all"):
        run_calib()
    if stage in ("ship",):
        run_ship()
    if stage in ("report", "all"):
        write_report()


if __name__ == "__main__":
    app()
