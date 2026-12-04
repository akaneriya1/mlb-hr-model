"""Phase 4 two-track studies. All rules pre-registered in
OVERNIGHT_REPORT.md before any run.

Track 1 (``track1``): classic split — train <= 2022, val 2023. 10 seeds
110..119, production config, on base(491) / base+T / base+G / base+T+G /
base+T+G+P2. Selection: best mean val logloss iff >= 0.0002 better than
base AND >= 2.5x SE of the paired per-seed differences; tie-break toward
fewer groups when a simpler passing config is within 0.0001.

Track 2 (``track2``): forward split — train <= 2025 (CONSUMES the old
frozen test for these models only, documented), val = 2026 March-July.
Same 10 seeds and rule on track2-base(491) / +A3 / +W2 / +A3+W2, each
compared to track2-base. The rookie/thin-history slice (< 200 career MLB
BBE at prediction time, from ``a3_mlb_bbe_n``) is reported separately
per config.

Diagnostics on RAW val predictions (top-decile ECE, Q5 overshoot vs the
odds archive's closing consensus) via the Phase 1/2 machinery.

Outputs: ``data/reports/phase4_track{1,2}.json`` + ``phase4_study.md``.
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
from hrmodel.build.phase4_track1 import (
    FEATURE_COLS as T1_ALL,
    G_COLS,
    P2_COLS,
    T_COLS,
    track1_path,
)
from hrmodel.build.phase4_track2 import A3_COLS, W2_COLS, track2_path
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

SEEDS = tuple(range(110, 120))
GAP_GATE = 0.0002
SE_MULT = 2.5
SIMPLER_TIE = 0.0001
ROOKIE_BBE = 200.0
VAL2_START, VAL2_END = "2026-03-01", "2026-07-31"

JSON_T1 = config.REPORTS_DIR / "phase4_track1.json"
JSON_T2 = config.REPORTS_DIR / "phase4_track2.json"
REPORT_MD = config.REPORTS_DIR / "phase4_study.md"


def _base_feats() -> list[str]:
    return json.loads(
        (MODEL_DIR / "ablation_alpha1" / "features.json").read_text())


def _params() -> dict:
    return json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]


def _load(track: int, last_season: int) -> pd.DataFrame:
    path_fn = track1_path if track == 1 else track2_path
    frames = []
    for s in range(config.SLATE_FIRST_SEASON, last_season + 1):
        if not slate_path(s).exists():
            continue
        df = pd.read_parquet(slate_path(s))
        p = path_fn(s)
        if not p.exists():
            raise FileNotFoundError(f"phase4 side-table missing: {p}")
        side = pd.read_parquet(p)
        n0 = len(df)
        df = df.merge(side, on=["batter", "game_pk"], how="left",
                      validate="one_to_one")
        assert len(df) == n0, f"phase4 join changed row count, season {s}"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def fit_study(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str],
              params: dict, market: pd.DataFrame,
              rookie_mask: np.ndarray | None = None) -> dict:
    """10-seed fits; per-seed val metrics + optional rookie-slice metrics."""
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    per_seed = []
    for seed in SEEDS:
        p = {**BASE_PARAMS, **params, "seed": seed, "bagging_seed": seed,
             "feature_fraction_seed": seed, "data_random_seed": seed}
        dtr = lgb.Dataset(tr[feats], label=y_tr)
        dva = lgb.Dataset(va[feats], label=y_va, reference=dtr)
        m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOP,
                                                    verbose=False)])
        pred = m.predict(va[feats], num_iteration=m.best_iteration)
        ll = float(log_loss(y_va, np.clip(pred, 1e-6, 1 - 1e-6)))
        auc = float(roc_auc_score(y_va, pred))
        _, ece_top = _ece_report(y_va, pred)
        q5, n_join = q5_overshoot(va, pred, market)
        rec = {"seed": seed, "logloss": ll, "auc": auc, "ece_top": ece_top,
               "q5_overshoot": q5, "best_iter": int(m.best_iteration),
               "n_market_join": n_join}
        if rookie_mask is not None and rookie_mask.sum() > 100:
            yr = y_va[rookie_mask]
            pr = pred[rookie_mask]
            rec["rookie_logloss"] = float(
                log_loss(yr, np.clip(pr, 1e-6, 1 - 1e-6)))
            rec["rookie_auc"] = float(roc_auc_score(yr, pr))
            rec["rookie_gap"] = float(pr.mean() - yr.mean())
        per_seed.append(rec)
        log.info("  seed %d: ll %.5f auc %.4f eceT %.5f q5 %.4f%s",
                 seed, ll, auc, ece_top, q5,
                 f" rk_ll {rec.get('rookie_logloss', float('nan')):.5f}"
                 if rookie_mask is not None else "")
    keys = [k for k in per_seed[0] if k not in ("seed", "best_iter",
                                                "n_market_join")]
    mean = {k: float(np.mean([s[k] for s in per_seed])) for k in keys}
    mean["logloss_sd"] = float(np.std([s["logloss"] for s in per_seed]))
    return {"mean": mean, "per_seed": per_seed, "n_features": len(feats)}


def _decide(results: dict[str, dict], cfgs: dict[str, dict],
            base_name: str) -> dict:
    base_ll = np.array([s["logloss"]
                        for s in results[base_name]["per_seed"]])
    stats = {}
    for name in cfgs:
        if name == base_name:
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
        return {"selected": base_name,
                "why": "no configuration passed both gates", "stats": stats}
    argmin = min(passing, key=lambda n: results[n]["mean"]["logloss"])
    selected, why = argmin, "best mean val logloss among passing configs"
    for n in passing:
        if (stats[n]["complexity"] < stats[argmin]["complexity"]
                and results[n]["mean"]["logloss"]
                - results[argmin]["mean"]["logloss"] < SIMPLER_TIE):
            selected = n
            why = (f"simpler passing config within {SIMPLER_TIE} of the "
                   f"argmin ({argmin})")
    return {"selected": selected, "why": why, "stats": stats}


# ---------------------------------------------------------------------------
# Track 1
# ---------------------------------------------------------------------------
def run_track1() -> dict:
    params = _params()
    base = _base_feats()
    df = _load(1, config.VAL_SEASON)
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    market = _val_market()
    log.info("track1: %d train / %d val rows", len(tr), len(va))
    cfgs = {
        "base": {"feats": base, "complexity": 0},
        "base+T": {"feats": base + T_COLS, "complexity": 1},
        "base+G": {"feats": base + G_COLS, "complexity": 1},
        "base+T+G": {"feats": base + T_COLS + G_COLS, "complexity": 2},
        "base+T+G+P2": {"feats": base + T_COLS + G_COLS + P2_COLS,
                        "complexity": 3},
    }
    results = {}
    for name, c in cfgs.items():
        log.info("track1 config %s: %d feats", name, len(c["feats"]))
        results[name] = fit_study(tr, va, c["feats"], params, market)
    decision = _decide(results, cfgs, "base")
    log.info("TRACK1 DECISION: %s (%s)", decision["selected"],
             decision["why"])
    out = {"seeds": list(SEEDS), "gap_gate": GAP_GATE, "se_mult": SE_MULT,
           "simpler_tie": SIMPLER_TIE,
           "configs": {n: {"n_features": r["n_features"], "mean": r["mean"],
                           "per_seed": r["per_seed"]}
                       for n, r in results.items()},
           "decision": decision}
    JSON_T1.parent.mkdir(parents=True, exist_ok=True)
    JSON_T1.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Track 2
# ---------------------------------------------------------------------------
def run_track2() -> dict:
    params = _params()
    base = _base_feats()
    df = _load(2, config.current_season())
    dates = df["official_date"]
    tr = df[df["season"] <= 2025]
    va = df[(df["season"] == 2026)
            & (dates >= VAL2_START) & (dates <= VAL2_END)]
    market = _val_market()
    rookie_mask = (va["a3_mlb_bbe_n"] < ROOKIE_BBE).to_numpy()
    log.info("track2: %d train / %d val rows (%d rookie rows, %.3f HR rate)",
             len(tr), len(va), int(rookie_mask.sum()),
             float(va.loc[rookie_mask, "hr_binary"].mean()))
    cfgs = {
        "track2-base": {"feats": base, "complexity": 0},
        "+A3": {"feats": base + A3_COLS, "complexity": 1},
        "+W2": {"feats": base + W2_COLS, "complexity": 1},
        "+A3+W2": {"feats": base + A3_COLS + W2_COLS, "complexity": 2},
    }
    results = {}
    for name, c in cfgs.items():
        log.info("track2 config %s: %d feats", name, len(c["feats"]))
        results[name] = fit_study(tr, va, c["feats"], params, market,
                                  rookie_mask=rookie_mask)
    decision = _decide(results, cfgs, "track2-base")
    log.info("TRACK2 DECISION: %s (%s)", decision["selected"],
             decision["why"])
    out = {"seeds": list(SEEDS), "gap_gate": GAP_GATE, "se_mult": SE_MULT,
           "simpler_tie": SIMPLER_TIE, "val_window": [VAL2_START, VAL2_END],
           "n_rookie_rows": int(rookie_mask.sum()),
           "configs": {n: {"n_features": r["n_features"], "mean": r["mean"],
                           "per_seed": r["per_seed"]}
                       for n, r in results.items()},
           "decision": decision}
    JSON_T2.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report() -> None:
    lines = ["# Phase 4 two-track study (pre-registered rules)"]
    for track, path in ((1, JSON_T1), (2, JSON_T2)):
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        lines.append(f"\n## Track {track}"
                     + ("" if track == 1 else
                        f" (val {d['val_window'][0]}..{d['val_window'][1]}, "
                        f"{d['n_rookie_rows']} rookie rows)"))
        hdr = "| config | n_feat | mean logloss | mean AUC | eceT | q5 |"
        cols = ["logloss", "auc", "ece_top", "q5_overshoot"]
        if track == 2:
            hdr += " rookie ll | rookie AUC | rookie gap |"
            cols += ["rookie_logloss", "rookie_auc", "rookie_gap"]
        lines += [f"\n{hdr}", "|---|" + "---|" * (len(cols) + 1)]
        for n, r in d["configs"].items():
            m = r["mean"]
            row = f"| {n} | {r['n_features']} |"
            for c in cols:
                v = m.get(c)
                row += f" {v:.5f} |" if v is not None else " — |"
            lines.append(row)
        lines += ["\n| config | mean gap vs base | SE | gap/SE | passes |",
                  "|---|---|---|---|---|"]
        for n, st in d["decision"]["stats"].items():
            lines.append(
                f"| {n} | {st['mean_gap']:+.5f} | {st['se_paired']:.5f} | "
                f"{st['gap_over_se']:.1f}x | **{st['passes']}** |")
        lines.append(f"\n**Track {track} DECISION: "
                     f"{d['decision']['selected']}** — "
                     f"{d['decision']['why']}")
        lines.append("\n### Per-seed val logloss\n")
        names = list(d["configs"])
        lines.append("| seed | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for i, seed in enumerate(d["seeds"]):
            row = [f"{d['configs'][n]['per_seed'][i]['logloss']:.5f}"
                   for n in names]
            lines.append(f"| {seed} | " + " | ".join(row) + " |")
    REPORT_MD.write_text("\n".join(lines))
    log.info("wrote %s", REPORT_MD)


@app.command()
def main(stage: str = typer.Option("all", "--stage")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if stage in ("track1", "all"):
        run_track1()
    if stage in ("track2", "all"):
        run_track2()
    if stage in ("report", "all"):
        write_report()


if __name__ == "__main__":
    app()
