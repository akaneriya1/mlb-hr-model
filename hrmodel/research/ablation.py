"""Pre-registered ablation ladder for the Phase 1 research feature groups.

Everything here runs on TRAIN (<=2022) + VAL (2023) only — frozen test is
never loaded. The base feature set is the production model's canonical
491-column list (``ablation_alpha1/features.json``); research groups are
side-tables joined by (batter, game_pk):

- C = ``build/extras.py``   (air density, TTO exposure, league HR/BBE)
- A = ``build/stuff.py``    (physics-only stuff model aggregates)
- B = ``build/embed.py``    (batter x pitch-shape embeddings, rank r
                             tuned on val within the rung)

Ladder (pre-registered in OVERNIGHT_REPORT.md before any results):
``base -> +C -> +C+A -> +C+A+B(r in {4,8,16})``, then leave-one-out for
each KEPT group. Every rung = 3 seeds of the production config
(``97a4a8501759``, alpha=1.0 binary label, cross-entropy objective),
early-stopped on val hr_binary; the keep rule is applied to the MEAN of
per-seed val metrics:

    KEEP iff  d(logloss) <= -0.0003   (vs the previous surviving rung)
        OR    (top-decile ECE improves AND val-Q5 overshoot improves
               AND logloss does not regress).

Diagnostics are computed on RAW (uncalibrated) val predictions:
- top-decile ECE: |mean(p) - mean(y)| in the top prediction decile
  (same definition as production's ``_ece_report``).
- val-Q5 overshoot: join val predictions to the 2023 odds archive
  (closing de-vigged consensus, May 3+ coverage), bucket by
  logit(p_model) - logit(p_market) quintiles, and report
  mean(p_model) - realized HR rate in Q5 (the model>>market bucket).

Output: ``data/reports/research_ablation.md`` + ``.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import log_loss, roc_auc_score

from hrmodel import config
from hrmodel.research.embed import RANKS, embed_feats_path
from hrmodel.research.extras import FEATURE_COLS as EXTRAS_COLS
from hrmodel.research.extras import extras_path
from hrmodel.build.slate import slate_path
from hrmodel.research.stuff import stuff_feats_path
from hrmodel.model.production import _ece_report
from hrmodel.model.train import BASE_PARAMS, MODEL_DIR

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_MD = config.REPORTS_DIR / "research_ablation.md"
REPORT_JSON = config.REPORTS_DIR / "research_ablation.json"
IMPLIED_PATH = config.INTERIM_DIR / "market" / "implied.parquet"

SEEDS = (42, 43, 44)
MAX_ROUNDS = 3000
EARLY_STOP = 100
LL_GATE = 0.0003          # pre-registered keep threshold on mean val logloss
KEY = ["batter", "game_pk"]


def group_b_cols(r: int) -> list[str]:
    return ([f"emb_w_{j}" for j in range(r)] + [f"emb_x_{j}" for j in range(r)]
            + [f"embfit_{m}_r{r}_{t}" for m in ("w", "x") for t in ("st", "pen")]
            + ["emb_thin"])


def load_research_frame() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Slate 2016..VAL joined with all three research side-tables."""
    seasons = [s for s in range(config.SLATE_FIRST_SEASON, config.VAL_SEASON + 1)
               if slate_path(s).exists()]
    frames = []
    for s in seasons:
        df = pd.read_parquet(slate_path(s))
        for path_fn in (extras_path, stuff_feats_path, embed_feats_path):
            p = path_fn(s)
            if not p.exists():
                raise FileNotFoundError(f"research side-table missing: {p}")
            side = pd.read_parquet(p)
            n0 = len(df)
            df = df.merge(side, on=KEY, how="left", validate="one_to_one")
            assert len(df) == n0, f"join changed row count for season {s}"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    base_feats = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "features.json").read_text())
    missing = [c for c in base_feats if c not in df.columns]
    assert not missing, f"base features missing from slate: {missing[:5]}"
    stuff_cols = [c for c in pd.read_parquet(
        stuff_feats_path(config.VAL_SEASON)).columns if c not in KEY]
    groups = {"C": list(EXTRAS_COLS), "A": stuff_cols}
    for r in RANKS:
        groups[f"B{r}"] = group_b_cols(r)
    return df, {"base": base_feats, **groups}


def _val_market() -> pd.DataFrame:
    imp = pd.read_parquet(IMPLIED_PATH)
    close = imp[imp["snapshot"] == "closing"][
        ["game_pk", "batter_id", "implied_prob"]].rename(
        columns={"batter_id": "batter"})
    return close.drop_duplicates(["game_pk", "batter"])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.005, 0.6)
    return np.log(p / (1 - p))


def q5_overshoot(va: pd.DataFrame, pred: np.ndarray,
                 market: pd.DataFrame) -> tuple[float, int]:
    j = va[["game_pk", "batter", "hr_binary"]].copy()
    j["p_model"] = pred
    j = j.merge(market, on=["game_pk", "batter"], how="inner")
    j = j.dropna(subset=["implied_prob"])
    div = _logit(j["p_model"].to_numpy()) - _logit(j["implied_prob"].to_numpy())
    j["bucket"] = pd.qcut(div, 5, labels=False)
    q5 = j[j["bucket"] == 4]
    return float(q5["p_model"].mean() - q5["hr_binary"].mean()), len(j)


def fit_rung(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str],
             params: dict, market: pd.DataFrame,
             seeds: tuple[int, ...] = SEEDS) -> dict:
    y_tr = tr["hr_binary"].astype(float).to_numpy()
    y_va = va["hr_binary"].astype(float).to_numpy()
    per_seed = []
    for seed in seeds:
        p = {**BASE_PARAMS, **params, "seed": seed,
             "bagging_seed": seed, "feature_fraction_seed": seed,
             "data_random_seed": seed}
        dtr = lgb.Dataset(tr[feats], label=y_tr)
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


def run() -> dict:
    params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]
    df, groups = load_research_frame()
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    market = _val_market()
    log.info("ladder: %d train / %d val rows; base %d features",
             len(tr), len(va), len(groups["base"]))

    results: dict[str, dict] = {}
    cache: dict[frozenset, dict] = {}

    def rung(name: str, feats: list[str]) -> dict:
        key = frozenset(feats)
        if key in cache:
            results[name] = cache[key]
            log.info("rung %s: cached (%d features)", name, len(feats))
            return cache[key]
        log.info("rung %s: %d features", name, len(feats))
        res = fit_rung(tr, va, feats, params, market)
        results[name] = res
        cache[key] = res
        return res

    base = groups["base"]
    rung("base", base)
    rung("+C", base + groups["C"])
    rung("+C+A", base + groups["C"] + groups["A"])
    b_rungs = {}
    for r in RANKS:
        b_rungs[r] = rung(f"+C+A+B{r}",
                          base + groups["C"] + groups["A"] + groups[f"B{r}"])
    best_r = min(b_rungs, key=lambda r: b_rungs[r]["mean"]["logloss"])
    log.info("best embedding rank on val: r=%d", best_r)

    # keep decisions vs the previous SURVIVING rung (pre-registered rule)
    def keep(cur: dict, prev: dict) -> tuple[bool, str]:
        d_ll = cur["mean"]["logloss"] - prev["mean"]["logloss"]
        if d_ll <= -LL_GATE:
            return True, f"logloss {d_ll:+.5f} <= -{LL_GATE}"
        both = (cur["mean"]["ece_top"] < prev["mean"]["ece_top"]
                and cur["mean"]["q5_overshoot"] < prev["mean"]["q5_overshoot"])
        if both and d_ll <= 0:
            return True, ("both diagnostics improve, no logloss regression "
                          f"({d_ll:+.5f})")
        return False, f"logloss {d_ll:+.5f}, gate missed"

    decisions: dict[str, dict] = {}
    kept: list[str] = []
    prev_res = results["base"]
    prev_feats = list(base)
    for gname, cols_key in (("C", "C"), ("A", "A"), ("B", f"B{best_r}")):
        cur_feats = prev_feats + groups[cols_key]
        # if every earlier group was kept this equals the cumulative ladder
        # rung and the frozenset cache returns it without refitting
        cur_res = rung(f"base+{'+'.join(kept + [gname])}", cur_feats)
        k, why = keep(cur_res, prev_res)
        decisions[gname] = {"kept": k, "why": why,
                            "rank": best_r if gname == "B" else None}
        if k:
            kept.append(gname)
            prev_res = cur_res
            prev_feats = cur_feats
        log.info("decision %s: %s (%s)", gname, "KEEP" if k else "DROP", why)

    # leave-one-out from the final kept set
    loo = {}
    if len(kept) >= 2:
        kept_cols = {g: groups[f"B{best_r}"] if g == "B" else groups[g]
                     for g in kept}
        for g in kept:
            feats = list(base)
            for o in kept:
                if o != g:
                    feats += kept_cols[o]
            loo[f"kept-minus-{g}"] = rung(f"LOO -{g}", feats)

    summary = {
        "params": params, "seeds": list(SEEDS), "ll_gate": LL_GATE,
        "best_embed_rank": int(best_r),
        "rungs": {k: {"mean": v["mean"], "n_features": v["n_features"],
                      "per_seed": v["per_seed"]}
                  for k, v in results.items()},
        "decisions": decisions, "kept": kept,
    }
    _write_report(summary)
    return summary


def _write_report(s: dict) -> None:
    lines = [
        "# Phase 1 research ablation ladder — val 2023 (pre-registered)",
        f"\nConfig: production params {s['params']}, alpha=1.0, 3 seeds "
        f"{s['seeds']}, early stop on val hr_binary. Diagnostics on RAW val "
        "predictions; Q5 overshoot vs 2023 closing consensus (May 3+).",
        f"\nKeep rule: mean val logloss improves by >= {s['ll_gate']}, OR both "
        "top-decile ECE and Q5 overshoot improve with no logloss regression.",
        "\n| rung | n_feat | val logloss (sd) | val AUC | top-decile ECE | "
        "val-Q5 overshoot |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in s["rungs"].items():
        m = r["mean"]
        lines.append(
            f"| {name} | {r['n_features']} | {m['logloss']:.5f} "
            f"({m['logloss_sd']:.5f}) | {m['auc']:.4f} | {m['ece_top']:.5f} | "
            f"{m['q5_overshoot']:.4f} |")
    lines.append(f"\nBest embedding rank on val: r={s['best_embed_rank']}")
    lines.append("\n## Keep/drop decisions\n")
    for g, d in s["decisions"].items():
        lines.append(f"- **{g}**: {'KEEP' if d['kept'] else 'DROP'} — {d['why']}"
                     + (f" (rank {d['rank']})" if d.get("rank") else ""))
    lines.append(f"\nFinal kept set: {s['kept'] or 'none'}")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines))
    REPORT_JSON.write_text(json.dumps(s, indent=1))
    log.info("wrote %s", REPORT_MD)


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    app()
