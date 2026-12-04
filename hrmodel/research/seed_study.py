"""Amendment 1 seed study — the single amended deciding run.

Protocol (recorded verbatim in OVERNIGHT_REPORT.md before this ran):
10 fresh seeds (100..109) on exactly three configurations —
base(491), base+A+B8 (leave-C-out), full +C+A+B8 — same production
params, early stop on val hr_binary, diagnostics on raw val
predictions. Decision applied mechanically:

    select argmin mean val logloss iff
      (i)  mean gap vs base >= 0.0002 AND gap >= 2.5 * SE(paired
           per-seed differences, ddof=1, /sqrt(10)), and
      (ii) NOT (top-decile ECE worse AND val-Q5 overshoot worse
           than base means).
    else proceed with base(491).

Output: ``data/reports/seed_study.md`` + ``.json``.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import typer

from hrmodel import config
from hrmodel.research.ablation import (
    MODEL_DIR,
    _val_market,
    fit_rung,
    group_b_cols,
    load_research_frame,
)

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

SEEDS10 = tuple(range(100, 110))
GAP_GATE = 0.0002
SE_MULT = 2.5

REPORT_MD = config.REPORTS_DIR / "seed_study.md"
REPORT_JSON = config.REPORTS_DIR / "seed_study.json"


def run() -> dict:
    params = json.loads(
        (MODEL_DIR / "ablation_alpha1" / "meta.json").read_text())["params"]
    df, groups = load_research_frame()
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    va = df[df["season"] == config.VAL_SEASON]
    market = _val_market()

    base = groups["base"]
    configs = {
        "base": base,
        "base+A+B8": base + groups["A"] + group_b_cols(8),
        "+C+A+B8": base + groups["C"] + groups["A"] + group_b_cols(8),
    }
    results = {}
    for name, feats in configs.items():
        log.info("config %s: %d features, %d seeds", name, len(feats),
                 len(SEEDS10))
        results[name] = fit_rung(tr, va, feats, params, market, seeds=SEEDS10)

    base_ll = np.array([s["logloss"] for s in results["base"]["per_seed"]])
    decision = {"selected": "base", "why": "no configuration passed both gates"}
    stats = {}
    for name in ("base+A+B8", "+C+A+B8"):
        ll = np.array([s["logloss"] for s in results[name]["per_seed"]])
        diffs = ll - base_ll                     # paired by seed
        gap = float(-diffs.mean())               # positive = improvement
        se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
        m = results[name]["mean"]
        b = results["base"]["mean"]
        both_worse = (m["ece_top"] > b["ece_top"]
                      and m["q5_overshoot"] > b["q5_overshoot"])
        passes = gap >= GAP_GATE and gap >= SE_MULT * se and not both_worse
        stats[name] = {"mean_gap": gap, "se_paired": se,
                       "gap_over_se": gap / se if se > 0 else float("inf"),
                       "both_diagnostics_worse": bool(both_worse),
                       "passes": bool(passes)}
        log.info("%s: gap %+.5f, SE %.5f (%.1fx), both-worse %s -> %s",
                 name, gap, se, gap / se if se else float("nan"), both_worse,
                 "PASS" if passes else "FAIL")

    passing = {n: s for n, s in stats.items() if s["passes"]}
    if passing:
        sel = min(passing, key=lambda n: results[n]["mean"]["logloss"])
        decision = {"selected": sel,
                    "why": (f"best mean val logloss among passing configs; "
                            f"gap {stats[sel]['mean_gap']:+.5f} >= {GAP_GATE} "
                            f"and {stats[sel]['gap_over_se']:.1f}x SE >= {SE_MULT}x")}
    log.info("DECISION: %s (%s)", decision["selected"], decision["why"])

    summary = {"seeds": list(SEEDS10), "gap_gate": GAP_GATE,
               "se_mult": SE_MULT, "params": params,
               "configs": {n: {"n_features": r["n_features"],
                               "mean": r["mean"], "per_seed": r["per_seed"]}
                           for n, r in results.items()},
               "stats": stats, "decision": decision}
    _write(summary)
    return summary


def _write(s: dict) -> None:
    lines = [
        "# Amendment 1 seed study — 10 fresh seeds (100..109), val 2023",
        "\n| config | n_feat | mean logloss | mean AUC | mean eceT | mean q5 |",
        "|---|---|---|---|---|---|",
    ]
    for n, r in s["configs"].items():
        m = r["mean"]
        lines.append(f"| {n} | {r['n_features']} | {m['logloss']:.5f} | "
                     f"{m['auc']:.4f} | {m['ece_top']:.5f} | "
                     f"{m['q5_overshoot']:.4f} |")
    lines += ["\n## Paired gaps vs base\n",
              "| config | mean gap (imp.) | SE(paired) | gap/SE | both diag worse | passes |",
              "|---|---|---|---|---|---|"]
    for n, st in s["stats"].items():
        lines.append(f"| {n} | {st['mean_gap']:+.5f} | {st['se_paired']:.5f} | "
                     f"{st['gap_over_se']:.1f}x | {st['both_diagnostics_worse']} | "
                     f"**{st['passes']}** |")
    lines.append(f"\n## DECISION: **{s['decision']['selected']}** — "
                 f"{s['decision']['why']}")
    lines.append("\n## Per-seed val logloss\n")
    lines.append("| seed | " + " | ".join(s["configs"]) + " |")
    lines.append("|---|" + "---|" * len(s["configs"]))
    for i, seed in enumerate(s["seeds"]):
        row = [f"{s['configs'][n]['per_seed'][i]['logloss']:.5f}"
               for n in s["configs"]]
        lines.append(f"| {seed} | " + " | ".join(row) + " |")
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
