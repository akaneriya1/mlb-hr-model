"""Phase 1 decision bootstrap — paired, blocked by game date (pre-registered).

Analysis of the COMPLETED frozen-test pass, not a new evaluation: both
frozen artifacts (production configuration = ablation_alpha1 + its val
calibrator, exactly as Stage 9 / market step 4 scored it; candidate =
the persisted ensemble) are re-scored to reproduce the already-reported
predictions, and the reproduction is asserted against the reported
numbers (prod 0.34729, candidate 0.34718) before any resampling.

Bootstrap: resample game DATES with replacement (outcomes within a day
are correlated — same weather, parks, slates), 10,000 resamples, both
models evaluated on the SAME resample (paired). Reported: 95% CIs on
d = candidate - production for log loss, Brier, AUC, and top-5/10/20
daily hit rates.

Pre-registered rule: PROMOTE iff the dlogloss 95% CI excludes zero in
the candidate's favor (CI upper < 0). Top-K deltas are reported, not
gates. Otherwise SHELVE.

Implementation notes (fixed before running): log loss / Brier / top-K
decompose by date, so per-date sums are precomputed and resamples are
weighted sums (exact). AUC does not decompose; it is computed per
resample with date-multiplicity sample weights via a sorted
rank-sum (midranks for ties — equivalent to sklearn's weighted AUC).
"""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.research.ensemble import CAND_DIR
from hrmodel.research.final_eval import candidate_predict, load_frame
from hrmodel.model.train import MODEL_DIR, load_model

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

N_BOOT = 10_000
SEED = config.RANDOM_SEED
REPORT_JSON = config.REPORTS_DIR / "decision_bootstrap.json"
REPORTED_PROD_LL = 0.34729
REPORTED_CAND_LL = 0.34718


def weighted_auc(y: np.ndarray, order: np.ndarray, ranks: np.ndarray,
                 w: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC given a fixed prediction ordering.

    ``order``: argsort of predictions (ascending); ``ranks`` unused slot
    kept for signature clarity. Ties are handled by averaging within
    equal-prediction groups via precomputed group ids passed in
    ``ranks`` (group id per sorted position).
    """
    ys = y[order]
    ws = w[order]
    gid = ranks  # group id per sorted position (ties share a group)
    # weight of negatives strictly below each group + half of own group
    wneg = ws * (1 - ys)
    wpos = ws * ys
    grp_neg = np.bincount(gid, weights=wneg)
    grp_pos = np.bincount(gid, weights=wpos)
    cum_neg_below = np.concatenate([[0.0], np.cumsum(grp_neg)[:-1]])
    contrib = grp_pos * (cum_neg_below + 0.5 * grp_neg)
    tot_pos = grp_pos.sum()
    tot_neg = grp_neg.sum()
    if tot_pos == 0 or tot_neg == 0:
        return np.nan
    return float(contrib.sum() / (tot_pos * tot_neg))


def _prep_auc(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    gid = np.concatenate([[0], np.cumsum(ps[1:] != ps[:-1])]).astype(np.int64)
    return order, gid


def run() -> dict:
    te = load_frame([s for s in config.TEST_SEASONS])
    y = te["hr_binary"].to_numpy(float)
    dates = te["official_date"].to_numpy()

    # production configuration, scored exactly as Stage 9 did
    model, iso, feats, _ = load_model("ablation_alpha1")
    for c in feats:
        if c not in te.columns:
            te[c] = np.nan
    p_prod = iso.predict(model.predict(te[feats]))
    _, p_cand = candidate_predict(te)

    def ll(p):
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())

    ll_prod, ll_cand = ll(p_prod), ll(p_cand)
    log.info("reproduction: prod ll %.5f (reported %.5f), cand ll %.5f "
             "(reported %.5f)", ll_prod, REPORTED_PROD_LL, ll_cand,
             REPORTED_CAND_LL)
    assert abs(ll_prod - REPORTED_PROD_LL) < 5e-5, "production not reproduced"
    assert abs(ll_cand - REPORTED_CAND_LL) < 5e-5, "candidate not reproduced"

    # ---------- per-date decompositions (exact for ll/brier/topK) ----------
    udates, date_idx = np.unique(dates, return_inverse=True)
    D = len(udates)
    n_per_date = np.bincount(date_idx, minlength=D).astype(float)

    stats = {}
    for name, p in (("prod", p_prod), ("cand", p_cand)):
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        ll_rows = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        br_rows = (pc - y) ** 2
        stats[name] = {
            "ll_sum": np.bincount(date_idx, weights=ll_rows, minlength=D),
            "br_sum": np.bincount(date_idx, weights=br_rows, minlength=D),
        }
        for k in (5, 10, 20):
            hits = np.zeros(D)
            cnt = np.zeros(D)
            df = pd.DataFrame({"d": date_idx, "p": p, "y": y})
            top = (df.sort_values(["d", "p"], ascending=[True, False])
                   .groupby("d").head(k))
            g = top.groupby("d")["y"].agg(["sum", "size"])
            hits[g.index.to_numpy()] = g["sum"].to_numpy()
            cnt[g.index.to_numpy()] = g["size"].to_numpy()
            stats[name][f"top{k}_hits"] = hits
            stats[name][f"top{k}_cnt"] = cnt

    prep = {name: _prep_auc(p) for name, p in
            (("prod", p_prod), ("cand", p_cand))}
    preds = {"prod": p_prod, "cand": p_cand}

    rng = np.random.RandomState(SEED)
    deltas = {m: np.empty(N_BOOT) for m in
              ("logloss", "brier", "auc", "top5", "top10", "top20")}
    for b in range(N_BOOT):
        mult = np.bincount(rng.randint(0, D, size=D), minlength=D).astype(float)
        n_tot = float(mult @ n_per_date)
        vals = {}
        for name in ("prod", "cand"):
            s = stats[name]
            vals[name] = {
                "logloss": float(mult @ s["ll_sum"]) / n_tot,
                "brier": float(mult @ s["br_sum"]) / n_tot,
            }
            for k in (5, 10, 20):
                vals[name][f"top{k}"] = (float(mult @ s[f"top{k}_hits"])
                                         / max(float(mult @ s[f"top{k}_cnt"]), 1.0))
        w = mult[date_idx]
        for name in ("prod", "cand"):
            order, gid = prep[name]
            vals[name]["auc"] = weighted_auc(y, order, gid, w)
        for m in deltas:
            deltas[m][b] = vals["cand"][m] - vals["prod"][m]
        if (b + 1) % 1000 == 0:
            log.info("bootstrap %d/%d", b + 1, N_BOOT)

    out = {"n_boot": N_BOOT, "n_dates": int(D), "seed": SEED,
           "point": {}, "ci95": {}, "reproduction": {
               "prod_logloss": ll_prod, "cand_logloss": ll_cand}}
    for m, d in deltas.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["point"][m] = float(d.mean())
        out["ci95"][m] = [float(lo), float(hi)]
        log.info("delta %s: mean %+.5f, 95%% CI [%+.5f, %+.5f]",
                 m, d.mean(), lo, hi)
    promote = out["ci95"]["logloss"][1] < 0.0
    out["decision"] = "PROMOTE" if promote else "SHELVE"
    log.info("DECISION (mechanical): %s (dlogloss CI %s)", out["decision"],
             out["ci95"]["logloss"])
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(out, indent=1))
    return out


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(), indent=1))


if __name__ == "__main__":
    app()
