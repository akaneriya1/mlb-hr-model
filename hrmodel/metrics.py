"""Canonical evaluation metrics — the one implementation used everywhere.

Consolidated 2026-12 from copies that had drifted apart across
model/evaluate.py, model/production.py, model/calibration.py,
model/hybrid.py, market/clv_eval.py, postmortem.py and the research
evaluation scripts. Each function is a verbatim lift of the
implementation that produced the recorded reports, so every historical
number reproduces bit-for-bit. The old names remain importable from
their original modules as aliases.

Conventions
-----------
- ``y`` is the binary outcome (``hr_binary``); ``p`` a probability.
- Probabilities are clipped to [1e-6, 1 - 1e-6] before log loss.
- ECE uses 10 *quantile* bins (equal row counts), the convention all
  reports use; "top-decile ECE" is |mean p - mean y| in the highest bin.
- Two day-block bootstraps exist on purpose (different RNG streams, same
  statistic): ``paired_date_block_bootstrap`` is the promotion-gate
  machinery (RandomState(42), multinomial day weights, 10k resamples);
  ``day_block_ratio_ci`` is the lighter ratio-of-sums CI used by the
  postmortem and the hybrid evaluation (default_rng(42)).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def clip_probs(p, eps: float = EPS) -> np.ndarray:
    return np.clip(np.asarray(p, float), eps, 1 - eps)


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-row log loss with the standard clip."""
    pc = clip_probs(p)
    return -(y * np.log(pc) + (1 - y) * np.log(1 - pc))


def basic_metrics(y, p) -> dict:
    """{log_loss, brier, auc} — the headline trio."""
    p = clip_probs(p)
    return {"log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p))}


def _quantile_bins(y: np.ndarray, p: np.ndarray, bins: int) -> pd.DataFrame:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return (pd.DataFrame({"y": y, "p": p, "bin": q})
            .groupby("bin").agg(conf=("p", "mean"), acc=("y", "mean"),
                                n=("y", "size")))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over quantile bins."""
    g = _quantile_bins(y, p, bins)
    return float((g["n"] / len(y) * (g["conf"] - g["acc"]).abs()).sum())


def ece_report(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """(overall ECE over quantile bins, |conf - acc| in the top bin)."""
    g = _quantile_bins(y, p, bins)
    e = float((g["n"] / len(y) * (g["conf"] - g["acc"]).abs()).sum())
    top = g.loc[g.index.max()]
    return e, float(abs(top["conf"] - top["acc"]))


def top_decile_gap(y: np.ndarray, p: np.ndarray) -> float:
    """Signed mean(p) - mean(y) in the top predicted decile
    (positive = overconfident at the top of the board)."""
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    top = q == q.max()
    return float(p[top].mean() - y[top].mean())


def top_decile_ece(y: np.ndarray, p: np.ndarray) -> float:
    return abs(top_decile_gap(y, p))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Per quantile bin: mean predicted, observed rate, n, and a binomial
    standard error of the observed rate (for reliability plots)."""
    g = _quantile_bins(np.asarray(y, float), np.asarray(p, float), bins)
    g["se"] = np.sqrt(g["acc"] * (1 - g["acc"]) / g["n"])
    return g.reset_index()


def topk_daily(df: pd.DataFrame, pred_col: str, ks=(5, 10, 20),
               date_col: str = "official_date",
               label_col: str = "hr_binary") -> dict:
    """Share of each day's top-K picks that homered, pooled over days."""
    res = {}
    grouped = df.groupby(date_col)
    for k in ks:
        hits, total = 0, 0
        for _, g in grouped:
            top = g.nlargest(k, pred_col)
            hits += top[label_col].sum()
            total += len(top)
        res[f"top{k}_hit_rate"] = hits / max(total, 1)
    return res


def market_logit(p: np.ndarray) -> np.ndarray:
    """Logit with the market-divergence clip [0.005, 0.6] (bucketing model
    vs market disagreement; NOT the calibrator's logit)."""
    p = np.clip(p, 0.005, 0.6)
    return np.log(p / (1 - p))


def divergence_quintile_overshoot(y: np.ndarray, p_model: np.ndarray,
                                  p_market: np.ndarray) -> float:
    """'Q5 overshoot': mean(p_model) - mean(y) in the quintile where the
    model sits furthest ABOVE the market (logit divergence)."""
    div = market_logit(p_model) - market_logit(p_market)
    b = pd.qcut(div, 5, labels=False)
    q5 = b == 4
    return float(p_model[q5].mean() - y[q5].mean())


# ---------------------------------------------------------------------------
# Weighted primitives for bootstraps (exact under multinomial day weights)
# ---------------------------------------------------------------------------
def prep_auc(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ascending order, tie-group id per sorted position) for weighted_auc."""
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    gid = np.concatenate([[0], np.cumsum(ps[1:] != ps[:-1])]).astype(np.int64)
    return order, gid


def weighted_auc(y: np.ndarray, order: np.ndarray, ranks: np.ndarray,
                 w: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC given a fixed prediction ordering.

    ``order``: argsort of predictions (ascending); ``ranks``: tie-group id
    per sorted position (from :func:`prep_auc`); ties count half.
    """
    ys = y[order]
    ws = w[order]
    gid = ranks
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


def weighted_top_gap(p_sorted, y_sorted, w_sorted, frac):
    """(weighted conf, weighted acc) over the top ``frac`` of weight,
    rows pre-sorted by the bucketing score descending."""
    cw = np.cumsum(w_sorted)
    tot = cw[-1]
    k = min(int(np.searchsorted(cw, frac * tot, side="right")) + 1, len(cw))
    ww = w_sorted[:k]
    return (float(np.dot(ww, p_sorted[:k]) / ww.sum()),
            float(np.dot(ww, y_sorted[:k]) / ww.sum()))


# ---------------------------------------------------------------------------
# Bootstraps
# ---------------------------------------------------------------------------
def paired_date_block_bootstrap(
        y: np.ndarray, dates: np.ndarray, preds: dict[str, np.ndarray],
        pairs: list[tuple[str, str]], n_boot: int = 10_000, seed: int = 42,
        metrics: tuple[str, ...] = ("logloss", "brier", "auc"),
        progress: Callable[[int], None] | None = None) -> dict:
    """Paired date-blocked bootstrap — the promotion-gate methodology
    (phase2/phase4 final evals): resample game DATES with replacement
    (``RandomState(seed).randint``, multinomial day multiplicities),
    recompute each metric exactly from per-date sums weighted by those
    multiplicities, and report the percentile 95% CI of the paired delta
    ``a - b`` for each (a, b) in ``pairs``. Negative log-loss delta = a
    better. Rows of every prediction vector must align with ``y``/``dates``.
    """
    y = np.asarray(y, float)
    udates, date_idx = np.unique(dates, return_inverse=True)
    D = len(udates)
    n_per_date = np.bincount(date_idx, minlength=D).astype(float)
    per_date, aucprep = {}, {}
    for name, p in preds.items():
        p = clip_probs(p)
        llr = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        per_date[name] = {
            "logloss": np.bincount(date_idx, weights=llr, minlength=D),
            "brier": np.bincount(date_idx, weights=(p - y) ** 2, minlength=D)}
        if "auc" in metrics:
            aucprep[name] = prep_auc(p)
    names = sorted({n for pr in pairs for n in pr})
    rng = np.random.RandomState(seed)
    deltas = {(a, b): {m: np.empty(n_boot) for m in metrics} for a, b in pairs}
    for i in range(n_boot):
        mult = np.bincount(rng.randint(0, D, size=D), minlength=D).astype(float)
        n_tot = float(mult @ n_per_date)
        w = mult[date_idx]
        v = {}
        for name in names:
            s = per_date[name]
            v[name] = {"logloss": float(mult @ s["logloss"]) / n_tot,
                       "brier": float(mult @ s["brier"]) / n_tot}
            if "auc" in metrics:
                order, gid = aucprep[name]
                v[name]["auc"] = weighted_auc(y, order, gid, w)
        for a, b in pairs:
            for m in metrics:
                deltas[(a, b)][m][i] = v[a][m] - v[b][m]
        if progress and (i + 1) % 2000 == 0:
            progress(i + 1)
    out = {}
    for (a, b), md in deltas.items():
        point = {}
        for m in metrics:
            if m == "auc":
                point[m] = (roc_auc_score(y, clip_probs(preds[a]))
                            - roc_auc_score(y, clip_probs(preds[b])))
            else:
                point[m] = float(per_date[a][m].sum() / len(y)
                                 - per_date[b][m].sum() / len(y))
        out[f"{a} - {b}"] = {
            m: {"delta": float(point[m]),
                "boot_mean": float(md[m].mean()),
                "ci95": [float(x) for x in np.percentile(md[m], [2.5, 97.5])],
                "share_below_zero": float((md[m] < 0).mean())}
            for m in metrics}
    out["_meta"] = {"n_rows": int(len(y)), "n_dates": int(D),
                    "n_boot": int(n_boot), "seed": int(seed),
                    "method": "paired date-block bootstrap (RandomState "
                              "multinomial day weights; percentile CI)"}
    return out


def day_sums(dates: np.ndarray, ll_a: np.ndarray, ll_b: np.ndarray) -> pd.DataFrame:
    """Per-day paired sums of (ll_a - ll_b) and row counts."""
    return (pd.DataFrame({"date": dates, "d": ll_a - ll_b, "n": 1.0})
            .groupby("date").sum().reset_index())


def day_block_ratio_ci(nums, dens, n_boot: int = 2000,
                       seed: int = 42) -> tuple[float, float, float]:
    """Ratio-of-sums estimate sum(nums)/sum(dens) with a day-block
    bootstrap 95% CI (resample days with replacement, default_rng(seed))."""
    nums, dens = np.asarray(nums, float), np.asarray(dens, float)
    est = float(nums.sum() / dens.sum())
    if len(nums) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nums), size=(n_boot, len(nums)))
    stats = nums[idx].sum(axis=1) / np.maximum(dens[idx].sum(axis=1), 1e-9)
    return est, float(np.quantile(stats, 0.025)), \
        float(np.quantile(stats, 0.975))


def row_bootstrap_mean_ci(values, n_boot: int = 2000,
                          seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI of a mean, resampling ROWS (bet-level ROI/CLV)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
