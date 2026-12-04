"""Publication figures for the canonical holdout report (docs/figures/).

Called by :func:`hrmodel.model.canonical_eval.run`; pure plotting, no
fitting. Palette (validated with the dataviz six-checks script, light
mode, all pairs): model = blue #257de0, market = orange #f47230,
observed = aqua #00b894. Orange/aqua sit below 3:1 contrast on white,
so every coloured bar carries a visible value label (relief rule).
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from hrmodel import metrics as M  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MONTHS = {3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
          9: "Sep", 10: "Oct–Nov"}

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 22,
    "axes.labelsize": 10, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
    "text.color": INK, "lines.linewidth": 2.0, "lines.markersize": 7,
}


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.025, text, transform=ax.transAxes, fontsize=9, color=INK2,
            va="bottom", ha="left")


def _bar_labels(ax, bars, fmt="{:.3f}", pad=0.002) -> None:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + pad, fmt.format(h),
                ha="center", va="bottom", fontsize=7.5, color=INK)


# ---------------------------------------------------------------------------
def reliability(y, p, summary, path: Path) -> None:
    t = M.calibration_table(y, p, bins=10)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1],
                                               "hspace": 0.08})
    hi = float(max(t["conf"].max(), t["acc"].max()) * 1.12)
    ax.plot([0, hi], [0, hi], ls=(0, (4, 3)), lw=1.2, color=INK2, zorder=1)
    ax.text(hi * 0.97, hi * 0.97, "perfect calibration", rotation=45,
            rotation_mode="anchor", ha="right", va="bottom", fontsize=8,
            color=INK2, transform_rotates_text=True)
    ax.errorbar(t["conf"], t["acc"], yerr=1.96 * t["se"], fmt="o-", color=BLUE,
                ecolor=BLUE, elinewidth=1.2, capsize=0, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_ylabel("observed HR rate")
    ax.grid(axis="both")
    m = summary["full"]["model"]
    ax.set_title("Reliability on the 2024–25 holdout")
    _subtitle(ax, f"{summary['n_rows']:,} player-games, 10 equal-count bins, "
                  "95% binomial intervals")
    ax.text(0.04, 0.96, f"ECE {m['ece']:.4f}\ntop-decile ECE "
                        f"{m['top_decile_ece']:.4f}\nlog loss {m['log_loss']:.4f}",
            transform=ax.transAxes, va="top", fontsize=9, color=INK,
            linespacing=1.5)
    axh.hist(p, bins=np.linspace(0, hi, 50), color=BLUE, alpha=0.55,
             edgecolor="white", linewidth=0.5)
    axh.set_yticks([])
    axh.grid(False)
    axh.spines["left"].set_visible(False)
    axh.set_xlabel("predicted P(≥1 HR)")
    axh.text(0.995, 0.85, "distribution of predictions", transform=axh.transAxes,
             ha="right", va="top", fontsize=8, color=INK2)
    _save(fig, path)


def calibration_quintiles(y, p, path: Path) -> None:
    t = M.calibration_table(y, p, bins=5)
    x = np.arange(len(t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    b1 = ax.bar(x - w / 2 - 0.01, t["conf"], w, color=BLUE, label="mean predicted")
    b2 = ax.bar(x + w / 2 + 0.01, t["acc"], w, color=AQUA, label="observed rate")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    gap = float(t["conf"].iloc[-1] - t["acc"].iloc[-1])
    ax.text(x[-1], t["conf"].iloc[-1] + 0.022,
            f"over-predicts by\n{gap * 100:+.1f} pp", ha="center", va="bottom",
            fontsize=8.5, color=INK, linespacing=1.3)
    ax.set_xticks(x, [f"Q{i + 1}" + (" (lowest)" if i == 0 else
                                     " (highest)" if i == len(t) - 1 else "")
                      for i in range(len(t))])
    ax.set_ylabel("P(≥1 HR)")
    ax.set_ylim(0, t["conf"].max() + 0.075)
    ax.set_title("Calibration by predicted quintile")
    _subtitle(ax, "2024–25 holdout; quintiles of the model's own predicted "
                  "probability")
    ax.legend(loc="upper left", ncol=2)
    _save(fig, path)


def feature_importance(production_dir: Path, path: Path, top: int = 20) -> None:
    booster = lgb.Booster(model_file=str(production_dir / "model.txt"))
    gain = pd.Series(booster.feature_importance("gain"),
                     index=booster.feature_name())
    share = (gain / gain.sum()).sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    bars = ax.barh(np.arange(len(share)), share.to_numpy() * 100, height=0.72,
                   color=BLUE)
    ax.set_yticks(np.arange(len(share)), share.index, fontfamily="DejaVu Sans Mono",
                  fontsize=8.5)
    for b in bars:
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}%", va="center", fontsize=7.5, color=INK)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of total split gain (%)")
    ax.set_xlim(0, share.max() * 100 * 1.15)
    ax.set_title(f"Top {top} of {len(gain)} features by gain", pad=34)
    _subtitle(ax, "deployed production model · b_ batter rolling window · bh_ vs "
                  "starter's hand\np2t_ Phase 4 probes · bcls_ batter by pitch class")
    _save(fig, path)


def _month_auc_ci(df: pd.DataFrame, col: str, n_boot: int = 400,
                  seed: int = 42) -> tuple[float, float, float]:
    y, p, d = df["hr_binary"].to_numpy(), df[col].to_numpy(), df["official_date"].to_numpy()
    ud, idx = np.unique(d, return_inverse=True)
    groups = [np.flatnonzero(idx == k) for k in range(len(ud))]
    rng = np.random.RandomState(seed)
    stats = []
    for _ in range(n_boot):
        rows = np.concatenate([groups[k] for k in rng.randint(0, len(ud), len(ud))])
        stats.append(roc_auc_score(y[rows], p[rows]))
    return roc_auc_score(y, p), *np.percentile(stats, [2.5, 97.5])


def monthly_auc(te: pd.DataFrame, path: Path) -> None:
    rows = []
    # November holds a handful of World Series games: pool it with October
    bucket = te["month"].clip(upper=10)
    for mth, g in te.groupby(bucket):
        for col, name in (("p_model", "model"), ("c_hrpa_expected_pa", "baseline")):
            a, lo, hi = _month_auc_ci(g, col)
            rows.append({"month": int(mth), "series": name, "auc": a, "lo": lo,
                         "hi": hi, "n": len(g)})
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name, color, off, label in (
            ("model", BLUE, 0.09, "hrmodel"),
            ("baseline", ORANGE, -0.09, "baseline (c): HR/PA × expected PA")):
        s = r[r["series"] == name].sort_values("month")
        x = s["month"].to_numpy() + off
        ax.errorbar(x, s["auc"], yerr=[s["auc"] - s["lo"], s["hi"] - s["auc"]],
                    fmt="o", color=color, elinewidth=1.2, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)
    s = r[r["series"] == "model"].sort_values("month")
    ax.set_xticks(s["month"], [f"{MONTHS[m]}\nn={n:,}" for m, n in
                               zip(s["month"], s["n"])])
    ax.set_ylabel("AUC")
    ax.set_ylim(0.5, max(0.72, float(r["hi"].max()) + 0.01))
    ax.set_title("Discrimination by month, 2024–25 holdout")
    _subtitle(ax, "95% intervals from a day-block bootstrap within each month; "
                  "March and Oct–Nov are short")
    ax.legend(loc="lower right")
    _save(fig, path)


def market_edge_buckets(j: pd.DataFrame, path: Path) -> None:
    div = M.market_logit(j["p_model"].to_numpy()) - M.market_logit(
        j["implied_prob_closing"].to_numpy())
    b = pd.qcut(div, 5, labels=False)
    t = (pd.DataFrame({"b": b, "model": j["p_model"].to_numpy(),
                       "market": j["implied_prob_closing"].to_numpy(),
                       "obs": j["hr_binary"].to_numpy()})
         .groupby("b").mean())
    x = np.arange(len(t))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = []
    for k, (col, color, label) in enumerate(
            (("model", BLUE, "model"), ("market", ORANGE, "closing market (de-vigged)"),
             ("obs", AQUA, "observed rate"))):
        bars.append(ax.bar(x + (k - 1) * (w + 0.015), t[col], w, color=color,
                           label=label))
    for bb in bars:
        _bar_labels(ax, bb)
    ax.set_xticks(x, ["Q1\nmodel ≪ market", "Q2", "Q3", "Q4", "Q5\nmodel ≫ market"])
    ax.set_ylabel("P(≥1 HR)")
    ax.set_ylim(0, float(t.to_numpy().max()) + 0.055)
    ax.set_title("Where model and closing market disagree")
    _subtitle(ax, f"2024–25 rows with both snapshots (n={len(j):,}), quintiles "
                  "of logit(model) − logit(market)")
    ax.legend(loc="upper left", ncol=3)
    _save(fig, path)


def render_all(te: pd.DataFrame, j: pd.DataFrame, summary: dict,
               out_dir: Path, production_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    y, p = te["hr_binary"].to_numpy(float), te["p_model"].to_numpy(float)
    with plt.rc_context(STYLE):
        reliability(y, p, summary, out_dir / "reliability.png")
        calibration_quintiles(y, p, out_dir / "calibration_quintiles.png")
        feature_importance(production_dir, out_dir / "feature_importance.png")
        monthly_auc(te, out_dir / "monthly_auc.png")
        market_edge_buckets(j, out_dir / "market_edge_buckets.png")
