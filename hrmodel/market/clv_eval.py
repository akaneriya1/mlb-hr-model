"""Model-vs-market scorecard on the frozen 2024-2025 test seasons.

Methodology
-----------
- **Model predictions**: the promoted production *configuration* — the
  alpha=1.0 ablation artifact (trained on <=2022, calibrated on 2023) —
  scored on the frozen test slate. The production model itself cannot be
  used here (it trained through 2026, i.e. on the test years). The
  market never feeds the model; this is evaluation only.
- **Market probabilities**: de-vigged consensus (median across books)
  from ``devig.py``, morning and closing snapshots, joined on
  (game_pk, batter). Rows without a two-sided-devig consensus for a
  snapshot are excluded from that snapshot's comparisons.
- **Blend**: 0.5 * p_model + 0.5 * p_close (probability space).
- **Divergence buckets**: quintiles of logit(p_model) - logit(p_close),
  probabilities clipped to [0.005, 0.6] first. Per bucket: count, mean
  model p, mean market p, realized HR rate — "who wins disagreements".
- **Flat-stake simulation** (BACKTEST — assumes full availability of the
  best posted price at unlimited stake, no limits, no line movement from
  our own action; treat directionally): 1 unit on Yes at the MORNING
  best available price whenever p_model exceeds that price's raw implied
  probability by more than X points (X in {2,4,6}). ROI = net profit /
  units staked. CLV per bet = closing de-vigged consensus minus the raw
  implied probability of the price taken — positive CLV means the market
  closed higher than the number we bought, i.e. the bet beat the close.
  A same-threshold closing-price variant is reported for reference (ROI
  only; you cannot bet after close).
- **Coverage**: share of test slate rows joined to a consensus, per
  snapshot and per season.

Output: ``data/reports/market_report.md`` (+ ``market_summary.json``).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import typer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from hrmodel import config
from hrmodel.market.devig import OUT_PATH as IMPLIED_PATH
from hrmodel.model.train import load_model, load_slate

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT = config.REPORTS_DIR / "market_report.md"


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.005, 0.6)
    return np.log(p / (1 - p))


def _metrics(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p))}


def _payout(price: float) -> float:
    """Net profit on a 1-unit winning bet at American odds."""
    return price / 100.0 if price > 0 else 100.0 / abs(price)


def _boot_ci(values: np.ndarray, n_boot: int = 2000,
             seed: int = config.RANDOM_SEED) -> tuple[float, float]:
    """Bootstrap 95% CI of the mean (resample rows with replacement)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _fmt_ci(lo: float, hi: float) -> str:
    return "n/a" if np.isnan(lo) else f"[{lo:+.4f}, {hi:+.4f}]"


def load_joined() -> tuple[pd.DataFrame, dict]:
    df = load_slate()
    te = df[df["season"].isin(config.TEST_SEASONS)].copy()
    model, iso, feats, _ = load_model("ablation_alpha1")
    for c in feats:
        if c not in te.columns:
            te[c] = np.nan
    te["p_model"] = iso.predict(model.predict(te[feats]))

    imp = pd.read_parquet(IMPLIED_PATH)
    wide = imp.pivot_table(
        index=["game_pk", "batter_id"], columns="snapshot",
        values=["implied_prob", "best_price", "best_price_implied", "n_books"],
        aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index().rename(columns={"batter_id": "batter"})

    cov_denominator = len(te)
    te = te.merge(wide, on=["game_pk", "batter"], how="left")
    coverage = {
        "test_rows": cov_denominator,
        "with_closing": float(te["implied_prob_closing"].notna().mean()),
        "with_morning": float(te["implied_prob_morning"].notna().mean()),
        "with_both": float((te["implied_prob_closing"].notna()
                            & te["implied_prob_morning"].notna()).mean()),
        "by_season": {
            int(s): float(g["implied_prob_closing"].notna().mean())
            for s, g in te.groupby("season")},
    }
    return te, coverage


def divergence_table(j: pd.DataFrame, market_col: str) -> pd.DataFrame:
    d = j.dropna(subset=[market_col]).copy()
    d["div"] = _logit(d["p_model"].to_numpy()) - _logit(d[market_col].to_numpy())
    d["bucket"] = pd.qcut(d["div"], 5, labels=["Q1 model<<mkt", "Q2", "Q3",
                                               "Q4", "Q5 model>>mkt"])
    g = d.groupby("bucket", observed=True).agg(
        n=("hr_binary", "size"), mean_div=("div", "mean"),
        p_model=("p_model", "mean"), p_market=(market_col, "mean"),
        realized=("hr_binary", "mean")).reset_index()
    g["model_edge"] = g["realized"] - g["p_market"]
    g["market_edge"] = g["realized"] - g["p_model"]
    return g


def simulate(j: pd.DataFrame, thresholds=(0.02, 0.04, 0.06)) -> pd.DataFrame:
    rows = []
    for x in thresholds:
        # bet at morning best price when model exceeds its raw implied by >x
        m = j.dropna(subset=["best_price_morning", "best_price_implied_morning"])
        bets = m[m["p_model"] - m["best_price_implied_morning"] > x]
        if len(bets):
            win = bets["hr_binary"].to_numpy().astype(bool)
            profit = np.where(win, bets["best_price_morning"].map(_payout), -1.0)
            clv = (bets["implied_prob_closing"]
                   - bets["best_price_implied_morning"])
            # same-basis CLV: best morning price vs best closing price —
            # immune to the best-vs-median artifact (a best price is
            # below the median consensus by construction)
            clv_bb = (bets["best_price_implied_closing"]
                      - bets["best_price_implied_morning"])
            rows.append({
                "snapshot": "morning", "threshold": x, "n_bets": len(bets),
                "win_rate": float(win.mean()), "roi": float(profit.mean()),
                "roi_ci95": _fmt_ci(*_boot_ci(profit)),
                "clv_mean": float(clv.mean()),
                "clv_ci95": _fmt_ci(*_boot_ci(clv.to_numpy())),
                "clv_positive_share": float((clv > 0).mean()),
                "clv_bestvbest_mean": float(clv_bb.mean()),
                "clv_bvb_ci95": _fmt_ci(*_boot_ci(clv_bb.to_numpy())),
                "clv_bestvbest_pos": float((clv_bb > 0).mean()),
            })
        c = j.dropna(subset=["best_price_closing", "best_price_implied_closing"])
        cbets = c[c["p_model"] - c["best_price_implied_closing"] > x]
        if len(cbets):
            win = cbets["hr_binary"].to_numpy().astype(bool)
            profit = np.where(win, cbets["best_price_closing"].map(_payout), -1.0)
            rows.append({
                "snapshot": "closing (reference)", "threshold": x,
                "n_bets": len(cbets), "win_rate": float(win.mean()),
                "roi": float(profit.mean()),
                "roi_ci95": _fmt_ci(*_boot_ci(profit)),
                "clv_mean": np.nan, "clv_ci95": "n/a",
                "clv_positive_share": np.nan,
                "clv_bestvbest_mean": np.nan, "clv_bvb_ci95": "n/a",
                "clv_bestvbest_pos": np.nan,
            })
    return pd.DataFrame(rows)


def evaluate() -> dict:
    te, coverage = load_joined()
    y_all = te["hr_binary"].to_numpy()

    # (a) headline metrics on the both-snapshots joined subset
    j = te.dropna(subset=["implied_prob_closing", "implied_prob_morning"]).copy()
    y = j["hr_binary"].to_numpy()
    res = {
        "model": _metrics(y, j["p_model"]),
        "morning_market": _metrics(y, j["implied_prob_morning"]),
        "closing_market": _metrics(y, j["implied_prob_closing"]),
        "blend_50_50": _metrics(y, 0.5 * j["p_model"]
                                + 0.5 * j["implied_prob_closing"]),
    }

    div_close = divergence_table(j, "implied_prob_closing")
    div_morn = divergence_table(j, "implied_prob_morning")
    sim = simulate(j)

    lines = [
        "# Market scorecard — frozen test 2024-2025",
        "\nModel = production configuration (alpha=1.0 ablation, trained <=2022,"
        "\ncalibrated on 2023) scored on the frozen test slate. Market = de-vigged"
        "\nmedian consensus across US books (see devig.py docstring for every"
        "\nmethodological choice). The model is market-blind; this is evaluation only.",
        f"\nJoined subset (both snapshots present): {len(j):,} of {len(te):,} "
        f"test rows; HR rate {y.mean():.4f}",
        "\n## (a) Headline metrics (joined subset)\n",
        "| predictor | log loss | Brier | AUC |", "|---|---|---|---|",
    ]
    for name, r in res.items():
        lines.append(f"| {name} | {r['log_loss']:.5f} | {r['brier']:.5f} | "
                     f"{r['auc']:.4f} |")
    lines += [
        "\n## (b) Divergence quintiles vs CLOSING consensus\n",
        "logit(model) - logit(close); realized vs both predictions per bucket.",
        "model_edge = realized - market (positive in Q5 and negative in Q1 means",
        "the model wins its disagreements); market_edge = realized - model.\n",
        div_close.round(4).to_markdown(index=False),
        "\n## (c) Divergence quintiles vs MORNING consensus\n",
        div_morn.round(4).to_markdown(index=False),
        "\n## (d) Flat-stake simulation — BACKTEST, no execution assumptions\n",
        "1 unit on Yes at the snapshot's best posted price when p_model exceeds",
        "that price's raw implied probability by > threshold. Assumes the best",
        "price was available at any stake with no limits or market impact.",
        "clv_mean = closing de-vigged consensus minus the raw implied prob of",
        "the price taken. CAUTION: taken price is the best of ~9 books while",
        "the consensus is a median, so this skews positive by construction.",
        "clv_bestvbest = best closing price minus best morning price implied —",
        "same basis on both sides; this is the honest line-movement signal.",
        "All ROI/CLV means carry bootstrap 95% CIs (2,000 resamples of bets).\n",
        sim.round(4).to_markdown(index=False),
        "\n## (e) Coverage\n",
        f"- test rows: {coverage['test_rows']:,}",
        f"- with closing consensus: {coverage['with_closing']:.1%}",
        f"- with morning consensus: {coverage['with_morning']:.1%}",
        f"- with both: {coverage['with_both']:.1%}",
        f"- closing coverage by season: "
        + ", ".join(f"{s}: {v:.1%}" for s, v in coverage["by_season"].items()),
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines))
    summary = {"metrics": res, "coverage": coverage,
               "divergence_closing": div_close.to_dict("records"),
               "divergence_morning": div_morn.to_dict("records"),
               "simulation": sim.to_dict("records")}
    (config.REPORTS_DIR / "market_summary.json").write_text(
        json.dumps(summary, indent=1, default=str))
    log.info("wrote %s", REPORT)
    return summary


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    evaluate()


if __name__ == "__main__":
    app()
