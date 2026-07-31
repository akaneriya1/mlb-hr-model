"""Honest test-set evaluation vs strong baselines (Stage 9).

Everything here is computed on the frozen test seasons (2024-2025) against
the pure binary outcome ``hr_binary``. Nothing in this module fits on test
data except the reliability diagram binning itself.

Baselines (all mandatory):
(a) global base rate (train+val years);
(b) batter trailing-750-PA shrunk HR/PA alone (slate feature, as-of);
(c) baseline (b) aggregated over expected PA: ``p = 1 - (1 - hr_pa)^E[PA]``
    — the "sharp naive" benchmark the model must beat;
(d) previous-season HR total rank (b_hr_per_pa_prev * prev_n as a ranking
    score; log loss computed on its rank-calibrated probabilities via the
    train-year base rates per rank bucket).

Outputs: a self-contained Markdown report + PNG plots in data/reports/,
with headline metrics, calibration (reliability + ECE), top-K daily hit
rates vs baseline (c), slice analysis, ablation comparison, and feature
importance.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from hrmodel import config
from hrmodel.model.train import MODEL_DIR, feature_columns, load_model, load_slate

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

REPORT_DIR = config.REPORTS_DIR


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
    }


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over quantile bins."""
    q = pd.qcut(p, bins, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "bin": q})
    g = df.groupby("bin", observed=True).agg(conf=("p", "mean"), acc=("y", "mean"),
                                             n=("y", "size"))
    return float((g["n"] / len(df) * (g["conf"] - g["acc"]).abs()).sum())


def reliability_plot(y: np.ndarray, p: np.ndarray, path: Path, title: str) -> None:
    q = pd.qcut(p, 10, duplicates="drop")
    g = (pd.DataFrame({"y": y, "p": p, "bin": q})
         .groupby("bin", observed=True).agg(conf=("p", "mean"), acc=("y", "mean")))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, g["conf"].max() * 1.1], [0, g["conf"].max() * 1.1], "k--", lw=1)
    ax.plot(g["conf"], g["acc"], "o-")
    ax.set_xlabel("predicted P(HR)")
    ax.set_ylabel("observed HR rate")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def baselines(tr_va: pd.DataFrame, te: pd.DataFrame) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    base_rate = tr_va["hr_binary"].mean()
    out["a_base_rate"] = np.full(len(te), base_rate)

    hr_pa = te["b_hr_per_pa_750"].fillna(base_rate / 4.2).to_numpy()
    # (b) needs a probability per game; use the train-year mean PA
    mean_pa = tr_va["actual_pa"].replace(0, np.nan).mean()
    out["b_hrpa_only"] = 1 - (1 - hr_pa) ** mean_pa

    epa = te["expected_pa"].fillna(mean_pa).to_numpy()
    out["c_hrpa_expected_pa"] = 1 - (1 - hr_pa) ** epa

    # (d) previous-season HR total rank -> probability via train-year
    # rank-decile HR rates
    def prev_hr_total(df: pd.DataFrame) -> pd.Series:
        return (df["b_hr_per_pa_prev"].fillna(0)
                * df["b_hr_per_pa_prev_n"].fillna(0))

    tr_score = prev_hr_total(tr_va)
    te_score = prev_hr_total(te)
    deciles = np.nanquantile(tr_score[tr_score > 0], np.linspace(0, 1, 11)[1:-1])
    tr_bucket = np.digitize(tr_score, deciles)
    te_bucket = np.digitize(te_score, deciles)
    rates = pd.Series(tr_va["hr_binary"].to_numpy()).groupby(tr_bucket).mean()
    out["d_prev_season_rank"] = pd.Series(te_bucket).map(rates).fillna(base_rate).to_numpy()
    return out


def topk_daily(te: pd.DataFrame, pred_col: str, ks=(5, 10, 20)) -> dict:
    res = {}
    grouped = te.groupby("official_date")
    for k in ks:
        hits, total = 0, 0
        for _, g in grouped:
            top = g.nlargest(k, pred_col)
            hits += top["hr_binary"].sum()
            total += len(top)
        res[f"top{k}_hit_rate"] = hits / max(total, 1)
    return res


def slices(te: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    rows = []

    def add(name: str, mask: pd.Series) -> None:
        sub = te[mask]
        if len(sub) < 500:
            return
        m = _metrics(sub["hr_binary"].to_numpy(), sub[pred_col].to_numpy())
        rows.append({"slice": name, "n": len(sub),
                     "hr_rate": sub["hr_binary"].mean(), **m})

    for month in sorted(te["month"].dropna().unique()):
        add(f"month_{int(month)}", te["month"] == month)
    pf = te["hr_pf_overall"]
    add("park_coors", te["venue_id"] == 19)
    add("park_top5_hr", pf >= pf.quantile(0.85))
    add("park_bottom5_hr", pf <= pf.quantile(0.15))
    add("rookies_lt200pa", te["b_career_pa"] < 200)
    add("veterans", te["b_career_pa"] >= 200)
    add("vs_lhp", te["starter_hand"] == "L")
    add("vs_rhp", te["starter_hand"] == "R")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def evaluate() -> Path:
    df = load_slate()
    tr_va = df[df["season"] <= config.VAL_SEASON]
    te = df[df["season"].isin(config.TEST_SEASONS)].copy()
    if te.empty:
        raise RuntimeError("no test-season slate rows built")

    model, iso, feats, meta = load_model("best")
    for c in feats:
        if c not in te.columns:
            te[c] = np.nan
    te["p_raw"] = model.predict(te[feats])
    te["p_hr"] = iso.predict(te["p_raw"])

    abl_model, abl_iso, abl_feats, abl_meta = load_model("ablation_alpha1")
    te["p_abl"] = abl_iso.predict(abl_model.predict(te[abl_feats]))

    y = te["hr_binary"].to_numpy()
    res_model = _metrics(y, te["p_hr"].to_numpy())
    res_model["ece"] = ece(y, te["p_hr"].to_numpy())
    res_abl = _metrics(y, te["p_abl"].to_numpy())

    base = baselines(tr_va, te)
    base_res = {name: _metrics(y, p) for name, p in base.items()}
    for name, p in base.items():
        te[f"pred_{name}"] = p

    topk_model = topk_daily(te, "p_hr")
    topk_c = topk_daily(te, "pred_c_hrpa_expected_pa")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    reliability_plot(y, te["p_hr"].to_numpy(), REPORT_DIR / "reliability_test.png",
                     f"Test {config.TEST_SEASONS} calibrated")

    sl = slices(te, "p_hr")
    imp = pd.read_csv(MODEL_DIR / "feature_importance_gain.csv").head(30)

    beats_c = res_model["log_loss"] < base_res["c_hrpa_expected_pa"]["log_loss"]
    beats_topk = topk_model["top20_hit_rate"] > topk_c["top20_hit_rate"]
    blend_helps = res_model["log_loss"] <= res_abl["log_loss"]

    lines = [
        "# hrmodel test report",
        f"\nTest seasons: {config.TEST_SEASONS}; rows: {len(te)}; "
        f"HR rate: {y.mean():.4f}",
        f"\nModel: alpha={meta['alpha']}, params={meta['params']}, "
        f"config_hash={meta['config_hash']}",
        "\n## Headline metrics (vs hr_binary)\n",
        "| model | log loss | brier | AUC | ECE |",
        "|---|---|---|---|---|",
        f"| **hrmodel (blended, calibrated)** | {res_model['log_loss']:.5f} | "
        f"{res_model['brier']:.5f} | {res_model['auc']:.4f} | {res_model['ece']:.4f} |",
        f"| ablation alpha=1.0 | {res_abl['log_loss']:.5f} | {res_abl['brier']:.5f} | "
        f"{res_abl['auc']:.4f} | - |",
    ]
    for name, r in base_res.items():
        lines.append(f"| baseline {name} | {r['log_loss']:.5f} | {r['brier']:.5f} | "
                     f"{r['auc']:.4f} | - |")
    lines += [
        f"\n**Model beats sharp-naive baseline (c) on log loss: {beats_c}**",
        f"\n**Blended label beats alpha=1.0 ablation: {blend_helps}** "
        + ("" if blend_helps else
           "(alpha=1.0 was selected by validation — see meta)"),
        "\n## Top-K daily hit rates\n",
        "| K | model | baseline (c) |", "|---|---|---|",
    ]
    for k in (5, 10, 20):
        lines.append(f"| {k} | {topk_model[f'top{k}_hit_rate']:.4f} | "
                     f"{topk_c[f'top{k}_hit_rate']:.4f} |")
    lines += [
        f"\n**Model beats baseline (c) on top-20 daily hit rate: {beats_topk}**",
        "\n## Calibration\n",
        f"ECE (10 quantile bins): {res_model['ece']:.5f} "
        f"({'PASS' if res_model['ece'] < 0.01 else 'FAIL'} vs < 0.01 target)",
        "\n![reliability](reliability_test.png)",
        "\n## Slices\n",
        sl.round(4).to_markdown(index=False),
        "\n## Top feature importance (gain)\n",
        imp.round(1).to_markdown(index=False),
    ]
    out = REPORT_DIR / "test_report.md"
    out.write_text("\n".join(lines))
    summary = {
        "model": res_model, "ablation": res_abl,
        "baselines": base_res, "topk_model": topk_model, "topk_baseline_c": topk_c,
        "beats_baseline_c": bool(beats_c), "beats_topk": bool(beats_topk),
        "blend_helps": bool(blend_helps),
    }
    (REPORT_DIR / "test_summary.json").write_text(json.dumps(summary, indent=1))
    log.info("report written to %s", out)
    print(json.dumps({k: v for k, v in summary.items()
                      if k in ("model", "beats_baseline_c", "beats_topk", "blend_helps")},
                     indent=1))
    return out


@app.command()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate()


if __name__ == "__main__":
    app()
