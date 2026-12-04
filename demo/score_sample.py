"""Score one bundled slate with the production model — runs on a fresh clone.

    uv run python demo/score_sample.py [--top 15]

What is bundled (and what is not)
---------------------------------
- ``demo/model/``: a snapshot of the deployed production artifact
  (LightGBM ``model.txt``, the isotonic + top-shrink ``calibrator.pkl``,
  the 502-name ``features.json``, ``meta.json``).
- ``demo/sample_2026-08-04.parquet``: the 270 DERIVED feature rows (one
  per starting batter) for the 2026-08-04 slate — rolling, shrunk
  aggregates produced by the as-of feature store. No raw Statcast or
  odds data is included.

This shows the prediction path end to end: features -> raw LightGBM
score -> calibrated probability -> per-row explanation (TreeSHAP
contributions). It is NOT an evaluation: the production model trains on
all data through 2026-08-04, so this slate is in-sample. Honest
out-of-time numbers live in docs/results/holdout_2024_25.md.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # calibrator.pkl references hrmodel.model.calibration


def load():
    model = lgb.Booster(model_file=str(HERE / "model" / "model.txt"))
    with open(HERE / "model" / "calibrator.pkl", "rb") as f:
        calibrator = pickle.load(f)
    feats = json.loads((HERE / "model" / "features.json").read_text())
    rows = pd.read_parquet(HERE / "sample_2026-08-04.parquet")
    return model, calibrator, feats, rows


def score(model, calibrator, feats, rows) -> pd.DataFrame:
    X = rows[feats]
    raw = model.predict(X)
    out = rows[["batter_name", "team", "opponent", "hr_binary"]].copy()
    out["p_raw"] = raw
    out["p_hr"] = calibrator.predict(raw)
    contrib = model.predict(X, pred_contrib=True)[:, :-1]   # drop bias column
    top = np.argsort(-contrib, axis=1)[:, :3]
    out["top_drivers"] = [
        ", ".join(f"{feats[k]} {contrib[i, k]:+.2f}" for k in top[i])
        for i in range(len(rows))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    model, calibrator, feats, rows = load()
    out = score(model, calibrator, feats, rows)

    # end-to-end check against the probabilities produced by the real
    # pipeline when the sample was exported
    err = float(np.max(np.abs(out["p_hr"] - rows["p_hr_reference"])))
    assert err < 1e-9, f"demo scoring diverged from the reference ({err:.2e})"

    meta = json.loads((HERE / "model" / "meta.json").read_text())
    print(f"production model: {len(feats)} features, {meta['num_rounds']} trees, "
          f"trained through {meta['train_data_end']} (calibrator g={meta['calibrator_update']['g']})")
    print(f"slate 2026-08-04: {len(out)} starting batters | sum of P(HR) = "
          f"{out['p_hr'].sum():.1f} expected homerers | {int(out['hr_binary'].sum())} actually homered "
          "(in-sample illustration, not an evaluation)\n")
    show = out.sort_values("p_hr", ascending=False).head(args.top)
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(show[["batter_name", "team", "opponent", "p_hr", "hr_binary",
                    "top_drivers"]].to_string(index=False, float_format="%.3f"))
    print("\ntop_drivers = largest TreeSHAP contributions to the raw score (log-odds units)")
    print(f"\nreproduces the pipeline's stored probabilities (max |diff| {err:.1e})")


if __name__ == "__main__":
    main()
