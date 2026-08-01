"""Permutation importance on the frozen test set (Stage 9 supplement).

For each feature: shuffle that column (fixed seed), re-predict with the
calibrated model, and record the increase in test log loss vs ``hr_binary``.
This is a pure evaluation pass — nothing is fit here.

Writes data/reports/permutation_importance.csv (all features, sorted).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from hrmodel import config
from hrmodel.model.train import load_model, load_slate

log = logging.getLogger(__name__)


def permutation_importance(subdir: str = "best", seed: int = config.RANDOM_SEED
                           ) -> pd.DataFrame:
    df = load_slate()
    te = df[df["season"].isin(config.TEST_SEASONS)].copy()
    model, iso, feats, _ = load_model(subdir)
    for c in feats:
        if c not in te.columns:
            te[c] = np.nan
    X = te[feats].reset_index(drop=True)
    y = te["hr_binary"].to_numpy()

    base_p = np.clip(iso.predict(model.predict(X)), 1e-6, 1 - 1e-6)
    base_ll = log_loss(y, base_p)
    log.info("baseline test logloss %.5f over %d rows", base_ll, len(y))

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X))
    rows = []
    for i, f in enumerate(feats):
        saved = X[f].to_numpy(copy=True)
        X[f] = saved[perm]
        p = np.clip(iso.predict(model.predict(X)), 1e-6, 1 - 1e-6)
        rows.append({"feature": f, "delta_logloss": log_loss(y, p) - base_ll})
        X[f] = saved
        if (i + 1) % 50 == 0:
            log.info("permuted %d/%d features", i + 1, len(feats))

    out = (pd.DataFrame(rows).sort_values("delta_logloss", ascending=False)
           .reset_index(drop=True))
    out["base_logloss"] = base_ll
    path = config.REPORTS_DIR / "permutation_importance.csv"
    out.to_csv(path, index=False)
    log.info("written %s", path)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    permutation_importance()
