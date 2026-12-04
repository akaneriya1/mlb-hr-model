"""Production configuration integrity (footgun A fix, 2026-12).

``model/production_config.json`` is the tracked single source of truth
for the production model. These tests assert (1) the deployed artifact
was produced by exactly that configuration and (2) production.py no
longer reads the untracked research artifacts it used to depend on.
Artifact checks skip on a fresh clone (data/ is not distributed).
"""

from __future__ import annotations

import inspect
import json

import pytest

from hrmodel import config
from hrmodel.build.phase4_track1 import FEATURE_COLS as T1_COLS
from hrmodel.model import production
from hrmodel.model.calibration import G_GRID
from hrmodel.model.train import BASE_PARAMS

PROD_DIR = config.MODELS_DIR / "hr_model" / "production"
CFG = production.load_production_config()

needs_artifact = pytest.mark.skipif(
    not (PROD_DIR / "meta.json").exists(),
    reason="requires data/models/hr_model/production (data/ not included)")


@needs_artifact
def test_artifact_params_match_config() -> None:
    meta = json.loads((PROD_DIR / "meta.json").read_text())
    assert meta["params"] == CFG["lightgbm"]["params"]
    assert meta["alpha"] == CFG["label"]["alpha"]
    assert meta["n_folds"] == CFG["calibration"]["n_folds"]


@needs_artifact
def test_artifact_rounds_follow_config_rule() -> None:
    meta = json.loads((PROD_DIR / "meta.json").read_text())
    r = CFG["boosting_rounds"]
    expected = max(1, round(r["ref_best_iter"] * meta["n_rows"] / r["ref_rows"]))
    assert meta["num_rounds"] == expected
    assert meta["scaled_from"]["best_iter"] == r["ref_best_iter"]
    assert meta["scaled_from"]["rows"] == r["ref_rows"]


@needs_artifact
def test_artifact_features_match_config() -> None:
    feats = json.loads((PROD_DIR / "features.json").read_text())
    assert feats == CFG["features"]["base"] + CFG["features"]["track1"]
    assert len(feats) == 502


@needs_artifact
def test_artifact_calibrator_g_in_config_grid() -> None:
    meta = json.loads((PROD_DIR / "meta.json").read_text())
    cu = meta["calibrator_update"]
    assert cu["procedure"] == CFG["calibration"]["procedure"]
    assert cu["grid"] == CFG["calibration"]["g_grid"]
    assert cu["g"] in CFG["calibration"]["g_grid"]


def test_config_matches_code_constants() -> None:
    assert CFG["lightgbm"]["base_params"] == BASE_PARAMS
    assert CFG["features"]["track1"] == list(T1_COLS)
    assert CFG["calibration"]["g_grid"] == [float(g) for g in G_GRID]


def test_production_reads_no_untracked_research_config() -> None:
    src = inspect.getsource(production.retrain_production)
    assert "ablation_alpha1" not in src
    assert "phase4_track1_candidate\" / \"meta.json" not in src
    assert "load_production_config()" in src
