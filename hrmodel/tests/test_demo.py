"""The bundled demo (demo/) must keep reproducing the pipeline's stored
probabilities — runs without data/, so it exercises a fresh clone."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parents[2] / "demo" / "score_sample.py"


def test_demo_reproduces_reference_probabilities() -> None:
    spec = importlib.util.spec_from_file_location("score_sample", DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, calibrator, feats, rows = mod.load()
    out = mod.score(model, calibrator, feats, rows)
    assert len(out) == len(rows) == 270 and len(feats) == 502
    assert np.max(np.abs(out["p_hr"] - rows["p_hr_reference"])) < 1e-9
    assert out["p_hr"].between(0, 1).all()
