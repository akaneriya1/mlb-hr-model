"""Import smoke tests.

Several production-path imports of research modules sit inside
best-effort ``try/except`` blocks in predict.py (shadow columns degrade
to NaN on failure), so a broken module path would never raise at runtime
— it would silently blank a column. These tests make every module, and
every symbol the production path reaches into, fail loudly instead.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import hrmodel

ALL_MODULES = sorted(
    m.name for m in pkgutil.walk_packages(hrmodel.__path__, "hrmodel.")
    if ".tests." not in m.name
)


@pytest.mark.parametrize("name", ALL_MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


@pytest.mark.parametrize("module,symbol", [
    ("hrmodel.research.final_eval", "candidate_predict"),   # p_candidate shadow
    ("hrmodel.research.group_s", "compute_live"),           # group S live cols
    ("hrmodel.research.group_s", "GROUP_S"),
    ("hrmodel.research.phase2_features", "birthdates"),     # g_batter_age
    ("hrmodel.model.p_track2", "track2_predict"),         # p_track2 shadow
])
def test_production_path_symbols(module: str, symbol: str) -> None:
    assert hasattr(importlib.import_module(module), symbol)
