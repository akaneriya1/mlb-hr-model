"""CLI-level unit tests for the predict entrypoint (2026-08-02 ops fixes)."""

from __future__ import annotations

import datetime as dt

import pytest

from hrmodel.model.predict import resolve_date


def test_resolve_date_today():
    assert resolve_date("today") == dt.date.today().isoformat()
    assert resolve_date("TODAY") == dt.date.today().isoformat()
    assert resolve_date(None) == dt.date.today().isoformat()


def test_resolve_date_yesterday():
    expect = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    assert resolve_date("yesterday") == expect
    assert resolve_date(" Yesterday ") == expect


def test_resolve_date_iso_passthrough():
    assert resolve_date("2026-08-02") == "2026-08-02"


def test_resolve_date_invalid_raises():
    with pytest.raises(ValueError):
        resolve_date("tomorrowish")
    with pytest.raises(ValueError):
        resolve_date("08/02/2026")
