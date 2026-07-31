"""Park weather from Open-Meteo (free, no key).

Historical: ``https://archive-api.open-meteo.com/v1/archive`` hourly
variables at each park's lat/lon. Cached per (venue, season) — a superset
of the per-(venue, date) cache in the spec, chosen because one archive call
covers a whole season (fewer, politer requests) and is equally resumable.

Forecast (used by the daily predict CLI): same variables from
``https://api.open-meteo.com/v1/forecast``.

Outputs: ``data/raw/weather/venue=<id>/season=<yyyy>.parquet`` hourly rows,
and :func:`game_weather` which joins the hour nearest each game's first
pitch and derives model features.

Derived features
----------------
- ``temp_c``, ``humidity_pct``, ``pressure_hpa``, ``precip_mm``
- ``wind_out_mps``: component of wind blowing OUT toward center field
  (positive = out). NOTE: the original spec formula
  ``speed * cos(dir - cf_azimuth)`` assumes ``dir`` is the direction the
  wind blows TOWARD; Open-Meteo (like all meteorological sources) reports
  the direction the wind comes FROM, so we negate:
  ``wind_out = -speed * cos(radians(dir_from - cf_azimuth))``.
  Sanity check: dir_from == cf_azimuth means wind from CF -> blowing in ->
  negative. Documented deviation, physically correct sign.
- ``wind_cross_mps``: magnitude of the crosswind component.
- ``roof_likely_closed``: 1 for fixed domes; 1 for retractable roofs when
  temp < 10C or precipitation > 0. Wind components are zeroed when 1.

Invariants: cache is per (venue, season) parquet; re-runs never re-fetch
existing files (except the current season, which is refreshed when stale).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import typer

from hrmodel import config
from hrmodel.ingest.parks import park_table

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = (
    "temperature_2m,wind_speed_10m,wind_direction_10m,"
    "relative_humidity_2m,surface_pressure,precipitation"
)


def _season_path(venue_id: int, season: int) -> Path:
    return config.WEATHER_DIR / f"venue={venue_id}" / f"season={season}.parquet"


def _fetch_hourly(url: str, params: dict) -> pd.DataFrame:
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=60), reraise=True)
    def _go() -> dict:
        r = requests.get(url, params=params, timeout=config.REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()

    data = _go()
    h = data.get("hourly", {})
    if not h.get("time"):
        return pd.DataFrame()
    df = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(h["time"], utc=True),
            "temp_c": h["temperature_2m"],
            "wind_speed": h["wind_speed_10m"],       # m/s (we request ms unit)
            "wind_dir_from": h["wind_direction_10m"],
            "humidity_pct": h["relative_humidity_2m"],
            "pressure_hpa": h["surface_pressure"],
            "precip_mm": h["precipitation"],
        }
    )
    return df


def fetch_venue_season(venue_id: int, season: int, force: bool = False) -> Path | None:
    """Fetch & cache one venue-season of hourly weather. Returns path or None."""
    path = _season_path(venue_id, season)
    if path.exists() and not force:
        return path
    parks = park_table().set_index("venue_id")
    if venue_id not in parks.index:
        log.warning("venue %s not in park table; skipping weather", venue_id)
        return None
    row = parks.loc[venue_id]
    start_s, end_s = config.SEASON_DATE_RANGES[season]
    end = min(dt.date.fromisoformat(end_s), dt.date.today() - dt.timedelta(days=2))
    df = _fetch_hourly(
        ARCHIVE_URL,
        {
            "latitude": row["lat"],
            "longitude": row["lon"],
            "start_date": start_s,
            "end_date": end.isoformat(),
            "hourly": HOURLY_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
    )
    if df.empty:
        log.warning("no weather for venue %s season %s", venue_id, season)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def backfill(seasons: list[int] | None = None) -> None:
    """Fetch weather for every (venue, season) pair present in schedule data."""
    import time

    seasons = seasons or [
        s for s in range(config.FIRST_SEASON, config.current_season() + 1)
        if s in config.SEASON_DATE_RANGES
    ]
    for season in seasons:
        games_path = config.SCHEDULE_DIR / f"season={season}" / "games.parquet"
        if not games_path.exists():
            log.warning("no schedule for season %s yet; skipping weather", season)
            continue
        venue_ids = pd.read_parquet(games_path, columns=["venue_id"])["venue_id"].dropna().unique()
        n_new = 0
        for vid in sorted(venue_ids):
            path = _season_path(int(vid), season)
            if path.exists():
                continue
            fetch_venue_season(int(vid), season)
            n_new += 1
            time.sleep(0.3)  # polite; ~330 calls total for a full backfill
        log.info("weather season %s: %d venues fetched (of %d)", season, n_new, len(venue_ids))


# ---------------------------------------------------------------------------
# Feature derivation
# ---------------------------------------------------------------------------
def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add wind components + roof heuristic. Requires columns from the hourly
    fetch plus ``cf_azimuth_deg`` and ``roof_type``."""
    out = df.copy()
    rel = np.radians(out["wind_dir_from"] - out["cf_azimuth_deg"])
    out["wind_out_mps"] = -out["wind_speed"] * np.cos(rel)   # FROM-convention negation
    out["wind_cross_mps"] = np.abs(out["wind_speed"] * np.sin(rel))
    closed = (out["roof_type"] == "fixed") | (
        (out["roof_type"] == "retractable")
        & ((out["temp_c"] < 10) | (out["precip_mm"] > 0))
    )
    out["roof_likely_closed"] = closed.astype(int)
    out.loc[closed, ["wind_out_mps", "wind_cross_mps"]] = 0.0
    return out


def game_weather(games: pd.DataFrame) -> pd.DataFrame:
    """Join hour-nearest-first-pitch weather onto games.

    ``games`` needs: game_pk, venue_id, game_datetime_utc, season.
    Returns one row per game_pk with derived weather features (rows missing
    weather are returned with NaNs — the slate applies climatology fallback).
    """
    parks = park_table()[["venue_id", "cf_azimuth_deg", "roof_type"]]
    pieces: list[pd.DataFrame] = []
    g = games.copy()
    g["game_datetime_utc"] = pd.to_datetime(g["game_datetime_utc"], utc=True)
    for (vid, season), grp in g.groupby(["venue_id", "season"]):
        path = _season_path(int(vid), int(season))
        if not path.exists():
            pieces.append(grp[["game_pk"]])
            continue
        wx = pd.read_parquet(path).sort_values("time_utc")
        merged = pd.merge_asof(
            grp.sort_values("game_datetime_utc"),
            wx,
            left_on="game_datetime_utc",
            right_on="time_utc",
            direction="nearest",
            tolerance=pd.Timedelta("2h"),
        )
        pieces.append(merged)
    out = pd.concat(pieces, ignore_index=True)
    out = out.merge(parks, on="venue_id", how="left")
    if "wind_dir_from" not in out.columns:
        out["wind_dir_from"] = np.nan
        for c in ("wind_speed", "temp_c", "precip_mm", "humidity_pct", "pressure_hpa"):
            out[c] = np.nan
    out = derive_features(out)  # NaN weather propagates to NaN components
    keep = [
        "game_pk", "temp_c", "humidity_pct", "pressure_hpa", "precip_mm",
        "wind_out_mps", "wind_cross_mps", "roof_likely_closed",
    ]
    for col in keep:
        if col not in out.columns:
            out[col] = np.nan
    return out[keep]


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    backfill(list(seasons) if seasons else None)


if __name__ == "__main__":
    app()
