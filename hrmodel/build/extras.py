"""Group C research features (cheap, slate-derived): air density,
times-through-order exposure, trailing league HR-per-BBE.

Output: ``data/features/research/extras/season=YYYY.parquet`` keyed by
(batter, game_pk), joined onto the slate by ``model/ablation.py``. The
slate itself is NOT modified — raw weather columns remain features.

Air density (``air_density_kgm3``)
----------------------------------
Moist air is a two-gas mixture; density at first pitch is

    rho = 100*p_d / (R_d * T) + 100*p_v / (R_v * T)      [kg/m^3]

with T = temp_c + 273.15 K, R_d = 287.058 J/(kg K) (dry air),
R_v = 461.495 J/(kg K) (water vapor), p_v = (RH/100) * e_s(t) the vapor
partial pressure and p_d = pressure_hpa - p_v the dry-air partial
pressure (both hPa; the factor 100 converts to Pa). Saturation vapor
pressure uses the Arden Buck equation (t in Celsius, result hPa):

    e_s(t) = 6.1121 * exp((18.678 - t/234.5) * t / (257.14 + t))

Open-Meteo ``surface_pressure`` is station-level (Coors ~835 hPa), so
elevation is captured through the pressure term. Special cases:
- roof_likely_closed == 1: indoor conditions t=21C, RH=50% at station
  pressure (the slate zeroes wind but keeps outdoor temp; density
  indoors tracks the building climate, not the weather).
- missing inputs fall back to the International Standard Atmosphere from
  park elevation h:  t = 15 - 0.0065*h,  RH = 50,
  p = 1013.25 * (1 - 2.25577e-5 * h)^5.25588,  and
  ``air_density_imputed`` = 1 flags any fallback.

Times-through-order exposure
----------------------------
Lineup slot s (1-9) and the starter's shrunk expected batters faced E
(``pg_expected_bf``, mean of last 10 starts) imply the batter's k-th PA
vs the starter is BF number s + 9*(k-1). Starter removal is modeled as
uniform on [E-9, E+9] (one full turn of the order of uncertainty), so

    P(k-th PA vs starter occurs) = clip((E + 9 - (s + 9*(k-1))) / 18, 0, 1)

Features: ``tto_exp_pa_vs_starter`` (sum over k=1..4), ``tto_2plus`` and
``tto_3plus`` (expected 2nd+/3rd+-time PAs), ``tto_2plus_share`` (share
of PAs vs the starter that come the 2nd+ time), ``tto_2plus_of_exp_pa``
(2nd+ PAs as a share of the batter's total expected PA). Unknown-starter
rows use the league E = 22.0 (LEAGUE_BF_PER_START).

Trailing league HR-per-BBE
--------------------------
League-wide HR per batted-ball event over (date-w, date-1] for w in
{30, 365} — the query date's own games are excluded (same convention as
``asof.league_daily_rates``). ``lg_hr_bbe_drift`` = 30d/365d ratio is
the fast era/ball-flight drift signal.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

EXTRAS_DIR = config.FEATURES_DIR / "research" / "extras"

R_DRY = 287.058
R_VAP = 461.495
INDOOR_TEMP_C = 21.0
INDOOR_RH = 50.0
TTO_SPREAD = 9.0  # half-width of the uniform starter-removal window (BF)
KEY_COLS = ["batter", "game_pk"]


def extras_path(season: int) -> Path:
    return EXTRAS_DIR / f"season={season}.parquet"


def _buck_es_hpa(t_c: np.ndarray) -> np.ndarray:
    return 6.1121 * np.exp((18.678 - t_c / 234.5) * t_c / (257.14 + t_c))


def _isa_pressure_hpa(elev_m: np.ndarray) -> np.ndarray:
    return 1013.25 * np.power(1.0 - 2.25577e-5 * np.clip(elev_m, 0, 11000), 5.25588)


def air_density(slate: pd.DataFrame) -> pd.DataFrame:
    elev = slate["elevation_m"].fillna(0.0).to_numpy(float)
    t = slate["temp_c"].to_numpy(float)
    rh = slate["humidity_pct"].to_numpy(float)
    p = slate["pressure_hpa"].to_numpy(float)
    roof = slate["roof_likely_closed"].fillna(0).to_numpy(float) > 0

    imputed = np.isnan(t) | np.isnan(rh) | np.isnan(p)
    t = np.where(np.isnan(t), 15.0 - 0.0065 * elev, t)
    rh = np.where(np.isnan(rh), 50.0, np.clip(rh, 0.0, 100.0))
    p = np.where(np.isnan(p), _isa_pressure_hpa(elev), p)
    # indoor climate when the roof is (likely) closed
    t = np.where(roof, INDOOR_TEMP_C, t)
    rh = np.where(roof, INDOOR_RH, rh)

    t_k = t + 273.15
    p_v = (rh / 100.0) * _buck_es_hpa(t)
    p_d = np.maximum(p - p_v, 0.0)
    rho = 100.0 * p_d / (R_DRY * t_k) + 100.0 * p_v / (R_VAP * t_k)
    return pd.DataFrame({
        "air_density_kgm3": rho,
        "air_density_imputed": imputed.astype(int),
    }, index=slate.index)


def tto_exposure(slate: pd.DataFrame) -> pd.DataFrame:
    s = slate["lineup_slot"].to_numpy(float)
    e = slate["pg_expected_bf"].fillna(pdy.LEAGUE_BF_PER_START).to_numpy(float)
    probs = []
    for k in range(1, 5):
        x = s + 9.0 * (k - 1)
        probs.append(np.clip((e + TTO_SPREAD - x) / (2 * TTO_SPREAD), 0.0, 1.0))
    total = np.sum(probs, axis=0)
    p2plus = np.sum(probs[1:], axis=0)
    p3plus = np.sum(probs[2:], axis=0)
    exp_pa = slate["expected_pa"].to_numpy(float)
    return pd.DataFrame({
        "tto_exp_pa_vs_starter": total,
        "tto_2plus": p2plus,
        "tto_3plus": p3plus,
        "tto_2plus_share": p2plus / np.maximum(total, 1e-9),
        "tto_2plus_of_exp_pa": p2plus / np.maximum(exp_pa, 1e-9),
    }, index=slate.index)


def league_hr_bbe_table(events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily league HR-per-BBE over trailing (date-w, date-1] windows."""
    ev = events if events is not None else pdy.batter_events()
    df = ev[["ts", "is_hr", "is_bbe"]].copy()
    df["_date"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None).dt.normalize()
    daily = df.groupby("_date")[["is_hr", "is_bbe"]].sum()
    full_idx = pd.date_range(daily.index.min(),
                             daily.index.max() + pd.Timedelta(days=1))
    daily = daily.reindex(full_idx, fill_value=0.0)
    cum = daily.cumsum()
    lag1 = cum.shift(1, fill_value=0.0)
    out = pd.DataFrame(index=full_idx)
    for w in (30, 365):
        lagw = cum.shift(w + 1, fill_value=0.0)
        win = lag1 - lagw
        rate = (win["is_hr"] / win["is_bbe"].replace(0.0, np.nan)).bfill().ffill()
        out[f"lg_hr_bbe_{w}d"] = rate
    out["lg_hr_bbe_drift"] = out["lg_hr_bbe_30d"] / out["lg_hr_bbe_365d"]
    out.index.name = "_date"
    return out.reset_index()


FEATURE_COLS = [
    "air_density_kgm3", "air_density_imputed",
    "tto_exp_pa_vs_starter", "tto_2plus", "tto_3plus",
    "tto_2plus_share", "tto_2plus_of_exp_pa",
    "lg_hr_bbe_30d", "lg_hr_bbe_365d", "lg_hr_bbe_drift",
]


def build_season(season: int, league_tbl: pd.DataFrame,
                 force: bool = False) -> Path | None:
    out = extras_path(season)
    if out.exists() and not force:
        return out
    sp = slate_path(season)
    if not sp.exists():
        log.warning("extras: no slate for season %s", season)
        return None
    slate = pd.read_parquet(sp)
    blocks = [slate[KEY_COLS].copy(), air_density(slate), tto_exposure(slate)]
    date = pd.to_datetime(slate["ts"], utc=True).dt.tz_localize(None).dt.normalize()
    lg = (date.rename("_date").to_frame()
          .merge(league_tbl, on="_date", how="left")
          .drop(columns=["_date"]))
    lg.index = slate.index
    # dates beyond the league table (shouldn't happen): edge-fill
    for c in lg.columns:
        if lg[c].isna().any():
            lg[c] = lg[c].fillna(league_tbl.sort_values("_date")[c].iloc[-1])
    blocks.append(lg)
    df = pd.concat(blocks, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("extras season %s: %d rows, air density [%.3f, %.3f], "
             "tto_2plus mean %.3f", season, len(df),
             df["air_density_kgm3"].min(), df["air_density_kgm3"].max(),
             df["tto_2plus"].mean())
    return out


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
        if slate_path(s).exists()
    ]
    lg = league_hr_bbe_table()
    for season in seasons:
        build_season(season, lg, force=force)


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
