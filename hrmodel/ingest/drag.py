"""League daily mean drag coefficient (Savant Drag Dashboard).

The dashboard page embeds its full backing series as JSON: one row per
game date 2016→present with the league mean drag coefficient (``mean_cd``)
measured from pitch trajectories that day. This module extracts the blob
and persists it to ``data/raw/drag/drag_daily.parquet``.

The stored value for a date is a SAME-DAY measurement; downstream feature
construction (Group P2) uses only trailing means strictly before the query
date, so re-scraping never changes historical feature values.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd
import requests
import typer

from hrmodel import config

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

DRAG_PATH = config.RAW_DIR / "drag" / "drag_daily.parquet"
URL = "https://baseballsavant.mlb.com/drag-dashboard"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def scrape() -> pd.DataFrame:
    r = requests.get(URL, timeout=config.REQUEST_TIMEOUT, headers=HEADERS)
    r.raise_for_status()
    t = r.text
    i = t.find('"mean_cd"')
    if i < 0:
        raise RuntimeError("drag dashboard: mean_cd not found in page")
    start = t.rfind("[", 0, i)
    depth = 0
    for j in range(start, len(t)):
        if t[j] == "[":
            depth += 1
        elif t[j] == "]":
            depth -= 1
            if depth == 0:
                break
    df = pd.DataFrame(json.loads(t[start:j + 1]))
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.tz_localize(None)
    df = df[["game_date", "year", "num_pitches", "num_games", "mean_cd"]]
    df = df.sort_values("game_date").reset_index(drop=True)
    return df


def build(force: bool = False) -> pd.DataFrame:
    df = scrape()
    if DRAG_PATH.exists() and not force:
        old = pd.read_parquet(DRAG_PATH)
        if len(df) < len(old):
            raise RuntimeError(
                f"drag scrape returned fewer rows ({len(df)}) than stored "
                f"({len(old)}); refusing to overwrite")
    DRAG_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DRAG_PATH, index=False)
    log.info("drag: %d dates %s..%s -> %s", len(df),
             df["game_date"].min().date(), df["game_date"].max().date(),
             DRAG_PATH)
    return df


@app.command()
def main(force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build(force=force)


if __name__ == "__main__":
    app()
