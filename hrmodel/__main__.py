"""Top-level make-style CLI: ingest / build / train / evaluate / predict."""

from __future__ import annotations

import logging

import typer

app = typer.Typer(add_completion=False, help="MLB daily HR probability pipeline")


@app.callback()
def _setup() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")


@app.command()
def ingest(update: bool = typer.Option(False, "--update")) -> None:
    """Statcast + schedule + weather backfill (resumable)."""
    from hrmodel.ingest import schedule, statcast, weather

    if update:
        statcast.update()
    else:
        statcast.backfill()
    schedule.backfill()
    weather.backfill()


@app.command()
def build(force: bool = typer.Option(False, "--force")) -> None:
    """PA table -> xHR -> slate (feature store built inside slate)."""
    from hrmodel.build import pa, slate, xhr

    pa.build(force=force)
    xhr.build(force=force)
    slate.build(force=force)


@app.command()
def train(final: bool = typer.Option(False, "--final"),
          quick: bool = typer.Option(False, "--quick")) -> None:
    from hrmodel.model.train import train as _train

    _train(final=final, quick=quick)


@app.command("collect-odds")
def collect_odds(date: str = typer.Option(None, "--date")) -> None:
    """Daily market collector: archive catch-up through yesterday + live
    snapshot for today (model stays market-blind)."""
    from hrmodel.market.daily_collect import collect

    collect(date)


@app.command("retrain-production")
def retrain_production() -> None:
    """Weekly production retrain: alpha=1.0 on all built slate data,
    isotonic calibration cross-fit on 5 temporal folds."""
    from hrmodel.model.production import retrain_production as _retrain

    _retrain()


@app.command()
def evaluate() -> None:
    from hrmodel.model.evaluate import evaluate as _evaluate

    _evaluate()


@app.command()
def predict(date: str = typer.Option(None, "--date"),
            refresh: bool = typer.Option(False, "--refresh"),
            min_prob: float = typer.Option(0.08, "--min-prob")) -> None:
    import datetime as dt

    from hrmodel.model.predict import predict_date

    predict_date(date or dt.date.today().isoformat(), refresh=refresh,
                 min_prob=min_prob)


if __name__ == "__main__":
    app()
