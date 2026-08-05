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
def collect_odds(date: str = typer.Option(None, "--date"),
                 for_: str = typer.Option(None, "--for",
                                          help="'tomorrow': capture the "
                                               "night-before 'open' snapshot "
                                               "for that date only")) -> None:
    """Daily market collector: archive catch-up through yesterday + live
    snapshot for today (model stays market-blind). With --for tomorrow:
    only capture tomorrow's posted HR props as its 'open' snapshot."""
    from hrmodel.market.daily_collect import collect

    collect(date, for_)


@app.command("rebuild-zones")
def rebuild_zones() -> None:
    """Rebuild the monthly zone/arsenal surfaces (multi-hour; decoupled
    from the daily predict --refresh path, 2026-08-02 ops fix)."""
    from hrmodel.build import zonefit

    zonefit.build_cell_tables(force=True)
    zonefit.batter_class_events(force=True)


@app.command("retrain-production")
def retrain_production() -> None:
    """Weekly production retrain: rebuild zone surfaces, then alpha=1.0
    on all built slate data, isotonic + top-shrink calibration cross-fit
    on 5 temporal folds (g re-tuned automatically)."""
    from hrmodel.build import zonefit
    from hrmodel.model.production import retrain_production as _retrain

    zonefit.build_cell_tables(force=True)
    zonefit.batter_class_events(force=True)
    _retrain()


@app.command()
def postmortem(date: str = typer.Option(None, "--date")) -> None:
    """Grade archived pre-first-pitch boards against actual HR outcomes
    (read-only report; cumulative tallies in data/reports/postmortem.md)."""
    from hrmodel.postmortem import run

    run(date)


@app.command()
def evaluate() -> None:
    from hrmodel.model.evaluate import evaluate as _evaluate

    _evaluate()


@app.command()
def predict(date: str = typer.Option(None, "--date"),
            refresh: bool = typer.Option(False, "--refresh"),
            min_prob: float = typer.Option(0.08, "--min-prob"),
            player: str = typer.Option(None, "--player",
                                       help="single-player card (fuzzy "
                                            "name match) instead of tables"),
            radar_baseline_pctile: float = typer.Option(
                40.0, "--radar-baseline-pctile",
                help="baseline percentile cap for the under-the-radar table"),
            lambda_: float = typer.Option(
                0.75, "--lambda",
                help="main-board blend weight: "
                     "score = logit(p_model) + λ·lift")
            ) -> None:
    import datetime as dt

    from hrmodel.model.predict import predict_date

    predict_date(date or dt.date.today().isoformat(), refresh=refresh,
                 min_prob=min_prob, player=player,
                 radar_baseline_pctile=radar_baseline_pctile,
                 lambda_=lambda_)


if __name__ == "__main__":
    app()
