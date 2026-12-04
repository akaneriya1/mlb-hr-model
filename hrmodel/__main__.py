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
    from hrmodel import config
    from hrmodel.build import pa, slate, xhr

    config.require_data("build", config.STATCAST_DIR, config.SCHEDULE_DIR,
                        hint="Run `python -m hrmodel ingest` first (~6-8 h, resumable), then `build`.")
    pa.build(force=force)
    xhr.build(force=force)
    slate.build(force=force)


@app.command()
def train(final: bool = typer.Option(False, "--final"),
          quick: bool = typer.Option(False, "--quick")) -> None:
    """Research search on the classic split (train<=2022, val 2023) -> best/,
    ablation_alpha1/. Does NOT affect production (see production_config.json)."""
    from hrmodel import config
    from hrmodel.model.train import train as _train

    config.require_data("train", config.FEATURES_DIR / "slate", hint="Run `python -m hrmodel ingest` then `python -m hrmodel build` first.")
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
    from hrmodel import config
    from hrmodel.build import zonefit

    config.require_data("rebuild-zones", config.INTERIM_DIR / "pa",
                        config.STATCAST_DIR, hint="Run `python -m hrmodel ingest` then `python -m hrmodel build` first.")
    zonefit.build_cell_tables(force=True)
    zonefit.batter_class_events(force=True)


@app.command("retrain-production")
def retrain_production() -> None:
    """Weekly production retrain: rebuild zone surfaces + Track 1
    side-tables (transactions/drag refreshed first), then the promoted
    502-feature configuration (base+T+G+P2, Phase 4) on all built slate
    data, isotonic + top-shrink calibration cross-fit on 5 temporal
    folds (g re-tuned automatically). The outgoing artifact is preserved
    at production_prev/ and served as the p_prev shadow."""
    import datetime as _dt

    from hrmodel.build import phase4_track1, zonefit
    from hrmodel.ingest import drag as drag_mod
    from hrmodel.ingest import transactions as tx_mod
    from hrmodel.model.production import retrain_production as _retrain
    from hrmodel import config

    config.require_data("retrain-production", config.STATCAST_DIR,
                        config.INTERIM_DIR / "pa", config.FEATURES_DIR / "slate",
                        hint="Run `python -m hrmodel ingest` then `python -m hrmodel build` first.")
    zonefit.build_cell_tables(force=True)
    zonefit.batter_class_events(force=True)
    tx_mod.build_season(_dt.date.today().year, force=True)
    drag_mod.build()
    phase4_track1.build_all()
    _retrain()


@app.command()
def watch(interval: int = typer.Option(300, "--interval",
                                       help="poll interval in seconds"),
          window_start: str = typer.Option("09:00", "--window-start",
                                           help="run-window start, local"),
          window_end: str = typer.Option("23:00", "--window-end",
                                         help="run-window end, local"),
          max_polls: int = typer.Option(0, "--max-polls",
                                        help="stop after N polls "
                                             "(0 = run all day)"),
          date: str = typer.Option(None, "--date")) -> None:
    """Event-driven rescoring daemon (Phase 5D): poll today's
    schedule/lineups, and on material changes to PENDING games only
    (lineup posted/changed, probable changed/announced, game time,
    postponement) pull a live odds snapshot (>= 10 min apart), re-run
    predict in-process, and print a compact CHANGE REPORT. Heartbeat
    every poll; per-day log in data/reports/watch_log/."""
    from hrmodel.watch import watch as _watch

    _watch(interval=interval, window_start=window_start,
           window_end=window_end, max_polls=max_polls, date=date)


@app.command()
def postmortem(date: str = typer.Option(None, "--date")) -> None:
    """Grade archived pre-first-pitch boards against actual HR outcomes
    (read-only report; cumulative tallies in data/reports/postmortem.md)."""
    from hrmodel.postmortem import run

    run(date)


@app.command()
def evaluate(legacy_stage9: bool = typer.Option(
                 False, "--legacy-stage9",
                 help="run the original Stage 9 report on the retired "
                      "alpha=0.8 'best/' research model instead"),
             n_boot: int = typer.Option(10_000, "--n-boot",
                                        help="bootstrap resamples"),
             no_figures: bool = typer.Option(False, "--no-figures")) -> None:
    """Canonical 2024-25 holdout evaluation of the PRODUCTION configuration
    (metrics vs four baselines and the morning/closing market, paired
    date-block bootstrap vs the market, figures). Scores the production
    configuration's out-of-time twin — the deployed artifact itself trains
    on 2024-25, so it cannot be honestly evaluated on them. No training.
    Writes docs/results/holdout_2024_25.{md,json} and docs/figures/."""
    if legacy_stage9:
        from hrmodel.model.evaluate import evaluate as _evaluate

        _evaluate()
        return
    from hrmodel.model.canonical_eval import DataNotAvailable, run

    try:
        run(n_boot=n_boot, figures=not no_figures)
    except DataNotAvailable as e:
        raise SystemExit(str(e)) from None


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

    from hrmodel.model.predict import predict_date, require_predict_data

    require_predict_data()
    predict_date(date or dt.date.today().isoformat(), refresh=refresh,
                 min_prob=min_prob, player=player,
                 radar_baseline_pctile=radar_baseline_pctile,
                 lambda_=lambda_)


if __name__ == "__main__":
    app()
