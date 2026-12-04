# hrmodel — calibrated daily home-run probabilities for every MLB starter

Every day of the season, hrmodel estimates **P(batter hits ≥ 1 home run in
this game)** for every starting batter in MLB. It is trained on **447,714
player-games (2016–2026)** built from pitch-level Statcast data, uses
**502 leakage-audited features** (rolling batter and pitcher skill,
matchup, park, weather and lineup context) and a **LightGBM** classifier
with **isotonic + top-end shrink calibration**. The model never sees
betting odds; the market is used only as a benchmark. In daily operation
it produces a ranked board, per-row explanations, and edges against
de-vigged sportsbook prices.

## Headline results — 2024–25 holdout

The deployed model trains on every season, so the honest test is its
configuration's **out-of-time twin**: same features, hyperparameters and
calibration recipe, trained on 2016–2022, calibrated on 2023, never fit on
2024–25. Lower log loss and ECE are better. Full report:
[`docs/results/holdout_2024_25.md`](docs/results/holdout_2024_25.md).

**All 89,082 player-games** (HR rate 11.6%):

| model | log loss | AUC | ECE | top-decile ECE |
|---|---:|---:|---:|---:|
| **hrmodel** | **0.34695** | **0.6329** | 0.0074 | 0.0119 |
| (a) league base rate | 0.35827 | 0.5000 | 0.0058 | — |
| (b) batter HR/PA × mean PA | 0.35061 | 0.6077 | 0.0050 | 0.0050 |
| (c) batter HR/PA × expected PA for lineup slot | 0.34979 | 0.6128 | 0.0045 | 0.0063 |
| (d) previous-season HR rank | 0.35409 | 0.5829 | 0.0107 | 0.0039 |

**Versus the betting market**: the 79,226 rows (88.9%) that have both a
morning and a closing de-vigged consensus price:

| model | log loss | AUC | ECE | top-decile ECE |
|---|---:|---:|---:|---:|
| **hrmodel** | **0.35523** | 0.6281 | **0.0072** | **0.0144** |
| market, morning | 0.35799 | 0.6270 | 0.0250 | 0.0312 |
| market, closing | 0.35793 | 0.6278 | 0.0252 | 0.0307 |
| 50/50 blend of hrmodel + closing | 0.35545 | **0.6321** | 0.0155 | 0.0161 |

**Paired date-block bootstrap vs the closing line.** This resamples the 419
game dates with replacement 10,000 times, using the same machinery as the
project's pre-registered promotion gates:

| comparison | Δ log loss | 95% CI | Δ AUC | 95% CI |
|---|---:|---:|---:|---:|
| hrmodel − closing | −0.00271 | [−0.00339, −0.00201] | +0.0003 | [−0.0027, +0.0033] |
| blend − closing | −0.00249 | [−0.00280, −0.00217] | +0.0042 | [+0.0027, +0.0058] |

What this does and doesn't show:

- **The model's probabilities beat the de-vigged closing line on log loss
  and Brier in every resample.**
- **It does not rank batters better than the market.** The AUC difference
  is indistinguishable from zero.
- **The edge is calibration.** The market's consensus probabilities are
  noticeably miscalibrated (ECE 0.025). On the same rows, even the naive
  baseline (c) scores better log loss than the closing price (0.35780 vs
  0.35793).
- **The model and the market carry partly different information.** The
  blend's significant AUC gain is the evidence for this.

<p align="center">
  <img src="docs/figures/reliability.png" width="520" alt="Reliability diagram: predicted vs observed HR rate in ten equal-count bins, close to the diagonal, with the top bin slightly below it">
</p>

The model is well calibrated in aggregate. Its highest-probability batters
are slightly over-predicted: by +1.1 pp in the top decile, and by +2.4 pp
in the quintile where the model sits furthest above the market (figures
below).

| | |
|---|---|
| ![calibration by predicted quintile](docs/figures/calibration_quintiles.png) | ![model vs market by disagreement quintile](docs/figures/market_edge_buckets.png) |
| ![monthly AUC vs baseline](docs/figures/monthly_auc.png) | ![top-20 features by gain](docs/figures/feature_importance.png) |

## Why this is hard

- **Rare, noisy target.** About 11.5% of player-games contain a home run,
  and even elite sluggers homer in only about a third of their games. Most
  of the outcome is irreducible luck, so a perfect model would still be
  "wrong" most of the time.
- **Accuracy is meaningless here.** Predicting "no HR" for everyone is
  88.5% accurate. The model is judged as a forecaster: log loss and Brier
  score (proper scoring rules), calibration (do 20% predictions come true
  20% of the time?), and AUC for ranking.
- **Small edges.** The gap between a naive baseline and a strong model is
  about 0.003 log loss. Detecting differences that small needs paired
  tests and blocked bootstraps; a single number on a test set isn't
  enough.
- **An efficient benchmark.** Sportsbooks price this market daily. Ranking
  batters better than the market's consensus is the bar for an
  information edge, and the model doesn't clear it (see above).

## Architecture

```mermaid
flowchart LR
    subgraph ingest["Ingest (resumable, idempotent)"]
        SC["Statcast pitches<br/>2015–2026"]
        API["MLB StatsAPI<br/>schedule, lineups, boxscores"]
        WX["Open-Meteo<br/>archive / forecast"]
        ODDS["The Odds API<br/>HR props"]
    end
    SC --> PA["Plate appearances<br/>validated vs official HR totals"]
    PA --> XHR["xHR contact model<br/>P(HR) from EV, LA, spray"]
    PA --> ASOF["As-of rolling features<br/>strictly before first pitch,<br/>empirical-Bayes shrinkage"]
    XHR --> ASOF
    PA --> ZONE["Zone and arsenal fit<br/>monthly surfaces"]
    API --> SLATE
    WX --> SLATE
    ASOF --> SLATE["Slate<br/>one row per batter x game,<br/>502 features"]
    ZONE --> SLATE
    SLATE --> TRAIN["LightGBM<br/>cross-entropy"]
    TRAIN --> CAL["Calibration<br/>isotonic + top-end shrink"]
    CAL --> PRED["Daily predict<br/>ranked board + explanations"]
    ODDS --> DEVIG["De-vig to consensus"]
    DEVIG --> JOIN["Market join<br/>edges, CLV (benchmark only)"]
    PRED --> JOIN
```

| path | what lives there |
|---|---|
| `hrmodel/ingest/` | Statcast, StatsAPI, weather, transactions and park metadata ingestion |
| `hrmodel/build/` | PA table, xHR sub-model, the as-of window engine (`asof.py`), batter/pitcher features, zone fit, slate assembly |
| `hrmodel/model/` | production retrain, calibration, daily predict, canonical evaluation, figures, the market-hybrid shadow |
| `hrmodel/model/production_config.json` | the single tracked source of truth for the production configuration |
| `hrmodel/metrics.py` | the one implementation of every metric and bootstrap used across the project |
| `hrmodel/market/` | odds ingestion, de-vigging, CLV evaluation (never used as model input) |
| `hrmodel/postmortem.py`, `watch.py` | daily grading of archived pre-game boards; an event-driven re-scoring daemon |
| `hrmodel/research/` | feature groups and studies that were evaluated and rejected, kept for the record |
| `hrmodel/tests/` | 156 tests: the leakage and integrity battery, negative controls, config/metric/demo checks |
| `demo/` | scores a bundled slate with the production model; runs on a fresh clone |
| `docs/` | operations runbook, feature dictionary, holdout report, figures |

## Leakage discipline

Every row is one batter in one game, keyed `(batter_id, game_pk)`, so a
doubleheader is two rows with different features. Every feature must be
computable before that game's first pitch.

- **As-of joins with a strict inequality.** Every event (a plate
  appearance, a pitcher appearance) carries its game's scheduled
  first-pitch UTC timestamp. Features are count-window aggregates over
  events strictly before the row's timestamp
  (`merge_asof(allow_exact_matches=False)`). There are no season-level
  joins anywhere.
- **Shrinkage toward a trailing league mean,** never a full-season mean.
- **Brute-force audits.** A test recomputes window stats for 200 random
  rows directly from raw PA data and requires an exact match. Another
  checks that game 2 of a doubleheader sees game 1, never the reverse.
- **Canaries.** Training on shuffled labels must give AUC ≈ 0.5. Features
  shifted to the *next* game must not beat current-game features.
  Weather shifted by a week must not help. A pure-noise feature must not
  reach the top 100 by importance.
- **Pre-registered decisions.** Every feature study was written up before
  it ran, with mechanical selection rules: 10-seed paired tests,
  gain ≥ 2.5 SE. See the lab notebook.

## Known limitations

- **Static park factors.** Park HR factors are Savant 3-year values read
  around 2024 and applied to every season. They partly encode 2022–24
  outcomes, including test season 2024: a mild look-ahead, and
  anachronistic for parks whose dimensions changed.
- **Within-season look-ahead in xHR features.** The xHR sub-model uses
  `season` as an input and is cross-fit with random (not temporal) folds.
  So each batted ball's xHR reflects that season's league-wide HR
  environment estimated from the whole season. The xHR-derived features
  (including the #2 feature by gain) inherit this.
- **Train/serve skew.** Training rows use the actual starting pitcher, the
  actual lineup and archived (observed) weather. Live predictions use
  probable starters, sometimes projected lineups, and forecast weather.
- **Optimistic calibration diagnostics.** Production's calibration folds
  are contiguous date blocks but not forward-chained. Four of the five
  out-of-fold predictions come from models that saw later seasons, so
  production's internal OOF ECE (0.002) is optimistic. The holdout
  numbers above don't have this problem.
- **Reused test set.** 2024–25 was consulted in four research phases, and
  decisions (label choice, calibrator, a feature group) partly rested on
  it. The headline numbers therefore carry some selection optimism. The
  set has since been retired as an arbiter in favour of rolling-origin
  and live grading.
- **No proven betting edge.** Flat-stake ROI is positive at every
  threshold tested, but every 95% CI includes zero (for example +5.0%,
  [−0.3%, +10.6%] at a 2 pp edge threshold). The defensible claims are:
  - calibration quality
  - consistent wins over strong naive baselines
  - a log-loss edge over the de-vigged closing line, with the confidence
    interval above (a calibration edge, not a ranking edge)
  - positive closing-line value (+1.3 to +1.7 pp; CIs exclude zero)

## What I'd do next

1. **Forward-chained calibration:** fit each fold's calibrator only on
   earlier data, and report the honest OOF ECE.
2. **Temporal xHR cross-fitting:** expanding-window folds, with the season
   effect estimated only from prior games.
3. **Era-correct park factors:** compute them as-of from trailing seasons
   instead of a static 2024 snapshot.
4. **Rolling-origin evaluation of the production configuration:** for
   each season 2019–2025, train on all earlier seasons and test on that
   one. Report mean, worst year and years won, replacing the retired
   fixed test set.
5. **A live paper-trading season from Opening Day 2027:** the existing
   daily postmortem grader, pre-registered staking rules, and CLV/ROI with
   day-block CIs on data that postdates every modeling decision.

## Try it

```bash
uv sync                               # Python 3.11 (pinned in .python-version)
uv run python demo/score_sample.py    # score a bundled slate with the production model
uv run pytest                         # data-dependent tests skip without data/
```

The demo needs no data download. It scores the 270 starters of one real
slate (2026-08-04) from bundled derived feature rows, prints the board
with per-row TreeSHAP drivers, and checks it reproduces the pipeline's
stored probabilities exactly. That slate is in-sample for the production
model, so the demo illustrates the prediction path; it is not an
evaluation.

## Data not included

The raw inputs (Statcast pitch data, AAA Statcast, StatsAPI caches, weather
archives and the Odds API archive) total **8.7 GB** and come from
third-party sources with their own terms. They are gitignored, along with
built features and model artifacts; `data/` is local only. Every command
that needs it exits with a message naming what's missing. To rebuild from
scratch:

```bash
uv run python -m hrmodel ingest              # ~6–8 h, polite rate limits, resumable
uv run python -m hrmodel build               # PA table -> xHR -> as-of features -> slates
uv run python -m hrmodel retrain-production  # production model from production_config.json
uv run python -m hrmodel evaluate            # canonical holdout report + figures
uv run python -m hrmodel predict --refresh   # today's board
```

Two pieces have extra requirements:

- **Market features** need an `ODDS_API_KEY` (a paid key) in a local
  `.env`.
- **Shadow comparison columns and the holdout twin** are frozen research
  artifacts. Regenerating them means re-running the research scripts in
  `hrmodel/research/`.

## Further reading

- [`OVERNIGHT_REPORT.md`](OVERNIGHT_REPORT.md): the chronological lab
  notebook. Every phase's pre-registered design, decision rules, results
  and incidents, including the negative results.
- [`docs/results/holdout_2024_25.md`](docs/results/holdout_2024_25.md):
  the full holdout report (top-K hit rates, Brier, betting simulation,
  monthly breakdown).
- [`docs/FEATURE_DICTIONARY.md`](docs/FEATURE_DICTIONARY.md): every
  rolling feature family with numerator, denominator, windows and
  shrinkage constant.
- [`docs/OPERATIONS.md`](docs/OPERATIONS.md): the production runbook
  (daily ritual, weekly retrain, shadow models, evaluation regime).
