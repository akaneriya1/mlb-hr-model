# hrmodel — operations runbook

_This was the project README until the 2026-12 portfolio restructure; the
portfolio-facing overview is now [`../README.md`](../README.md). Module
paths below refer to the core pipeline; rejected research modules live in
`hrmodel/research/`._

Predicts, for every batter starting in an MLB game on a given date, the
probability that he hits at least one home run in that game. Raw pitch-level
ingestion → leakage-free as-of feature store → calibrated LightGBM →
one-command daily inference.

## Architecture

```
            INGEST (data/raw/, all resumable & idempotent)
  statcast.py     daily Savant pitches -> statcast/season=Y/date=D.parquet
  schedule.py     MLB StatsAPI games / probables / lineups / boxscores
  weather.py      Open-Meteo hourly archive per (venue, season)
  parks.py        static park table (venue, lat/lon, elevation, roof,
                  CF azimuth, HR park factors by hand)
            BUILD (data/interim/, data/features/)
  pa.py           pitches -> one row per plate appearance (+ validation vs
                  official HR totals, must match within 1%)
  xhr.py          contact-quality xHR sub-model (EV/LA/spray only) ->
                  per-BBE xhr, per (batter, game) game_xhr  [label engine]
  asof.py         generic strictly-before-first-pitch window engine
                  (cumsum + merge_asof; the leakage-critical primitive)
  player_day.py   batter/pitcher rolling features, EB shrinkage, platoon
                  splits, pitcher game-stream (velo, rest, usage)
  zonefit.py      7x7 zone damage x location surfaces (monthly), arsenal fit
  slate.py        one row per (starting batter, game_pk) with all blocks
            MODEL (data/models/, data/reports/, predictions/)
  train.py        LightGBM cross_entropy on y_blend, temporal splits,
                  isotonic calibration, alpha tuning + ablation
  evaluate.py     honest test metrics vs 4 baselines, calibration, top-K
  predict.py      daily CLI: schedule + forecast weather + projected
                  lineups -> ranked CSV
```

## Leakage philosophy

The row grain is **(batter_id, game_pk)** — never (batter, date); a
doubleheader is two rows whose features differ. Every feature must be
computable strictly before the game's first pitch:

- Event streams are stamped with the game's scheduled first-pitch UTC time;
  feature queries use `merge_asof(allow_exact_matches=False)`, so a row can
  never see its own game while game 1 of a doubleheader is visible to game 2.
- All rates are as-of rolling windows over raw PA events with
  empirical-Bayes shrinkage toward the *trailing-365-day* league mean —
  never season-level leaderboard joins.
- Zone/arsenal surfaces are refreshed monthly using data through the end of
  the *previous* month.
- Labels may see the game's outcome (that is what labels are); the blended
  target `y = alpha*hr_binary + (1-alpha)*game_xhr` uses the park-neutral
  xHR sub-model, and final probabilities are recalibrated against the pure
  binary outcome on the validation year.
- Temporal splits only: train ≤ 2022, val 2023, test 2024–2025 (see the
  standing evaluation regime below for how candidates are judged now that
  the 2024–25 frozen test is retired as arbiter).
- Enforced by tests (`tests/test_leakage.py`): a 200-row brute-force as-of
  audit, a doubleheader audit, a shuffled-label canary (test AUC must be
  ~0.5), and a time-shift canary (current-game AUC must not materially beat
  next-game AUC). Negative controls (`tests/test_negative_controls.py`,
  Phase 5A): +7-day-shifted weather must not improve a val fit, a pure-
  noise feature must not crack the top-100 gain importances of a
  production-config fit, and post-first-pitch boards / non-reference
  market snapshots are unjoinable in postmortem grading.

## Evaluation regime (standing protocol, formalized 2026-08-05)

The 2024–2025 frozen test set is **retired as an arbiter**. It was
touched once per research phase through Phase 4, and Phase 4's Track 2
consumed it as training data; its recorded numbers remain valid as a
historical record for the artifacts they scored, but no future decision
may cite a new pass over it. Future feature/model candidates are judged
by, in order:

1. **Validation-stage selection (unchanged)**: 10-seed studies on the
   classic split with the mechanical seed-gate — select iff the mean val
   log-loss gain is ≥ 0.0002 AND ≥ 2.5× the SE of the paired per-seed
   differences, simplicity tie-break within 0.0001.
2. **Rolling-origin confirmation (replaces the frozen-test pass)**: for
   each origin year Y in 2019–2025, train on seasons ≤ Y−1 and test on
   season Y, candidate vs reference on identical rows; report the
   per-year Δ log loss plus **mean, median, worst year, and years won**.
   A candidate must win the mean and at least 4 of 7 years, with no
   catastrophic worst year, to reach deployment discussion.
3. **Prequential (2026-forward) grading**: every deployed artifact —
   production and each shadow column — is graded daily by the postmortem
   arbiter on data that postdates every training/selection decision.
   Cumulative paired deltas carry day-block bootstrap 95% CIs; promotion
   rules are pre-registered before the clock starts (see the amended
   p_track2 rule in OVERNIGHT_REPORT.md, Phase 5A Stage 1).

## Full backfill from scratch

```bash
uv sync
uv run python -m hrmodel ingest       # ~6-8h wall clock (2.5s/day politeness)
uv run python -m hrmodel build        # PA ~2min, xHR ~10min, slate ~15min
uv run pytest                          # includes anti-leakage battery
uv run python -m hrmodel train        # ~1-2h (40-config search + alpha grid)
uv run python -m hrmodel evaluate     # canonical holdout report -> docs/results/ (+ docs/figures/)
uv run python -m hrmodel train --final   # live model (after test freeze)
uv run python -m hrmodel predict --date 2026-07-30 --refresh
```

All stages are resumable: re-running skips completed partitions. Statcast
failures land in `data/raw/statcast/_failed_dates.json` and are retried.

Daily inference with a warm feature store runs in well under 5 minutes:
`python -m hrmodel.predict --date YYYY-MM-DD [--refresh]` writes
`predictions/YYYY-MM-DD.csv` ranked by `p_hr` with per-row top-5 feature
contributions and flags (`lineup_projected`, `starter_known`).

## Operations runbook (production)

The production model is `data/models/hr_model/production/`: **alpha=1.0**
(pure `hr_binary` label) with the tuned ablation hyperparameters, retrained
on all built slate seasons, calibrated by isotonic regression fit on pooled
5-fold temporal-block out-of-fold predictions. The predict CLI automatically
prefers `production/` over `live/` over `best/`.

### Daily ritual (three runs, 2026-08-04)

```bash
# ~11:00 ET — morning run (features refreshed through yesterday)
uv run python -m hrmodel collect-odds
uv run python -m hrmodel predict --refresh

# ~16:30 ET — afternoon run (late lineups + night games; fresh market)
uv run python -m hrmodel collect-odds
uv run python -m hrmodel predict

# late night — capture tomorrow's opening HR-prop lines as they post.
# Books post batter_home_runs ~05:00 ET, so a night run often finds
# nothing; the open store is merge-keep-first, so an early-morning
# re-run adds newly posted players without disturbing captured opens.
uv run python -m hrmodel collect-odds --for tomorrow
```

The postmortem grades each game against the latest archived board whose
mtime precedes that game's first pitch, so the afternoon run legitimately
covers night games while early games stay graded against the morning
board — its per-day `late-coverage` line counts homerers only the later
board carried.

The main board is ranked by the blended key
`score = logit(p_model) + λ·lift` (probability + elevation over the
batter's own norm); `--lambda` controls the blend (default 0.75, `λ=0`
reduces to pure p_hr ranking). The under-the-radar table and market
section are unchanged by λ.

`collect-odds` (run before predict for market columns) catches the odds
archive up through yesterday and takes a live `batter_home_runs` snapshot
for today (~1 credit/game live, ~20/game for archive catch-up). The
predict CSV then carries `market_implied`, `market_edge`, best Yes/No
prices + books, and stdout adds both edge tables (model-above-market and
market-overpriced/fade). The model itself never sees market data.

Writes `predictions/YYYY-MM-DD.csv` (rows ranked by `p_hr`, with the
blended `score` column included) and prints, in order: the main board
(blended, 25 rows), the under-the-radar table, and the market comparison
(edges vs de-vigged consensus with `n_books`, plus open→now movement
lists).

The CSV also carries three shadow columns (never used for ranking,
sleepers, or market edges; each degrades to NaN if its artifact is
missing, without breaking the CLI):

- **`p_candidate`** — the shelved Phase 1 research candidate
  (LightGBM+XGBoost+CatBoost logit-average ensemble on the 491 base
  features, trained <=2022, calibrated on 2023;
  `data/models/research/candidate/`, frozen). The Phase 1 decision
  bootstrap found its frozen-test log-loss edge not separable from zero
  (95% CI [-0.00029, +0.00008]); the accumulated daily records are its
  re-evaluation venue.
- **`p_prev`** — the immediately prior production artifact, preserved at
  `production_prev/` by each retrain since the Phase 4 promotion
  (2026-08-05). A live check that the newly promoted model actually
  outperforms what it replaced.
- **`p_track2`** — the Phase 4 Track 2 shadow (`+A3+W2`: 491 base + AAA
  thin-history priors + wave-2 swing metrics, 527 features), single
  seed-42 model trained <=2025, calibrated on its 2026 Mar–Jul holdout,
  FROZEN at that vintage (`data/models/research/p_track2/`; weekly
  retrains never touch it). Its A3/W2 features are computed live and
  strictly as-of at predict time. Deployed for the rookie-slice
  hypothesis (batters with < 200 career MLB BBE, where AAA priors
  halved the overprediction in backtest); the postmortem's MODEL
  ARBITER section grades it daily, rookie slice separately, and
  **>= 21 graded days are required before any promotion discussion**.
  `career_bbe` (career MLB BBE at prediction time) is carried in the
  CSV to key the rookie slice.
`--refresh` (always use it for real picks) incrementally pulls Statcast
through yesterday, rebuilds the current season's schedule + PA table, scores
new batted balls with the persisted xHR model, and force-rebuilds the event
caches — so every feature reflects games through yesterday. Without
`--refresh` the features are as stale as the last refresh. Budget 1-3h for
a refresh (the monthly zone/arsenal cell-table rebuild dominates; the pull
itself is minutes). Run it after lineups start posting (~3-4h before first
pitch) for the fewest `lineup_projected` rows; running earlier is fine,
projected lineups are flagged per row — a same-day re-run without
`--refresh` re-scores in minutes once lineups post.

### Weekly retrain

```bash
uv run python -m hrmodel predict --date YYYY-MM-DD --refresh  # or any refresh
uv run python -m hrmodel.build.slate                          # rebuild current-season slate
uv run python -m hrmodel retrain-production
```

`retrain-production` first rebuilds the monthly zone/arsenal surfaces
(multi-hour step, decoupled from the daily path on 2026-08-02: `predict
--refresh` never rebuilds them anymore and instead WARNS when surfaces
are older than 45 days; `rebuild-zones` runs the step standalone), then
refreshes the transactions/drag stores and rebuilds the Phase 4 Track 1
side-tables, then redoes the production procedure end to end: loads all
built slates joined with the Track 1 features (the promoted 2026-08-05
configuration is **base+T+G+P2, 502 features** — call-up/IL recency,
age, pitching-team travel, drag, starter arm angle; evidence
`data/reports/phase4_final_eval.md`), refits the 5 temporal-fold
cross-fit calibrator, retrains on 100% of rows with the Phase 4
candidate's `best_iter` scaled proportionally to the row count, snapshots
the outgoing artifact to `production_prev/` (served as `p_prev`), and
overwrites `production/` (model + calibrator + feature list + config hash +
`train_data_end` in `meta.json`). Check the logged pooled OOF ECE (overall
and top-decile) after each retrain; drift above ~0.015 overall warrants
investigation before trusting the new artifact. The daily
`predict --refresh` also re-pulls the current season's transactions, the
drag series, and the AAA statcast day files (all best-effort; a feed
outage degrades those features to slightly stale values with a warning
rather than killing the board).

Since 2026-08-02 the shipped calibrator is **v2: isotonic + top-end logit
shrinkage** (`model/calibration.py`, `TopShrinkCalibrator`): calibrated
logits above the raw p90 are shrunk by a scalar `g`, **re-tuned
automatically at every retrain** by pooled held-out top-decile ECE over
the same temporal folds (per-fold tuning is too noisy; pooled-g rule
blessed at Phase 2 review). Shrinkage is monotone, so rankings, top-K
picks, and sleepers are unchanged by construction — only top-end
probability LEVELS move. Frozen-test evidence:
`data/reports/phase2_final_eval.md` (top-decile ECE 0.01221 vs 0.01836
single-isotonic control; all paired bootstrap CIs exclude zero). The
plain isotonic is persisted alongside as `calibrator_v1_isotonic.pkl`;
check the logged `g` after each retrain — historical values ~0.85-0.90,
a sudden move to the grid edge (0.60 or 1.00) warrants a look at the
OOF top decile before trusting the artifact. The weekly retrain does NOT
touch the shadow candidate (`research/candidate/` stays frozen at its
<=2022/2023 vintage by design — its shadow comparison is against a fixed
reference); at a future scheduled retrain, evaluate the accumulated
`p_hr` vs `p_candidate` daily records before deciding whether to adopt the
ensemble procedure into production.

### Hyperparameter re-tune (once or twice a season)

The weekly retrain reuses frozen hyperparameters. Once or twice a season
(e.g. All-Star break and season end), re-tune by temporarily holding out the
most recent full-ish season: set `TRAIN_END_SEASON`/`VAL_SEASON` in
`config.py` so validation is the most recent season, run
`uv run python -m hrmodel train`, compare the new ablation-alpha=1.0 val log
loss against the current production params refit on the same split, and,
if the challenger wins, edit `hrmodel/model/production_config.json`
deliberately (params, and the round reference if it changed) in its own
commit. That tracked file is the ONLY configuration `retrain-production`
reads; `hrmodel train` writing `ablation_alpha1/` no longer affects
production. Restore the config splits and run `retrain-production`;
`tests/test_production_config.py` then checks the new artifact against
the file.

### If predictions look wrong

1. **Ran with `--refresh`?** Stale features are the most common cause.
2. **Check the flags:** many `lineup_projected=1` / `starter_known=0` rows
   mean lineups/probables weren't posted yet — probabilities are legitimate
   but based on projections; re-run closer to game time.
3. **Check the refresh log:** Savant posts yesterday's data with lag; if the
   incremental pull stored 0 rows for yesterday, features silently exclude
   it (safe, but explains "yesterday's HR isn't reflected").
4. **Sanity-scan the CSV:** probabilities should sit roughly in 0.02-0.35
   and sum to roughly the historical daily count of players with an HR
   (~2.1 per game slate-wide, i.e. ~0.116 x rows); the top of the board
   should be established power bats in favorable parks/matchups.
5. **Artifact mismatch:** `production/meta.json` `train_data_end` should be
   recent; a `RuntimeError` about feature columns from `retrain-production`
   means the slate schema changed since tuning — re-tune before promoting.
6. **Escalate:** `uv run pytest` (leakage + negative-control battery).
   As a pipeline smoke check `uv run python -m hrmodel evaluate`
   re-scores the production configuration's out-of-time twin on the
   2024-25 holdout and asserts it reproduces the recorded numbers — a
   plumbing check only; the 2024-25 set is retired as an arbiter (see
   "Evaluation regime") and its numbers must not drive any modeling
   decision. (`evaluate --legacy-stage9` runs the original Stage 9
   report on the retired `best/` model.)

## Feature dictionary (generated from code)

Run `uv run python -m hrmodel.build.feature_dict` to regenerate
[`FEATURE_DICTIONARY.md`](FEATURE_DICTIONARY.md) from the stat definitions. Naming:

| prefix | meaning |
|---|---|
| `b_{stat}_{W}` | batter stat over last W PA (or W BBE for contact stats), EB-shrunk; `_n` = raw denominator; `_prev` = previous season |
| `bh_{stat}_{W}` | same, split vs the opposing starter's hand (doubled shrinkage) |
| `p_{stat}_{W}` | starter stat over last W batters faced; `ph_` = split vs batter side |
| `pg_*` | starter game-stream: `days_rest`, `expected_bf`, `is_starter_role`, `velo_l3`/`velo_30d`/`velo_decline`, `usage_{ff,si,ct,sl,cb,ch,sp}` |
| `pen_{stat}_{W}` | opposing-team relief stats over last W relief BF (PA-weighted availability by construction); `pen_outs_3d` = relief workload |
| `blended_{stat}` | `starter_pa_share`-weighted starter/pen mix |
| `bcls_{fast,break,off}_*` | batter whiff/xwobacon/xhr per pitch class |
| `arsenal_fit_*` | batter class stats ⨯ starter usage vector |
| `zone_fit` | batter damage surface ⨯ starter location distribution |
| context | `expected_pa`, `hr_pf_side`, `elevation_m`, `temp_c`, `wind_out_mps` (positive = out to CF), `wind_cross_mps`, `humidity_pct`, `pressure_hpa`, `roof_likely_closed`, `platoon_adv`, `lineup_slot`, `is_home`, `month`, `is_night` |

Key stats: `barrel_rate`, `pulled_barrel_rate`, `hard_hit_rate`,
`sweet_spot_rate`, `fb_rate`, `avg_launch_angle`, `avg_ev`, `ev_p90`
(normal-approx rolling p90), `xwobacon`, `xhr_per_bbe` ("deserved power"
from the xHR sub-model), `iso`, `hr_per_pa`, `bb_rate`, `k_rate`,
`swing_rate`, `swstr_rate`, `avg_bat_speed`/`fast_swing_rate` (post-2023
ASB, null-tolerant), pitcher `*_allowed` equivalents + `gb_rate`.

## Documented deviations from the original spec

- `wind_out` formula: Open-Meteo reports the direction wind comes FROM, so
  the sign is negated relative to the spec's formula (positive = blowing
  out, physically correct).
- Weather cache is per (venue, season) rather than (venue, date) — one
  archive call per venue-season, same resumability.
- The bullpen block uses a team-relief event stream (last 200/600 relief
  BF) instead of materializing per-game pen rosters — inherently
  PA-weighted toward recently used relievers; `pen_outs_3d` covers load.
- `ev_p90` is a normal approximation from rolling first/second moments
  (exact rolling quantiles are not cumsum-able).
- Official HR totals for validation are fetched from MLB StatsAPI team
  season stats (cached) rather than hard-coded.
- International/special-event venues are kept with neutral park factors and
  `approx=True` flags.

## Expected runtimes (M-series Mac)

| step | time |
|---|---|
| statcast backfill 2015–present | ~6–8 h (network-bound, resumable) |
| schedule + boxscores backfill | ~10 min |
| weather backfill | ~3 min |
| PA build (all seasons) | ~2 min |
| xHR build + crossfit scoring | ~10 min |
| slate build (all seasons) | ~15 min |
| training (full search) | ~1–2 h; `--quick` ~15 min |
| daily predict (warm store) | < 5 min |
