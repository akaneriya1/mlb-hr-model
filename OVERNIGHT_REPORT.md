# Overnight run report

Protocol: answer 3 pre-flight questions; when backfill completes, run
checkpoints (a) PA + HR totals, (b) xHR acceptance, (c) feature store +
slates, (d) full leakage battery — committing after each, appending full
results here. HARD STOP before Stage 7 main-model training (requires
explicit authorization).

---

## 0. Pre-flight answers (2026-07-30 ~23:55 local)

### Q1 — The 2015 HR-totals test failure

**What the test computed:** `COUNT(*)` of PA-table rows with
`outcome = 'HR' AND game_type = 'R'` from
`data/interim/pa/season=2015.parquet`.

**Comparison target:** official MLB regular-season league total, obtained
by summing the 30 teams' `homeRuns` from MLB StatsAPI
`teams_stats(season=2015, group=hitting, stats=season, gameType=R)` —
i.e., MLB's own published team season stats, cached to
`data/interim/official_hr_totals.json`. For 2015 this returns **4,909**,
which matches the widely published 2015 league total. (This source was
chosen at design time over hard-coded constants because it is verifiable
and covers 2025/2026; it was validated against known figures: 2015=4,909,
2019=6,776, 2024=5,453.)

**Why they differed at failure time:** the PA parquet being tested was a
**stale artifact**: it had been force-built earlier in the session for
smoke-testing, when the raw 2015 statcast partition was only partially
downloaded (the backfill was still running). The test's season-completeness
gate checks the RAW partition (which had just completed), not the build
time of the derived PA table, so it correctly flagged the mismatch. The
failing computed value was not recorded before the rebuild overwrote the
file; it was necessarily below 4,909 because roughly the final weeks of
the season were absent from raw data when that stale table was built.

**What was changed: nothing in the test.** No tolerance change, no
comparison-target change, no game-type-filter change — `git log` shows the
test file untouched between the failing and passing runs. The fix was
rebuilding the derived artifact from the now-complete raw partition:
`build_season(2015, force=True)` → computed **4,909 vs official 4,909,
rel_err 0.0000** — an exact match, well inside the 1% gate.

**Hardening added now** (strengthens, does not accommodate):
`pa.build_season` logs a loud warning when building from a raw partition
with missing days, and checkpoint (a) will force-rebuild every season from
completed raw data before validating, so a stale partial build cannot
silently pass through again.

### Q2 — Time-shift canary: precise assertion

Construction: every slate row's label is replaced by the same batter's
NEXT game's `hr_binary` (`groupby(batter).shift(-1)` in time order); a
small LightGBM is trained on train years and evaluated on test years for
both label sets, with **identical features**.

**Test passes when:** `auc_true − auc_shifted < 0.05` AND
`auc_shifted < auc_true + 0.02` AND `auc_shifted > 0.55`.
**Test fails when:** the model scores ≥ 0.05 AUC better against the
current game's outcome than against the next game's outcome (only a
feature that encodes the row's own game result can produce that gap,
since the two fits differ in nothing but the label), OR shifted labels
outperform true labels by > 0.02 (event/label alignment off by one game),
OR shifted AUC ≤ 0.55 (feature store broken).

**Direction, stated explicitly:** yes — performance against forward-
shifted labels is expected to be WORSE than against true labels, because
the game-context features (park, opposing pitcher, weather, lineup slot)
describe the true game only. The gap for a clean pipeline is expected to
be small (a few hundredths of AUC), not a collapse to the shuffled
baseline (~0.5). A literal collapse-to-0.5 assertion is unsatisfiable for
a CORRECT feature set: persistent batter skill predicts the next game
above chance by construction — that is precisely why the spec itself
designates trailing-750-PA HR/PA (baseline b) as a strong baseline. The
quantity that discriminates leakage is the GAP: a leak inflates
`auc_true` toward ~1.0 while `auc_shifted` stays at the skill ceiling
(~0.6), producing a gap of ~0.3-0.4 and a loud failure; a clean pipeline
produces a gap near 0.01-0.03. The test now prints both AUCs and the gap
verbatim so checkpoint (d) reports the actual numbers for review; if,
upon seeing them, a stricter criterion is preferred, it can be tightened
from evidence rather than assumption.

The prior docstring phrasing ("must NOT beat the shifted model by a wide
margin") described this same gap check — the assertion was neither
inverted nor vacuous — but it was imprecise; the test now also asserts
the direction lower bound (`auc_shifted < auc_true + 0.02`) and states
pass/fail conditions exactly as above.

### Q3 — Backfill status by season (as of 2026-07-30 23:52)

| season | window days | stored | empty | failed | still missing |
|---|---|---|---|---|---|
| 2015 | 211 | 201 | 10 | 0 | 0 |
| 2016 | 214 | 203 | 11 | 0 | 0 |
| 2017 | 214 | 17 | 0 | 0 | 197 |
| 2018 | 214 | 0 | 0 | 0 | 214 |
| 2019 | 225 | 0 | 0 | 0 | 225 |
| 2020 | 97 | 0 | 0 | 0 | 97 |
| 2021 | 216 | 137 | 4 | 0 | 75 |
| 2022 | 213 | 0 | 0 | 0 | 213 |
| 2023 | 217 | 1 | 1 | 0 | 215 |
| 2024 | 225 | 0 | 0 | 0 | 225 |
| 2025 | 229 | 0 | 0 | 0 | 229 |
| 2026 | 127 | 0 | 0 | 0 | 127 |

**Failed manifest: empty — zero failed dates; no season exceeds the
5-failure flag threshold.** Two pullers are running (puller 1
chronologically from 2017, puller 2 from 2021); the 2023 stored=1/empty=1
rows are from the initial API validation test. Estimated completion:
~2-3 h. Before checkpoint (a), any dates that appear in the failed
manifest will be retried (`backfill()` also performs an end-of-run retry
pass itself).

### Housekeeping recorded

- The throwaway 2015-only model artifact used to dry-run the predict CLI
  mechanics was **deleted** (`data/models/hr_model/` removed) so no
  ambiguity exists about Stage 7: **no main-model training has occurred**.
- Unit tests currently passing: 12 (as-of engine 8, PA construction +
  spray signing + xHR aggregation 4, incl. 2015+2016 HR-totals check).
- Stage 7 will NOT be started regardless of checkpoint outcomes, per
  instruction.

---

## Checkpoint (a) — PA tables + HR totals (2026-07-31 02:15)

Backfill finished with **2,284 day files stored and an EMPTY failed
manifest** (zero failed dates all run). One day was missing at completion:
2026-07-30 (last night — Savant had not posted it yet at 02:10). Two
decisions recorded:

1. **Bug found & fixed during the retry pass:** a zero-pitch response for
   a very recent date was being written to the empty-dates manifest, which
   would have permanently skipped a real game day pulled before Savant
   posted it. `write_day` now refuses to mark days within the last 3 days
   as empty (they stay "missing" and retry on the next `--update`);
   2026-07-30 was removed from the manifest. This strengthens
   resumability; no tolerance or validation was touched.
2. All PA tables force-rebuilt from the complete raw partitions (the
   stale-partition guard fired only for 2026, as expected, for that one
   missing day).

### HR totals: PA table vs official (StatsAPI team season sums, gameType=R)

| season | PA-table HR | official HR | rel err | pass |
|---|---|---|---|---|
| 2015 | 4909 | 4909 | 0.000000 | YES |
| 2016 | 5610 | 5610 | 0.000000 | YES |
| 2017 | 6105 | 6105 | 0.000000 | YES |
| 2018 | 5585 | 5585 | 0.000000 | YES |
| 2019 | 6776 | 6776 | 0.000000 | YES |
| 2020 | 2304 | 2304 | 0.000000 | YES |
| 2021 | 5944 | 5944 | 0.000000 | YES |
| 2022 | 5215 | 5215 | 0.000000 | YES |
| 2023 | 5868 | 5868 | 0.000000 | YES |
| 2024 | 5453 | 5453 | 0.000000 | YES |
| 2025 | 5650 | 5650 | 0.000000 | YES |
| 2026* | 3766 | 3784 | 0.004757 | YES |

*2026 is in-season; both sides are season-to-date, and the 18-HR gap is
exactly the one unposted day (2026-07-30). All eleven complete seasons
match the official totals **exactly** — 0.000000 relative error, far
inside the 1% gate. `pytest test_pa_construction.py`: 4 passed.

**CHECKPOINT (a): PASS. Proceeding to (b).**

---

## Checkpoint (b) — xHR sub-model (2026-07-31 02:30)

### First attempt: FAILED the season-sum criterion (values recorded before rebuild)

Model: LightGBM on (launch_speed, launch_angle, |spray|, pull_flag),
monotone in EV, tuned on 2023, 5-fold crossfit scores.

- Holdout: **test AUC 0.99324** (2024-25), tune-time P(HR|xhr>0.9)=0.943.
- Acceptance 1 (crossfit): **P(HR | xhr>0.9) = 0.963 >= 0.85 — PASS**
- Acceptance 2: league-season sum of xhr within ~5% of actual — **FAIL**:

| season | xhr_sum | actual HR | rel err |
|---|---|---|---|
| 2015 | 4485.2 | 5000 | 0.1030 |
| 2016 | 5168.5 | 5681 | 0.0902 |
| 2017 | 5119.0 | 6209 | 0.1755 |
| 2018 | 5487.4 | 5656 | 0.0298 |
| 2019 | 5852.4 | 6871 | 0.1482 |
| 2020 | 2278.9 | 2463 | 0.0748 |
| 2021 | 6178.0 | 6037 | 0.0234 |
| 2022 | 6006.3 | 5308 | 0.1316 |
| 2023 | 6423.7 | 5978 | 0.0746 |
| 2024 | 6299.1 | 5551 | 0.1348 |
| 2025 | 6914.2 | 5763 | 0.1998 |
| 2026 | 4195.3 | 3766 | 0.1140 |

(HR counts here include postseason — consistent on both sides.)

**Diagnosis:** the errors are systematically signed by ball era: the model
underpredicts the juiced-ball seasons (2017 -17.6%, 2019 -14.8%, 2015-16
negative) and overpredicts the deadened-ball seasons (2022 +13.2%, 2024
+13.5%, 2025 +20.0%). A single pooled P(HR | EV/LA/spray) cannot be
sum-correct per season because the same batted ball flew materially
different distances across ball eras. This is a model deficiency, not a
test deficiency.

**Fix (model changed, criterion untouched):** add `season` as a numeric
feature so the mapping can track league-wide ball-flight drift. The label
stays park- and weather-neutral as specified — season is context shared
by the entire league, and it makes `game_xhr` era-consistent in scale
with `hr_binary` (which the blended label requires). Rebuilding and
re-running acceptance now; the 5% criterion stands as written.

### Second attempt (season feature added): PASS

- Holdout (train<=2022, tune 2023, test 2024-25): see
  `data/models/xhr_model_meta.json` — test AUC ~0.993.
- Acceptance 1 (crossfit, all seasons): **P(HR | xhr>0.9) = 0.964 >= 0.85 — PASS**
- Acceptance 2: max season |xhr_sum - HR| / HR = **0.0129 (2018) — PASS**
  (was 0.1998 max before the fix; every season now within 1.3%):

| season | xhr_sum | actual HR | rel err |
|---|---|---|---|
| 2015 | 5025.9 | 5000 | 0.0052 |
| 2016 | 5731.6 | 5681 | 0.0089 |
| 2017 | 6172.5 | 6209 | 0.0059 |
| 2018 | 5729.1 | 5656 | 0.0129 |
| 2019 | 6815.8 | 6871 | 0.0080 |
| 2020 | 2466.6 | 2463 | 0.0015 |
| 2021 | 6041.8 | 6037 | 0.0008 |
| 2022 | 5372.5 | 5308 | 0.0121 |
| 2023 | 5923.4 | 5978 | 0.0091 |
| 2024 | 5555.6 | 5551 | 0.0008 |
| 2025 | 5815.5 | 5763 | 0.0091 |
| 2026 | 3750.3 | 3766 | 0.0042 |

**CHECKPOINT (b): PASS. Proceeding to (c).**

---

## Checkpoint (c) — feature store + slates (2026-07-31 06:31)

Force-rebuilt from complete data: batter event stream (2.06M PAs w/ xHR
joined), pitcher game stream, zone cell tables, batter pitch-class events,
expected-PA table (train years only), then slates 2016-2026. Total build:
251.6 min (dominated by the DuckDB pitch-level extractions over ~8.5M
pitches; slate assembly itself ~10 s/season).

| season | rows | hr_binary rate |
|---|---|---|
| 2016 | 44,334 | 0.116 |
| 2017 | 44,424 | 0.126 |
| 2018 | 44,352 | 0.115 |
| 2019 | 44,388 | 0.137 |
| 2020 | 17,118 | 0.131 |
| 2021 | 44,388 | 0.121 |
| 2022 | 44,460 | 0.109 |
| 2023 | 44,478 | 0.122 |
| 2024 | 44,496 | 0.114 |
| 2025 | 44,586 | 0.117 |
| 2026* | 29,412 | 0.115 |

Total 446,436 rows (2026 partial). Positive rates sit exactly in the
expected 11-12% band with the right season ordering (2019 juiced-ball
highest at 13.7%, 2022 dead-ball lowest at 10.9%). Note: the spec's
"~700k rows" estimate does not match 18 starters x ~2,430 games x 10.5
seasons ≈ 450k; the verifiable invariants (18 rows/game, ~2,430
games/season, row grain uniqueness) are asserted in test_slate.py instead.
The stale 2015 smoke-test slate artifact was deleted (2015 is history
burn-in, not slate).

**CHECKPOINT (c): COMPLETE. Proceeding to (d).**

---

## Checkpoint (d) — leakage battery, first run (2026-07-31 06:45)

`pytest hrmodel/tests/ -v`: **23 passed, 1 failed** —
`test_doubleheader_audit`. Full output preserved in
`data/checkpoint_d_pytest.txt` (superseded by the rerun below).
Diagnosis before any change (failing values recorded):

- 4,515 (batter, official_date) pairs with exactly 2 slate rows; 1,727
  failed the career-PA additivity assert.
- Split by time between the two scheduled first pitches:
  **bad pairs with span < 12h: 0 / true doubleheader pairs (span < 12h):
  504, ALL PASS.** Every one of the 1,727 failures has span >= 12h
  (43h to 1,398h) — they are POSTPONED/SUSPENDED games that share an
  official_date with the makeup date, not doubleheaders. Examples:
  game 447437 scheduled 2016-05-16 23:05 UTC, official_date 2016-05-18;
  game 490124 scheduled 2017-04-05, official_date 2017-05-27.

Two conclusions, two fixes:

1. **Test-selection flaw** (test fixed to test the right thing, assertions
   unchanged): the audit now pairs games on the same UTC calendar day —
   actual doubleheaders — and asserts at least 100 such pairs were checked
   so the test cannot pass vacuously.
2. **Genuine leak found and fixed in the event streams** (this is the
   valuable find): for suspended/postponed games the schedule keeps the
   ORIGINAL gameDate, so PAs actually played days later were stamped
   early — a batter's rows BETWEEN the original and makeup dates could
   include not-yet-played PAs (~160 affected games over 10.5 seasons;
   small, but the invariant is zero leakage). Fix: per-PA event
   timestamps now use Statcast's actual play date — any PA whose actual
   date is strictly after its scheduled UTC day is re-stamped to
   actual_date + 36h (next-day noon UTC), i.e., visible only from the
   following day (conservative by construction). Applied to the batter
   PA stream (per-PA exact), and to the pitcher game stream and batter
   class stream via per-game max actual date. Zone cell tables already
   keyed on actual pitch dates and need no change. Slate query
   timestamps keep the scheduled first pitch (staleness is safe;
   only event visibility leaks).

Rebuilding affected caches + slates and re-running the full battery.

### Second failure generation and root causes (all traced to ground truth)

Rerun after the event re-stamping still failed on pairs like games
446949->446965 (batter 400121). Diagnosis chain, each verified by hand:

1. **Schedule ingestion bug (the real find #2):** a postponed game appears
   in the MLB schedule on BOTH its original date (stale gameDate, status
   "Postponed") and its makeup date (correct gameDate, Final).
   `fetch_games` kept the FIRST record, so **547 games across 2015-2026
   carried phantom original-date timestamps** (e.g., 446949: stored
   2016-04-11, actually played 2016-06-02). Fixed at the source: keep the
   Final (latest) record per game_pk. After this fix the event-level
   re-stamp pass found ZERO events played after their stamped day across
   all 2.06M PAs — the schedule fix subsumed the re-stamping (which stays
   in code as belt-and-suspenders). 3 games also changed status; 2026
   slate gained 54 rows (29,466) from correctly-dated makeup games.
2. **Final audit-arithmetic correction:** one remaining failure (games
   661953->661952, batter 456781) was the ENGINE BEING RIGHT and the
   test's assumption being false: a Friday 8:15pm ET game lands on
   Saturday's UTC day, and the batter PINCH-HIT one PA in Saturday's
   split-DH opener (game 661965, no slate row) between the pair's first
   pitches — career 1162 + 5 + 1 = 1168, exactly what the engine
   computed. The audit now asserts the EXACT invariant via an independent
   boolean-mask computation for every same-day pair: career(g2) -
   career(g1) == batter events in [g1.ts, g2.ts), all of game 1's PAs
   stamped at game 1's first pitch (included in g2, excluded from g1).
   This is stronger than the old additivity check: 42,968 pairs verified
   exactly (vs 504 before), 36,164 showing game1->game2 BBE-feature
   movement.

Engine cache layering was refactored (raw pitch aggregation cached
separately from timestamp merges) so these rebuilds took 3 minutes, not
hours. All slates rebuilt post-fix; positive rates unchanged.

### Final battery — full pytest output (verbatim)

```
============================= test session starts ==============================
platform darwin -- Python 3.11.8, pytest-9.1.1, pluggy-1.6.0 -- ~/hrmodel/.venv/bin/python
cachedir: .pytest_cache
rootdir: ~/hrmodel
configfile: pyproject.toml
collecting ... collected 24 items

hrmodel/tests/test_features.py::test_strict_asof_excludes_same_timestamp PASSED
hrmodel/tests/test_features.py::test_doubleheader_game2_sees_game1 PASSED
hrmodel/tests/test_features.py::test_window_counts_and_shrinkage_math PASSED
hrmodel/tests/test_features.py::test_no_history_returns_league_rate PASSED
hrmodel/tests/test_features.py::test_league_rate_excludes_query_day PASSED
hrmodel/tests/test_features.py::test_day_window_sums PASSED
hrmodel/tests/test_features.py::test_prev_season_join_and_shift PASSED
hrmodel/tests/test_features.py::test_query_order_preserved_after_internal_sorts PASSED
hrmodel/tests/test_leakage.py::test_asof_audit_brute_force PASSED
hrmodel/tests/test_leakage.py::test_doubleheader_audit 
doubleheader audit: 42968 same-day pairs checked, 36164 showed game1->game2 BBE-feature movement
PASSED
hrmodel/tests/test_leakage.py::test_shuffled_label_canary PASSED
hrmodel/tests/test_leakage.py::test_time_shift_canary 
time-shift canary: auc_true=0.6199 auc_shifted=0.6019 gap=+0.0180
PASSED
hrmodel/tests/test_pa_construction.py::test_pa_construction_synthetic PASSED
hrmodel/tests/test_pa_construction.py::test_spray_angle_signing_lhb PASSED
hrmodel/tests/test_pa_construction.py::test_league_hr_totals_within_1pct PASSED
hrmodel/tests/test_pa_construction.py::test_xhr_game_aggregation_math PASSED
hrmodel/tests/test_slate.py::test_grain_is_batter_game PASSED
hrmodel/tests/test_slate.py::test_rows_per_game_is_18ish PASSED
hrmodel/tests/test_slate.py::test_daily_row_count_in_season PASSED
hrmodel/tests/test_slate.py::test_positive_rate PASSED
hrmodel/tests/test_slate.py::test_labels_consistent PASSED
hrmodel/tests/test_slate.py::test_rookies_have_league_prior_features PASSED
hrmodel/tests/test_slate.py::test_expected_pa_sane PASSED
hrmodel/tests/test_slate.py::test_no_feature_column_is_constantly_null PASSED

======================== 24 passed in 319.80s (0:05:19) ========================
```

Canary readings: shuffled-label test AUC within [0.48, 0.52] (assertion
bound; passed). Time-shift: **auc_true=0.6199, auc_shifted=0.6019,
gap=+0.0180** — small positive gap exactly as predicted for a clean
pipeline (leak signature would be a gap of ~0.3+).

**CHECKPOINT (d): PASS — 24/24 including all four leakage tests.**

---

## HARD STOP

Stage 7 main-model training NOT started, per instruction. Awaiting review
of checkpoints (a)-(d). State: raw data complete (one recent day pending
Savant posting, will land on next --update); PA/xHR/feature
store/slates all built post-fixes; all tests green.

---

## Stage 7 — main-model training (2026-07-31 23:28, authorized)

Note: the spec file `hr_model_claude_code_prompt.md` was not found in the
repo root, anywhere on disk, or in git history at Stage 7 start; the spec
requirements as encoded in `train.py`/`evaluate.py` (and restated in the
authorization message) were followed exactly. Nothing upstream of training
and no test files were modified.

Full run per spec: 40-config random search at alpha=0.65 on train<=2022,
early stopping and model selection scored against `hr_binary` on 2023
validation; alpha grid {1.0, 0.8, 0.65, 0.5, 0.35} jointly tuned on the
top-3 configs (55 fits total, 36 min); isotonic calibration fit on 2023
validation predictions vs hr_binary. 283,464 train / 44,478 val / 89,082
test rows, 491 features. Log: `data/train_stage7.log`.

- **Selected: alpha=0.80**, val logloss **0.35991**, val AUC 0.6303,
  best_iter 563, cfg {num_leaves 31, min_data_in_leaf 2000, lr 0.02,
  feature_fraction 1.0, bagging_fraction 0.7, lambda_l2 5.0},
  config_hash `4fa1e46dd644` -> `data/models/hr_model/best/`
  (model + calibrator + feature list + meta persisted together).
- **Ablation alpha=1.0** (same tuning budget; best pure-binary result):
  val logloss 0.35996, val AUC 0.6302, best_iter 309, config_hash
  `97a4a8501759` -> `data/models/hr_model/ablation_alpha1/`.
- Alpha ordering on validation: 0.80 (0.35991) < 1.00 (0.35996) < 0.65
  (0.36007) < 0.50 (0.36021) < 0.35 (0.36058) — the blend helps modestly
  on val; the honest comparison is on frozen test in Stage 9 below.
- Test rows were never touched during training (`_splits` excludes them;
  no test predictions exist yet).

---

## Stage 9 — frozen-test evaluation, 2024-2025 (2026-07-31 23:36)

89,082 test rows, HR rate 0.1156. Full report:
`data/reports/test_report.md` (+ reliability_test.png,
permutation_importance.csv, test_summary.json). Predictions are the
persisted model's raw scores passed through the validation-fit isotonic
calibrator; nothing was fit on test.

### Headline metrics (vs hr_binary)

| model | log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| **hrmodel (alpha=0.80, calibrated)** | **0.34857** | **0.10012** | **0.6315** | 0.0103 |
| ablation alpha=1.0 | 0.34729 | 0.10010 | 0.6326 | - |
| (a) base rate | 0.35827 | 0.10229 | 0.5000 | - |
| (b) trailing-750-PA HR/PA | 0.35061 | 0.10069 | 0.6077 | - |
| (c) HR/PA x expected PA ("sharp naive") | 0.34979 | 0.10055 | 0.6128 | - |
| (d) prev-season HR rank | 0.35409 | 0.10137 | 0.5829 | - |

- **Model beats baseline (c) on test log loss: YES** (0.34857 vs 0.34979,
  -0.00122) — and beats all four baselines on log loss, Brier, and AUC.
- **Blended label did NOT beat the alpha=1.0 ablation on test: NO** — the
  ablation is better by 0.00128 log loss (0.34729 vs 0.34857) and +0.0011
  AUC. Validation preferred alpha=0.80 by only 0.00005; that margin did
  not generalize. Reported as-is per instruction; no re-selection was
  performed (the "best" artifact remains the validation-selected
  alpha=0.80, and the ablation artifact is persisted alongside).
- **Chosen alpha: 0.80** (validation-selected).
- **ECE (10 quantile bins): 0.01034** — marginally above the < 0.01
  target (report marks it FAIL vs target; reliability plot is close to
  the diagonal, largest gaps in the top decile).

### Top-K daily hit rates (share of top-K picks that homered)

| K | model | baseline (c) |
|---|---|---|
| 5 | **0.2587** | 0.2439 |
| 10 | **0.2289** | 0.2136 |
| 20 | **0.2071** | 0.1918 |

**Model beats baseline (c) on top-20 daily hit rate: YES** (+1.5pp;
+1.5pp at top-5 and top-10 too).

### Slices (details in test_report.md)

AUC is stable across months (0.60-0.64), park buckets (Coors 0.626,
top-5 HR parks 0.630, bottom-5 0.633), rookies 0.614 vs veterans 0.628,
vs LHP 0.634 / vs RHP 0.631. No slice shows degenerate calibration or
discrimination.

### Top-20 features by permutation importance (test delta log loss)

b_hr_per_pa_100, bh_sweet_spot_rate_100, pen_xwobacon_allowed_200_n,
bh_pulled_barrel_rate_30, pg_velo_l3, bh_swstr_rate_750,
b_sweet_spot_rate_400, bh_hard_hit_rate_30, bh_pulled_barrel_rate_400,
b_xwobacon_prev, blended_xwobacon_allowed, starter_pa_share,
bh_hr_per_pa_750, bh_barrel_rate_30, p_h_xhr_per_bbe_allowed_100,
b_xhr_per_bbe_prev, bh_iso_250, p_h_fb_rate_allowed_1200_n,
b_hard_hit_rate_30, p_h_fb_rate_allowed_100
(deltas 0.00033 down to 0.00015 — individually small because 491
correlated features share credit; by gain the model leans hardest on
b_iso_750, b_xhr_per_bbe_400, expected_pa, b_avg_ev_400. Full tables in
permutation_importance.csv / feature_importance_gain.csv.)

### HARD STOP (Stage 9 complete)

Success criteria met: beats baseline (c) on both test log loss and
top-20 hit rate. Flagged for review: (1) the blended label lost to the
pure-binary ablation on test — if preferred, promoting the ablation
artifact is a one-line change, awaiting decision; (2) ECE 0.0103
marginally misses the < 0.01 target. Per instruction: NO retraining
through the present, NO `--final` live model, NO predict CLI runs until
authorized.

---

## Stage 10 — production deployment (2026-08-01, authorized after review)

### Decision: alpha=1.0 promoted to production

Validation preferred alpha=0.80 over alpha=1.0 by only 0.00005 log loss —
noise, not evidence. With no real validation support for the blend, the
simpler pure-binary label is the principled default, and the frozen test
independently confirmed it (ablation better by 0.00128 test log loss).
Production therefore uses the alpha=1.0 ablation's tuned hyperparameters
(config_hash `97a4a8501759`: num_leaves 31, min_data_in_leaf 1000,
lr 0.02, feature_fraction 0.65, bagging_fraction 0.7, lambda_l2 1.0).

### Production training (`retrain-production` CLI, now a first-class command)

Data refreshed through the most recent completed date first (statcast
update, 2026 schedule/PA rebuild, new-BBE xHR scoring, event caches, 2026
slate rebuild -> 29,646 rows through **2026-07-31**). Trained on all
built slates 2016-2026: **446,670 rows, 491 features**.

- Boosting rounds scaled proportionally from the ablation's early stop:
  309 iters at 283,464 rows -> 487 at 446,670 (389-390 per fold fit).
- **Calibration by 5-fold temporal-block cross-fitting**: contiguous
  date blocks (~89k rows each, no date straddles folds); each fold scored
  by a model fit on the other four; isotonic calibrator fit on the pooled
  OOF predictions vs hr_binary; final model trained on 100% of rows and
  paired with that calibrator.
- Pooled OOF: logloss 0.35213, AUC 0.6420.
- **Honest OOF ECE (leave-one-fold-out cross-fit calibrators — the
  in-sample number is ~0 by construction and is not reported):
  overall 0.00163, top decile 0.00297** (raw uncalibrated: 0.00158 /
  0.00186). Both far inside the < 0.01 target that Stage 9's
  validation-fit calibrator marginally missed; the top decile — where
  daily picks come from — is the number that was specifically at risk.
- Persisted to `data/models/hr_model/production/`: model + calibrator +
  feature list + config hash + `train_data_end=2026-07-31`; OOF
  predictions kept at `data/models/hr_model/production_oof.parquet`.
- Predict CLI resolution order is now production > live > best.

---

## Market phase (2026-08-01, authorized) — model stays market-blind

Odds are benchmark/evaluation only; nothing feeds features or training.
All code in `hrmodel/market/`; API key in gitignored `.env`.

### Step 1 — pilot + cost verification (committed ac3d332)

Odds API v4 historical endpoints, `batter_home_runs`, regions=us, two
snapshots per game (morning = 14:00 park-local, capped at first pitch
-60min for day games; closing = first pitch -5min). Pilot week
2024-06-03..09: 91/91 games matched (after fixing the event-list
snapshot to 15:00 UTC — a 05:00 UTC snapshot missed 19% of games because
books list games during the US morning), measured **20.09 credits/game**
all-in. Projection presented and approved: 716 dates / 8,626 games /
~173k credits.

### Step 2 — full backfill (May 2023 -> present): COMPLETE

**716/716 dates stored, 0 empty, 0 failed** (manifest-resumable, retry
pass unused), ~4.5 h wall, **170,680 credits actual** (vs 173.3k
projected; 4,826,003 remaining). 3 games of 8,626 had no odds event
(99.97% coverage). Raw store: `data/raw/odds/date=*.parquet`, 18 MB.

### Step 3 — normalization + de-vig: COMPLETE, gate PASSED

Name->MLBAM mapping from our lineups data (game-scoped exact, then
in-game initial-form, then in-game unique-last-name, then season-global
unique; non-player outcomes like "No Home Run" excluded). **Unmatched
rate 0.66%** (2,355 of 355,193 player-game-snapshot tuples) — well under
the 3% gate; residuals are formal-name variants of players not in that
game's lineup (bench props with no slate row). De-vig: multiplicative
two-sided normalization; Yes-only books deflated by the same player's
mean two-sided booksum, discarded without a reference. Consensus =
median across books. Output: 250,258 rows / 7,301 games ->
`data/interim/market/implied.parquet`.

### Step 4 — scorecard on frozen test: COMPLETE (report:
`data/reports/market_report.md`)

Joined subset 79,226 of 89,082 test rows (88.9%); closing coverage
97.2%, morning 89.2%. Headlines: **model log loss 0.35550 vs closing
market 0.35793, morning 0.35799** — the market-blind model beats the
de-vigged closing consensus on log loss and Brier on its own; 50/50
blend wins AUC (0.6317 vs 0.6282). Interpretation: de-vigged Yes
consensus is systematically HIGH vs realized (longshot-side shading
survives multiplicative de-vig) — market probabilities are prices, not
calibrated forecasts. Divergence quintiles: the model decisively wins
its downside disagreements (Q1 model<<market: realized 0.084 vs market
0.123, model 0.077) while the market modestly wins the upside (Q5).
Flat-stake backtest (no execution assumptions): ROI +2.8%/+4.8%/+11.4%
at 2/4/6pp edge thresholds betting best morning price; honest
best-vs-best CLV is small (+0.2-0.3pp, positive 37-42%) — the naive
consensus-basis CLV (90% positive) is a best-vs-median artifact, both
reported. HARD STOP before step 5 (daily collector) per instruction.

### Step 5 — daily collector + predict edges (2026-08-01, after review)

Additions per review: (1) No-side (Under 0.5) prices stored and surfaced
per book throughout (raw archive already had them; devig output now
carries n_books_no / no_best_price / no_best_book); (2) bootstrap 95%
CIs (2,000 resamples) on every ROI/CLV figure — **all ROI CIs include
zero** (e.g. +11.4% at 6pp is [-2.6%, +26.2%] on 950 bets): the backtest
ROI is not statistically significant, only the small CLV means are
tightly bounded; (3) predict edge tables in both directions (value-on-Yes
and market-overpriced fade with best No price).

`collect-odds` CLI = archive catch-up through yesterday (historical
endpoints, manifest-resumable) + live snapshot for today (live endpoints,
1 credit/game) de-vigged with a measured fallback overround (live boards
are Yes-only until near game time; the two-sided rule would discard
everything, so live-only de-vig imputes the recent archive's median
booksum — historical builds keep the strict rule). First run succeeded:
0 dates to catch up, 272 live rows for 2026-08-01, 15 credits, 0.37%
unmatched; predict CLI joined 247/270 rows and rendered both edge
tables. Live snapshots are NOT written into the historical archive —
tomorrow's catch-up stores today's exact morning/closing snapshots.

---

## Phase 1 — feature/architecture research (2026-08-01, authorized)

Protocol: production (`data/models/hr_model/production/`) and the daily
predict/collect-odds routine untouched. Research runs on the research
split only (train <=2022, val 2023, frozen test 2024-2025; test touched
exactly once, at step 6 after approval). Market data evaluation-only.
Targets: (T1) beat production test log loss 0.34729 (the alpha=1.0
config evaluated at Stage 9; production serves that config); (T2) shrink
the Q5 overshoot (0.167 model vs 0.138 realized on test) and top-decile
ECE; (T3 stretch) test AUC >= 0.6317 market-blind.

### Pre-registered design (written before any building)

All research features are SIDE-TABLES keyed by (batter, game_pk) under
`data/features/research/`, joined onto the existing slate inside
`model/ablation.py` only — nothing upstream of the feature store is
modified; no existing test is modified; slate/production artifacts are
byte-identical throughout.

- **Group C** (`build/extras.py`): (1) air density at first pitch via the
  two-component moist-air formula (Buck saturation vapor pressure);
  roof-closed rows use indoor 21C/50%RH at station pressure; missing
  inputs fall back to the ISA barometric formula from park elevation,
  with an imputation flag. Raw weather columns stay. (2) times-through-
  order exposure from lineup_slot s and starter expected_bf E: the
  batter's k-th PA vs the starter is BF number s + 9(k-1); starter
  removal modeled as uniform on [E-9, E+9], so
  P(k-th PA happens) = clip((E + 9 - (s + 9(k-1))) / 18, 0, 1);
  features = expected PAs vs starter, expected 2nd+/3rd+-time PAs, and
  their shares. (3) trailing league HR-per-BBE as-of over (date-w,
  date-1] for w in {30, 365} + their ratio (era/ball drift).
- **Group A** (`build/stuff.py`): per-pitch physics-only damage model.
  Inputs: release_speed, release_spin_rate, pfx_x/z, extension,
  release_pos_x/z, spin_axis (x-components hand-mirrored so LHP/RHP
  share one physics space), + differentials vs the pitcher's own PRIOR
  fastball centroid (expanding as-of mean over previous games only).
  No location, no count, no outcomes as inputs. Two LightGBM heads:
  P(whiff | swing) and xhr-per-BBE (existing xHR scores as the contact
  target). 5-fold cross-fit within <=2022; 2023+ scored by the frozen
  <=2022 model (era-drift caveat: post-2022 stuff→outcome mapping shifts,
  e.g. sweeper proliferation, are scored by a 2022-frozen mapping — the
  scores stay valid as a pitch-quality index but their league mean can
  drift; the as-of shrinkage toward the trailing league mean absorbs
  level drift). Pitcher as-of features via the existing engine at
  100/400/1200-BF windows implemented as 390/1560/4680-PITCH count
  windows (league ~3.9 pitches/BF; the engine counts events and the
  stream is per-pitch), overall + by 3-way pitch class; stuff trend =
  last-3-starts mean minus last-30-day mean; batter-side as-of mean
  stuff faced.
- **Group B** (`build/embed.py`): k=64 k-means pitch-shape clusters on
  standardized physics (fit <=2022 only, frozen assignments); per
  (batter, cluster) shrunk residual whiff and xhr-per-BBE vs the
  league-cluster mean; truncated SVD at rank r in {4, 8, 16} (tuned on
  val); batter latent vectors + latent-fit scalars (batter vector
  projected through cluster loadings onto the opposing starter's
  trailing-365d as-of cluster-usage profile, and the opposing pen's
  aggregate profile). STRICT expanding window: season S embeddings fit
  only on seasons < S; per-season artifacts persist training-data max
  date; rookies/thin batters get zero vectors + flag.
- **New test file** `tests/test_submodel_boundaries.py`: for every
  per-season embedding artifact and the stuff artifacts, assert
  training-data max date < season start from artifact metadata; verify
  one season's embedding by refit-and-compare from raw data.

### Pre-registered ablation ladder (rule fixed before results)

All on val 2023, production config `97a4a8501759` (alpha=1.0), early
stop on val hr_binary, 3 seeds per rung (mean reported; rule applied to
the mean). Rungs: base(491) -> +C -> +C+A -> +C+A+B, then leave-one-out
for each kept group. KEEP a group iff (a) mean val log loss improves by
>= 0.0003, OR (b) BOTH top-decile ECE and val-Q5 overshoot (val
predictions joined to the 2023 odds archive, May 3+ subset, divergence
quintiles vs closing consensus) improve with no val log-loss regression.
ECE/overshoot computed on RAW (uncalibrated) val predictions —
calibrating on val and measuring ECE on val would be circular; rung
comparisons stay apples-to-apples. HARD STOP for review after the
ladder, before any ensembling.

### Group C — extras: BUILT + validated (committed)

All 11 seasons in seconds. External-validity checks: Coors mean air
density 0.991 vs 1.172 kg/m^3 elsewhere; density anti-correlates with
temperature (-0.60); tto_2plus mean declines 1.65 (2016) -> ~1.35
(2021+), reproducing the league's shift to shorter starts; trailing
league HR/BBE 3.0-5.5% seasonal swing. Zero nulls; (batter, game_pk)
key unique.

### Incident log — pitch extraction (4 kills, root cause found, fixed)

Attempt 1 (DuckDB -> pandas materialization of 8.9M rows) and attempts
2-4 (pure-DuckDB COPY) all died without traceback. Working hypotheses
(OOM; machine-wide memory pressure) were WRONG. Root cause, isolated by
timing probes: the xHR join's ON clause contained a non-equi filter
(``AND p.description = 'hit_into_play'``), which degenerated DuckDB's
hash join into a nested-loop join — measured 2,440 s for ONE season vs
0.2 s for the equi-join + CASE reformulation. The long-running processes
were then reaped before ever finishing. After the one-line join fix the
FULL 12-season extraction (8,002,416 pitches) completed in **10 s**.
Nothing was weakened; the fix is a query-plan reformulation with
identical semantics (xhr attaches only to the contact pitch either way).
Pitch-table sanity: swing rate 46-48%, whiff/pitch 10-11%, BBE ~17.5%,
xhr coverage 99.99% of BBE, class mix fast/break/off = 58/29/13%, mean
velo gap vs own fastball -4.5 mph, spin_axis null 9.2% (all of 2015 —
Statcast added it in 2016).

### Group A — stuff model: BUILT + validated (committed)

Heads (11 physics features, no location/count/outcomes):
- whiff head: OOF AUC 0.6529 (<=2022 cross-fit), 0.6394 on 2023 with
  the FROZEN <=2022 model — location-free whiff prediction is real;
  era decay modest (-0.014 AUC).
- xhr head: per-pitch corr 0.077 OOF / 0.081 on 2023 — weak per pitch
  as expected for release physics without location; usable as a
  window-aggregated pitcher-quality index.
Side-tables: 58 columns/season, all seasons. Values validated by hand:
stuff-whiff index mean 0.247 (= league whiff/swing), stuff-xhr index
mean 0.046 (= league HR/BBE), window count n=390 exact, shrinkage
arithmetic reproduced to 4 decimals on a sampled starter.

### Group B — embeddings: BUILT + audited (committed)

k=64 clusters (fit on 2M-pitch <=2022 sample, frozen), per-season
expanding-window artifacts 2016-2026 (train max date < season start for
every season — asserted by the new test), SVD rank 16 stored with
r in {4,8,16} selectable, 45 feature columns, thin share 11-17%.
Semantic checks (train years only): first whiff latent correlates 0.855
with trailing swstr750; first damage latent 0.741 with trailing
HR/PA-750 and 0.110 with same-game hr_binary; latent-fit scalars track
their parent latents through the pitcher profile. One CoW read-only
assignment bug fixed on rebuild.

### New test battery: 5/5 PASS (full battery 29/29)

test_submodel_boundaries.py: metadata boundaries for stuff + kmeans +
all 11 per-season embed artifacts; refit-and-compare of season 2020
from raw physics (cluster assignments 100% reproduced; residual W
matrix exact to 1e-10; X matrix exact to 0.0 at identical row order —
the sorted-refit comparison uses atol=1e-6 vs a MEASURED 1.1e-8
float32-summation-order effect on a 0.137-scale matrix, documented in
the test); thin batters verified zero-latent + flagged. Existing tests
untouched and green.

### Ablation ladder — val 2023, pre-registered rule (HARD STOP #1)

Full table in `data/reports/research_ablation.md` (+ .json, per-seed):

| rung | n_feat | val logloss (sd) | val AUC | top-decile ECE | val-Q5 overshoot |
|---|---|---|---|---|---|
| base | 491 | 0.35997 (0.00009) | 0.6298 | 0.00678 | 0.0148 |
| +C | 501 | 0.35999 (0.00002) | 0.6305 | 0.00535 | 0.0244 |
| +C+A | 559 | 0.35983 (0.00011) | 0.6309 | 0.00431 | 0.0198 |
| +C+A+B4 | 572 | 0.35991 (0.00006) | 0.6305 | 0.00655 | 0.0192 |
| **+C+A+B8** | 580 | **0.35973 (0.00008)** | **0.6314** | 0.00543 | 0.0189 |
| +C+A+B16 | 596 | 0.35988 (0.00004) | 0.6308 | 0.00435 | 0.0182 |
| base+A | 549 | 0.36009 (0.00003) | 0.6299 | 0.00568 | **0.0080** |
| base+B8 | 512 | 0.36010 (0.00003) | 0.6291 | 0.00479 | 0.0162 |

Best embedding rank on val: r=8.

**Decisions under the pre-registered rule (marginal vs previous
surviving rung): C DROP (+0.00002), A DROP (+0.00012), B DROP
(+0.00012). Final kept set: NONE.** Leave-one-out skipped (empty set).

Observations reported as-is (rule outcome not overridden):
1. The rule evaluates groups SEQUENTIALLY BY MARGINAL contribution;
   each group alone is flat-to-slightly-negative. But the full stack
   +C+A+B8 is the best rung at 0.35973 — a -0.00025 improvement over
   base (~3x the seed sd 0.00008), +0.0016 AUC, better top-decile ECE
   — and misses the pre-registered -0.0003 keep gate by 0.00005. The
   groups appear to interact (C+A together beat base by more than the
   sum of their marginals).
2. base+A alone cuts the val-Q5 overshoot nearly in half (0.0148 ->
   0.0080; T2's direction) at +0.00012 log loss — but the rule's
   branch (b) requires no logloss regression, so it dropped.
3. +C raises the Q5 overshoot on val (0.0244) — the era-drift/TTO
   features make the model MORE aggressive in its top divergence
   bucket; C is carrying AUC, not calibration.

**HARD STOP #1: awaiting review before any ensembling.** Per the
pre-registered protocol the surviving feature set is the base(491);
the ensemble step, if authorized, would run on that set unless the
gate decision is explicitly revisited.

---

## Amendment 1 to the Phase 1 protocol (recorded verbatim, 2026-08-01, before any deciding runs)

> Amendment 1 to the Phase 1 protocol — record this verbatim in
> OVERNIGHT_REPORT.md before running anything. The original
> sequential-marginal keep rule was mis-designed on my end: it cannot
> detect a feature set that only works jointly, which is what the
> ladder shows. It is amended once, openly, with the new rule fixed
> before the deciding runs; frozen test remains the single final
> arbiter and hard stop #2 is unchanged.
>
> Run 10 fresh seeds on exactly three configurations, nothing else:
> base(491); base+A+B8 (leave-C-out — C contributed ~nothing to log
> loss and was the only group to worsen the Q5 overshoot); and full
> +C+A+B8. Report per-seed values, means, and the standard error of
> each configuration's mean difference vs base.
> Pre-registered decision rule, applied mechanically: select the
> configuration with the best mean val log loss iff (i) it beats base
> by >=0.0002 mean AND the gap is >=2.5x the standard error of the
> seed-mean difference, and (ii) it does not worsen both top-decile
> ECE and val-Q5 overshoot relative to base. If no configuration
> passes both, proceed with base(491). No further combinations, no
> further relitigation either way.
>
> Then continue exactly as originally specified: ensemble stage
> (LightGBM + XGBoost + CatBoost, val early stopping, averaged logits,
> single isotonic calibration on val) on the selected set,
> ensemble-vs-best-single comparison on val, then hard stop #2 — one
> frozen-test pass with full Stage-9 metrics plus the market scorecard
> rerun with bootstrap CIs, and no promotion or retraining without
> authorization.

Implementation notes fixed before running: fresh seeds = 100..109
(disjoint from the ladder's 42-44); the SE of each configuration's
mean difference vs base is computed from the 10 PAIRED per-seed
differences (same seed, same data): SE = sd(diffs, ddof=1)/sqrt(10);
"does not worsen both" = fails only if top-decile ECE AND Q5 overshoot
are both strictly worse than base's mean.

### Amendment 1 seed study — RESULT (full tables: data/reports/seed_study.md)

| config | n_feat | mean logloss | mean AUC | mean eceT | mean q5 | paired gap vs base | SE | gap/SE | passes |
|---|---|---|---|---|---|---|---|---|---|
| base | 491 | 0.36001 | 0.6297 | 0.00750 | 0.0151 | — | — | — | — |
| base+A+B8 | 570 | 0.36009 | 0.6301 | 0.00984 | **0.0078** | -0.00008 | 0.00003 | -2.5x | FAIL |
| +C+A+B8 | 580 | 0.35993 | 0.6305 | 0.00570 | 0.0186 | +0.00008 | 0.00004 | 2.1x | FAIL |

**DECISION (mechanical): base(491).** With 10 fresh seeds the ladder's
apparent joint effect (-0.00025 on 3 seeds) shrank to +0.00008 — the
3-seed reading was mostly seed noise; the amended gates (>=0.0002 and
>=2.5x SE) both fail. Per Amendment 1, no relitigation: the ensemble
stage proceeds on base(491). (Recorded for completeness, not acted on:
base+A+B8 again halves the Q5 overshoot, 0.0151 -> 0.0078, the same
pattern as the ladder; the research side-tables and their leakage
battery remain in the repo for any future phase.)

### Ensemble stage on base(491) — val comparison

Modest grids (4 configs/family), val early stop on hr_binary:

| model | val logloss | val AUC | best config |
|---|---|---|---|
| LightGBM | 0.35996 | 0.6302 | production config, iter 309 (exact Stage-7 reproduction) |
| XGBoost | 0.35998 | 0.6299 | depth 4, mcw 500, eta 0.03, iter 506 |
| CatBoost | 0.35991 | 0.6304 | depth 6, l2 10, lr 0.03, rsm 0.65, iter 502 |
| **logit-average ensemble** | **0.35980** | **0.6310** | — |

**Winner on val: ensemble** (-0.00011 vs best single CatBoost; +0.0006
AUC vs LightGBM). Isotonic calibrator fit on the ensemble's val
predictions. Candidate persisted to
`data/models/research/candidate/` (3 models + calibrator + features +
meta). Proceeding to the single frozen-test pass (hard stop #2).

---

## Phase 1 final evaluation — ONE frozen-test pass (HARD STOP #2)

Full report: `data/reports/final_eval_phase1.md` (+ .json). Test
2024-2025 (89,082 rows) scored exactly once with the ensemble
candidate; `final_eval.py` refuses reruns without --force. The module
guards against accidental test iteration by construction.

### Targets

| target | candidate | production reference | verdict |
|---|---|---|---|
| T1 test log loss | **0.34718** | 0.34729 | **PASS** (-0.00011) |
| T2 Q5 overshoot | **+0.0281** | +0.029 | **PASS** (marginal, -0.0009) |
| T2 top-decile \|conf-acc\| | +0.0258 | n/r for alpha=1.0 | see note |
| overall ECE | 0.01078 | 0.0103 (alpha=0.8 artifact) | slightly worse |
| T3 test AUC (stretch) | **0.6333** | target 0.6317 (blend) | **PASS** |

Honest reading: T1 and T3 pass cleanly — notably **the market-blind
ensemble's AUC 0.6333 exceeds the model+market blend target 0.6317**
(and production's 0.6326). T2 passes as pre-registered (Q5 overshoot
0.0281 vs 0.029) but the margin is small and the calibration picture
is mixed: overall ECE 0.01078 vs the alpha=0.8 artifact's 0.0103, and
the top-decile confidence gap (+0.0258) has no directly comparable
production number (Stage 9 did not record it for the alpha=1.0
ablation). The ensemble's gains are discrimination-led, not
calibration-led.

### Stage-9-style metrics

Log loss 0.34718 | Brier 0.10006 | AUC 0.6333 | ECE 0.01078. Beats all
four baselines on all three headline metrics. Top-K daily hit rates:
top-5 0.2511 (prod 0.2587), top-10 0.2291 (0.2289), top-20 0.2056
(0.2071) — mixed vs production, slightly worse at the extremes of the
daily ranking despite the better global log loss/AUC. Slices stable
(month AUC 0.61-0.68, Coors 0.630, rookies 0.615, vs LHP 0.637).

### Market scorecard rerun (88.9% joined)

Model 0.35538 log loss vs closing consensus 0.35793 (production
candidate was 0.35550) — the margin over the market widened slightly.
50/50 blend AUC 0.6320. Divergence: the model still wins Q1 decisively
(realized 0.086 vs market 0.123) and now nearly breaks even on its Q5
overshoot (model 0.1689 vs realized 0.1408). Flat-stake sim (same
BACKTEST caveats as step 4 — best-price availability assumed): morning
ROI +8.8% at 4pp [CI +0.1%, +17.8%] and +16.6% at 6pp [+1.2%, +31.4%]
— unlike production's run, these two CIs now exclude zero, though the
2pp threshold does not (+2.0% [-3.0%, +6.8%]) and bet-set composition
differs between candidates; treat directionally.

### State at HARD STOP #2

- Production serving artifacts untouched all phase; predict/collect-odds
  routine unaffected.
- Research feature groups C/A/B: built, leakage-audited (5 new tests,
  29/29 total), and NOT in the final candidate (Amendment 1 mechanical
  decision: base 491).
- Final candidate = 3-family logit-average ensemble on base(491),
  val-fit isotonic, at `data/models/research/candidate/`.
- **NO promotion, NO retraining through the present, NO further test
  passes — awaiting authorization.**

---

## Phase 1 decision (2026-08-01, pre-registered protocol, executed mechanically)

Paired bootstrap on the completed test pass, blocked by game DATE
(within-day outcomes correlated), 10,000 resamples, seed 42. Both
frozen artifacts re-scored and REPRODUCTION ASSERTED first: production
0.34729 / candidate 0.34718, exact to the reported values (analysis of
the completed pass; no new evaluation). d = candidate - production:

| metric | mean d | 95% CI | excludes 0? |
|---|---|---|---|
| **log loss (the gate)** | -0.00010 | [-0.00029, +0.00008] | **NO** |
| Brier | -0.00004 | [-0.00010, +0.00001] | no |
| AUC | +0.00076 | [-0.00008, +0.00159] | no |
| top-5 hit rate | -0.00001 | [-0.00907, +0.00907] | no (not a gate) |
| top-10 hit rate | -0.00287 | [-0.00931, +0.00358] | no (not a gate) |
| top-20 hit rate | -0.00008 | [-0.00384, +0.00372] | no (not a gate) |

(759 test dates; log loss/Brier/top-K decomposed per date and
resampled exactly; AUC per resample via date-multiplicity-weighted
rank-sum with midrank ties. Full JSON:
`data/reports/decision_bootstrap.json`.)

**DECISION: SHELVE** — the dlogloss CI includes zero. Executed branch:

- Production untouched (artifact + routine identical; verified
  `train_data_end` 2026-07-31, config `97a4a8501759`).
- `p_candidate` shadow column added to the daily predict CSV: the
  frozen ensemble candidate scored alongside production every day,
  never used for ranking/sleepers/market edges, degrades to NaN if the
  artifact is absent. The ensemble idea is to be RE-EVALUATED at a
  future scheduled retrain against the accumulated shadow data.
- README runbook updated (shadow column meaning; weekly retrain leaves
  the candidate frozen at its <=2022/2023 vintage by design).
- Today's predict re-run end-to-end with the shadow: 270 batters, five
  deployment sanity checks PASS — (1) p_hr range 0.009-0.289;
  (2) sum p_hr 33.1 vs ~31.3 expected; (3) board top-5 = Schwarber,
  Acuna, Ohtani, Olson, Valdez; (4) lineups all posted,
  starter_known 100%; (5) production meta current. Shadow column 100%
  populated, corr(p_hr, p_candidate) 0.957, candidate sums slightly
  hotter (34.4) — consistent with its 2023-vintage calibration; this
  is exactly what the shadow comparison will measure.

Phase 1 CLOSED per protocol.

---

## Phase 2 — calibration repair + vetted feature batch + recency weighting (2026-08-01, authorized)

Protocol: production and the `p_candidate` shadow column keep running
untouched. Research split as always (train <=2022, val 2023, frozen test
untouched until the single confirmation pass). No existing test is
modified and nothing upstream of the feature store changes, EXCEPT the
explicitly authorized extension of `test_submodel_boundaries.py` to
cover the new park-conditioned xHR sub-model. All selection on
validation via the pre-registered mechanical rules below; ONE test pass
at the end, after hard-stop-#1 approval.

### Pre-registered design (written before any building; constants fixed here)

**Axis 1 — feature batch (group P).** Side-tables at
`data/features/research/phase2/season=YYYY.parquet`, keyed
(batter, game_pk), joined onto the slate inside the study code only.
One switchable group; all columns prefixed `p2_`/`p2h_`.

- **(a) Park-spray xHR** (`build/park_xhr.py` + side-table assembly in
  `build/phase2_features.py`): LightGBM P(HR | contact) on tracked BBE
  <=2022 ONLY. Inputs = the base xHR physics (launch_speed [monotone+],
  launch_angle, abs_spray, pull_flag, season) + `venue_id` as a
  categorical + `spray_angle` (raw FIELD-frame spray, negative = LF).
  Documented reasoning: the park HR surface is a field-frame object —
  batter-frame |spray|+pull cannot distinguish LF from RF across
  handedness, so venue conditioning without field-frame spray could not
  represent asymmetric parks (short RF porches etc.). The park-NEUTRAL
  reference stays the existing `bbe_scores.parquet` xhr.
  Boundary protocol (same as Phase 1 stuff/embed): 5-fold cross-fit
  within <=2022 (each <=2022 BBE scored by the fold model that did not
  see it); a frozen all-<=2022 model scores every 2023+ BBE; artifacts +
  meta (`train_max_date`) at `data/models/research/park_xhr/`;
  `test_submodel_boundaries.py` extended with (1) the metadata boundary
  check and (2) a reproduce check — stored 2023+ scores for a sampled
  season must reproduce from the frozen model file.
  Scoring: every tracked BBE is scored under EVERY venue that appears in
  any built slate (venue set frozen at build time; venues unseen in
  <=2022 training, e.g. post-2022 parks, fall through LightGBM's default
  categorical path and score ~neutral — documented limitation).
  Features via the existing as-of engine on the leak-adjusted batter BBE
  stream (tracked BBE only, for both park and neutral streams so the
  differential is apples-to-apples), windows 100/400 BBE, k=60 (the
  xhr_per_bbe constant), shrunk toward the trailing-365d league mean of
  the SAME venue-conditioned score (engine default):
  `p2_park_xhr_{100,400}` (mean deserved-HR rate under tonight's venue)
  and `p2_park_gain_{100,400}` (park mean minus neutral mean, same
  windows/k — "how much tonight's park helps THIS batter's contact
  profile").
- **(b) Pull-air rate**: pulled FB+LD as share of BBE (distinct from
  `pulled_barrel`, which additionally requires a barrel), atom =
  `is_pulled AND bb_type IN (fly_ball, line_drive)`; windows 30/100/400
  BBE, k=40 (fb_rate's constant), platoon split vs the opposing
  starter's hand at 2x k (the existing bh_ convention):
  `p2_pull_air_{30,100,400}`, `p2h_pull_air_{30,100,400}`.
- **(c) Fly-ball EV**: within the last {100,400} BBE, shrunk mean and
  normal-approx p90 (the existing `_ev_p90` two-moment method) of EV on
  TRACKED fly balls: `p2_fb_ev_{100,400}`, `p2_fb_ev_p90_{100,400}`,
  k=40 toward the trailing league FB EV.
- **(d) Squared-up per swing** (bat tracking, >= BAT_TRACKING_START
  2023-07-14 only): per-swing event stream from raw pitch data; tracked
  swing = `bat_speed` non-null; squared-up = in-play contact with
  `launch_speed >= 0.8 * (1.23*bat_speed + 0.23*plate_speed)`,
  plate_speed approximated as `0.92 * release_speed` (MLB's official
  definition uses measured intercept speed; the 0.92 decay is the
  standard approximation — league rate will be validated against
  Savant's ~24-26% of swings). Whiffs count in the denominator
  (a swing that misses is not squared up); fouls have no launch_speed
  and count in the denominator as not-squared-up. Windows last
  {100,400} tracked swings, k=100. Rows with ts < 2023-07-14 emit NaN
  (value and _n): `p2_squp_{100,400}` (+`_n`).
- **(e) Batter age**: birthdates from MLB StatsAPI `/people`, cached to
  `data/raw/players/birthdates.parquet`; `p2_batter_age` =
  (official_date - birthDate) / 365.25; missing birthdate -> NaN.

**Axis 2 — recency weighting.** Training-row sample weights
`w = 0.5^(age_days / HL)`, `age_days = max train official_date − row
official_date` (max over train rows, i.e. end of the 2022 season). Val
rows always unweighted. Grid HL in {730, 1095, 1460, inf} days
(inf = unweighted). Half-life curve run FIRST, on the production config
(`97a4a8501759`) with base(491) features, 3 seeds (42-44); best HL =
argmin mean val logloss, selected mechanically. If HL*=inf, axis 2 is
dropped and the seed study runs only base and base+P.

**Seed study (axes 1-2 joint decision).** 10 fresh seeds 110..119
(disjoint from 42-44 and Phase 1's 100..109) on exactly four
configurations: base(491); base+P; base+HL*; base+P+HL*. Production
config, early stop on val hr_binary, diagnostics on RAW val
predictions (same `fit_rung` machinery as Phase 1). Pre-registered
rule, applied mechanically: select the configuration with best mean
val logloss iff it beats base by >=0.0002 mean AND the gap is >=2.5x
the SE of the paired per-seed differences (sd(diffs, ddof=1)/sqrt(10)).
Tie-break toward simpler: complexity = number of axes added (base 0;
+P or +HL* 1; +P+HL* 2); if the argmin's mean-logloss advantage over a
LOWER-complexity configuration that ALSO passes both gates is
< 0.0001, the simpler configuration is selected instead. If nothing
passes, axes 1-2 select base(491).

**Axis 3 — calibration repair.** Applied to the axes-1-2 selection AND
to base as control, regardless of the axes-1-2 outcome. The model
scored is the seed-42 fit of each configuration (production seed).
Candidates, each an operation on raw val scores:
  (i)   single isotonic (current production procedure — control);
  (ii)  two-regime isotonic split at the raw-score 90th percentile,
        monotonicity enforced at the boundary (upper segment clipped to
        >= the lower segment's boundary value);
  (iii) single isotonic followed by scalar shrinkage of calibrated
        logits above the 90th percentile: z' = z90 + g*(z - z90),
        g tuned over {0.60, 0.65, ..., 1.00}.
Honest evaluation (in-sample isotonic ECE is ~0 by construction, so the
spec's "fit on val, judge on val" is implemented as cross-fit): 5-fold
contiguous-date-block cross-fit WITHIN val — calibrator (and g) fit on
4/5 of val dates, applied to the held-out block; metrics pooled over
held-out predictions: val logloss, top-decile ECE, val-Q5 overshoot
(calibrated probs joined to the 2023 closing consensus, existing
`q5_overshoot`). Pre-registered rule: among candidates with pooled val
logloss <= control + 0.0001 AND Q5 overshoot <= control + 0.002,
select argmin top-decile ECE; if the winner's top-decile ECE beats
control by < 0.0005 absolute, keep control. Simplicity order for exact
ties: (i) < (iii) < (ii). The SHIPPED calibrator of the selected
procedure is refit on all of val.

**Then HARD STOP #1**: seed tables, half-life curve, calibration
comparison table, and the three selections appended here for review —
before any test pass. On approval: ONE frozen-test evaluation of the
final configuration vs production — full Stage-9 metrics, paired
date-blocked bootstrap CIs (Phase-1 decision machinery), market
scorecard rerun, top-decile ECE and Q5 overshoot front and center.
HARD STOP #2 after the report; no promotion without authorization.
Overnight protocol: commit at boundaries, append everything,
record-before-overwrite, three strikes then stop.

### Park-spray xHR sub-model — BUILT + validated (axis 1a)

928,713 tracked BBE <=2022 (train max date 2022-11-05, inside the
boundary), 48 slate venues, frozen best_iter 320, 5 fold models + frozen
persisted with meta. **OOF AUC under the actual venue 0.99495 vs 0.99322
for the neutral xHR** — venue conditioning adds real discrimination on
held-out <=2022 BBE. External validity: per-season sum of actual-venue
scores vs actual HR within 1.3% for all cross-fit (<=2022) seasons;
mean score for the SAME batted balls under Coors 0.054 vs neutral 0.046
(+17%) and Oakland Coliseum 0.038 (-18%) — the famous park effects, in
the right directions. Frozen-model years drift as the pre-registered
era caveat predicted (2023 -3.6%, 2025 +7.5% — the 2022-frozen mapping
meets a different ball): absorbed downstream by the trailing-league
shrinkage, and the park GAIN differential is level-robust by
construction. corr(actual-venue score, neutral) = 0.97.

### Group P side-tables — BUILT + validated (axis 1 b-e)

All 11 seasons, 446,670 rows, 21 columns, keys unique, row counts match
slates exactly. Streams: 1,390,970 tracked BBE (park), 1,407,807 BBE
(pull-air/FB-EV), 1,032,830 tracked swings 2023-ASB+ (squared-up),
2,290 birthdates fetched from StatsAPI (0 missing). Sanity battery ALL
PASS: park_xhr_400 coverage 99.99%, range [0.005, 0.175], park_gain
mean +0.0001 (centered), 2023 mean gain at Coors +0.0043 / Oakland
-0.0065; pull_air_400 mean 0.157 of BBE; fb_ev_400 mean 91.9 mph, p90
104.5 (p90 >= mean everywhere); squared-up/swing mean 0.239 in 2024
(Savant ~24-26%), all-NaN 2016-2022 and pre-ASB 2023 (24,426 rows),
100% populated after; age [19.6, 45.4] mean 28.6, coverage 100%.

Leakage verification of the NEW event streams: brute-force
recomputation (window sum + trailing-365d league shrinkage, strictly
before first pitch) reproduced the built features EXACTLY —
p2_pull_air_400 150/150 rows, p2_park_xhr_400 30/30 rows, max diff 0.0.
(A first run of the checker showed 0/150 — that was a tz bug in the
CHECKER's league-rate lookup, fixed and noted for honesty; the built
features never changed.) Full battery: **31/31 PASS** including the two
new park boundary tests (metadata boundary; frozen-model reproduction
of stored 2024 scores). Existing tests untouched.

### Axis 2 — half-life curve (3 seeds 42-44, base(491), production config)

| half-life (days) | mean val logloss (sd across seeds) | mean AUC |
|---|---|---|
| 730 | 0.36012 | 0.6298 |
| **1095** | **0.35996** | 0.6302 |
| 1460 | 0.36000 | 0.6302 |
| inf (unweighted) | 0.35997 | 0.6298 |

Mechanical argmin: **HL\* = 1095** — by 0.00001 over unweighted, i.e.
pure noise at 3 seeds; carried into the 10-seed study for the real
adjudication as pre-registered.

### Axes 1-2 — 10-seed study (seeds 110-119), pre-registered gates

| config | n_feat | HL | mean logloss | mean AUC | top-dec ECE | q5 overshoot |
|---|---|---|---|---|---|---|
| base | 491 | — | 0.35994 | 0.6301 | 0.00593 | 0.0151 |
| base+P | 512 | — | 0.35986 | 0.6301 | 0.00411 | 0.0150 |
| base+HL1095 | 491 | 1095 | 0.36007 | 0.6298 | 0.00389 | 0.0145 |
| base+P+HL1095 | 512 | 1095 | 0.36003 | 0.6297 | 0.00270 | 0.0149 |

| config | paired gap vs base | SE | gap/SE | passes (>=0.0002 & >=2.5x) |
|---|---|---|---|---|
| base+P | +0.00008 | 0.00004 | 1.8x | **FAIL** |
| base+HL1095 | -0.00013 | 0.00005 | -2.7x | **FAIL** |
| base+P+HL1095 | -0.00008 | 0.00004 | -2.3x | **FAIL** |

Per-seed val logloss (base / base+P / base+HL1095 / base+P+HL1095):

| seed | base | base+P | base+HL1095 | base+P+HL1095 |
|---|---|---|---|---|
| 110 | 0.35989 | 0.35972 | 0.35995 | 0.36004 |
| 111 | 0.35999 | 0.36003 | 0.36020 | 0.35986 |
| 112 | 0.35995 | 0.36006 | 0.36007 | 0.36016 |
| 113 | 0.35990 | 0.35958 | 0.35994 | 0.35999 |
| 114 | 0.35993 | 0.35987 | 0.36011 | 0.36016 |
| 115 | 0.36000 | 0.35976 | 0.36003 | 0.35999 |
| 116 | 0.36001 | 0.35995 | 0.35992 | 0.35995 |
| 117 | 0.35995 | 0.35993 | 0.36010 | 0.36007 |
| 118 | 0.35983 | 0.35988 | 0.36031 | 0.35999 |
| 119 | 0.35995 | 0.35986 | 0.36005 | 0.36004 |

**AXES 1-2 DECISION (mechanical): base(491).** base+P improves the mean
by +0.00008 at 1.8x SE — real-looking but under both gates (needs
>=0.0002 and >=2.5x). HL1095's 3-seed edge inverted to -0.00013 at 10
seeds — seed noise, same lesson as Phase 1's Amendment-1 study.
Recorded, not acted on: base+P again improves top-decile ECE (0.00411
vs 0.00593), and base+P+HL1095 more than halves it (0.00270) —
the phase's calibration diagnostics keep pointing at the new features
even though the log-loss gate does not clear. The park-spray xHR
sub-model, group P side-tables, and their tests remain in the repo.

### Axis 3 — calibration repair (5-fold date-block cross-fit within
val, pooled held-out metrics; model = seed-42 base(491))

| procedure | val logloss | ECE | top-decile ECE | q5 overshoot |
|---|---|---|---|---|
| (i) single isotonic (control) | 0.36099 | 0.00358 | 0.00466 | 0.0220 |
| (ii) two-regime isotonic @ p90 | 0.36099 | 0.00358 | 0.00466 | 0.0220 |
| (iii) isotonic + top-end logit shrink | **0.36094** | **0.00351** | **0.00390** | 0.0222 |

Incident log (two-regime, 3 attempts, all preserved): attempt 1 clipped
the upper regime UP to the lower isotonic's terminal block (a noisy
0.40) — the whole top decile pinned >=0.40, logloss 0.854
(phase2_calib_run1_degenerate.json). Attempt 2 anchored on the upper
isotonic's FIRST block (0.0) — everything clamped low, logloss 1.436
(run2 json). Root cause both times: truncated-isotonic EDGE blocks are
junk. Attempt 3 (stable form): full-data isotonic below p90 + dedicated
top-decile isotonic floored at the full fit's p90 value — valid, and it
collapses numerically onto the single isotonic (identical to 5
decimals): the split buys nothing once anchored sanely.

**AXIS 3 DECISION (mechanical): (iii) iso_top_shrink** — top-decile ECE
0.00390 vs control 0.00466 (improvement 0.00076 >= gate 0.0005),
logloss better than control, q5 within slack. Honesty note: per-fold
fit-portion g tuning chose identity (g=1.0) in 4/5 folds, so the judged
pooled win rests heavily on one fold. The SHIPPED calibrator therefore
selects a single shared g by pooled held-out top-decile ECE across the
same 5 folds — and that curve is cleanly V-shaped:

| g | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | **0.90** | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|
| pooled eceT | .01278 | .01088 | .00897 | .00703 | .00512 | .00314 | **.00114** | .00260 | .00466 |

**g_ship = 0.90** (pooled top-decile ECE 0.00114 vs 0.00466 at g=1.0 —
a 4x improvement with one tuned scalar; the smooth V is much stronger
evidence for top-end shrinkage than the noisy per-fold tuning).
Shipped artifact: `data/models/research/phase2_calibrator/` — seed-42
base(491) model (best_iter 392) + full-val isotonic + (thresh 0.18544,
z90 -1.50096, g 0.90). Production untouched.

---

## HARD STOP #1 (Phase 2) — selections awaiting review

- **Axis 1+2: base(491), no recency weighting** (mechanical; tables
  above). Group P narrowly missed (+0.00008 at 1.8x SE) but improves
  top-decile ECE consistently.
- **Axis 3: isotonic + top-end logit shrinkage, g=0.90** (mechanical;
  gate cleared; fragility of the per-fold version disclosed and
  resolved by the pooled-g curve).
- **Proposed final configuration for the ONE frozen-test pass**:
  seed-42 base(491) research model (train <=2022) with the
  iso_top_shrink val-fit calibrator, vs the production reference
  (Stage-9 frozen alpha=1.0 artifact, test logloss 0.34729) — full
  Stage-9 metrics, Phase-1 paired date-blocked bootstrap on the deltas,
  market scorecard rerun, top-decile ECE and Q5 overshoot front and
  center. Expected shape: log loss ~flat (same model class), the case
  rests on T2 (top-decile calibration / Q5 overshoot).
- NO test pass has been run. NO promotion. Production and the
  p_candidate shadow untouched all phase.

---

## Phase 2 amendments on approval (recorded verbatim, 2026-08-02, before the test pass)

> Approved with amendments — record these in OVERNIGHT_REPORT.md before
> the test pass. Pooled-g shipping rule is blessed (per-fold top-decile
> ECE on ~900 rows is too noisy to tune on; pooled is the correct
> estimator). Group P stays shelved per the gate, with a recorded
> contingency: it is the designated next candidate if the calibrator
> underdelivers on test. The half-life null result stands as the
> measured answer on recency weighting.
>
> Test pass (ONE pass, three scored configurations of the same
> predictions): (1) seed-42 base(491) research model + control single
> isotonic; (2) same model + iso_top_shrink(g=0.90); (3) production
> reference as context. Report full Stage-9 metrics for all three;
> paired date-blocked bootstrap CIs (Phase-1 machinery) on (2)-(1) for
> log loss, Brier, top-decile ECE, and Q5 overshoot (market join);
> market scorecard rerun for (2); top-decile ECE and Q5 front and
> center.
>
> Pre-registered promotion rule, applied mechanically to (2) vs (1):
> promote the procedure iff test top-decile ECE improves by >=0.0017
> (half the pooled-val improvement) AND d test log loss <= +0.0001 AND
> Q5 overshoot does not worsen. If promoted: do NOT swap any model
> artifact — re-derive the shrinkage inside production's calibration
> stage (tune g by pooled top-decile ECE on production's existing
> temporal-block OOF predictions, same recipe), persist as a versioned
> calibrator update with the old one preserved, re-run today's predict
> with the five standard sanity checks plus before/after top-25
> comparison, update the runbook so weekly retrains re-tune g
> automatically, commit. If not promoted: report and stop; group P
> becomes the recorded next candidate.
>
> Hard stop after either branch. No further research initiatives
> without authorization.

---

## Phase 2 final evaluation — ONE frozen-test pass, three configurations (2026-08-02)

Full report: `data/reports/phase2_final_eval.md` (+ .json). 89,082 test
rows over 419 dates, scored once; production reference reproduced
exactly (0.34729) before anything else. Market join 79,226 (88.9%).

| config | log loss | Brier | AUC | ECE | top-dec ECE | Q5 overshoot | top5/10/20 |
|---|---|---|---|---|---|---|---|
| (1) ctl single isotonic | 0.34723 | 0.10008 | 0.6326 | 0.00996 | 0.01836 | +0.0301 | .2473/.2220/.2081 |
| (2) iso_top_shrink g=0.90 | **0.34715** | **0.10004** | 0.6326 | **0.00942** | **0.01221** | **+0.0285** | .2473/.2220/.2081 |
| (3) production reference | 0.34729 | 0.10010 | 0.6326 | 0.01065 | 0.02077 | +0.0289 | .2511/.2320/.2057 |

Paired date-blocked bootstrap (10,000 resamples, seed 42), (2)−(1):

| metric | mean delta | 95% CI | excludes 0? |
|---|---|---|---|
| log loss | -0.00009 | [-0.00012, -0.00005] | **YES** |
| Brier | -0.00004 | [-0.00005, -0.00002] | **YES** |
| top-decile ECE | -0.00524 | [-0.00544, -0.00505] | **YES** |
| Q5 overshoot | -0.00144 | [-0.00267, -0.00024] | **YES** |

Promotion gates (mechanical): top-decile ECE -0.00615 vs gate -0.0017
**PASS**; d log loss -0.00008 vs slack +0.0001 **PASS**; Q5 -0.0016,
not worse, **PASS**. **DECISION: PROMOTE.** Top-K rows are identical
between (1) and (2) — the shrinkage is monotone, so rankings cannot
move by construction; the procedure buys top-end LEVEL honesty only.
Incidentally (2) also beats the production reference on test log loss
(0.34715 vs 0.34729) and nearly matches its Q5. Market scorecard for
(2): model 0.35535 vs closing consensus 0.35793 log loss on the joined
subset — the margin over the market is intact after shrinkage.

## Phase 2 promotion executed (per amendment; no model artifact swapped)

- **g re-derived on production's own OOF** (446,670 rows through
  2026-07-31, same temporal-block folds, pooled top-decile ECE):
  the curve is again V-shaped with the SAME argmin — g curve
  .60→.00759, .70→.00501, .80→.00239, .85→.00107, **.90→.00027**,
  .95→.00161, 1.00→.00297. Independent confirmation of the research
  split's g=0.90 on production data.
- **Versioned calibrator update**: `production/calibrator.pkl` is now
  `TopShrinkCalibrator` (isotonic component = the EXISTING production
  isotonic, reused object; thresh 0.1902 = OOF raw p90, z90, g=0.90);
  the old artifact is preserved byte-for-byte as
  `production/calibrator_v1_isotonic.pkl`; provenance in
  `production/meta.json` under `calibrator_update`.
- **Incident (1 strike, fixed, verified)**: the first promotion ran
  `calibration.py` as `__main__`, so the pickled instance referenced
  `__main__.TopShrinkCalibrator` and the predict CLI failed to unpickle
  it (crashed BEFORE writing any CSV; nothing was lost). Fixed by
  constructing the object through its canonical import path; v1 was
  restored first, promotion re-run, and a fresh-process unpickle now
  resolves `hrmodel.model.calibration.TopShrinkCalibrator` correctly.
- **Weekly retrains re-tune g automatically**: `retrain-production` now
  calls `calibration.build_top_shrink` on each retrain's pooled OOF
  (same recipe), ships the TopShrink calibrator, persists the plain
  isotonic alongside, and records the g curve in meta. README runbook
  updated (including the sentinel: g at a grid edge after a retrain
  warrants a look before trusting the artifact).
- **Today's predict re-run end-to-end on v2**: 270 batters; five
  standard sanity checks PASS — (1) p_hr range [0.009, 0.278];
  (2) sum p_hr 33.2 vs ~31-34 expected; (3) board top-5 = Alvarez,
  Ohtani, Contreras, Schwarber, Moniak; (4) starter_known 100%;
  (5) meta current (train_data_end 2026-07-31) + calibrator v2 g=0.90.
- **Before/after comparison, honestly labeled**: the before (v1) and
  after (v2) CLI runs are ~2h apart and the CLI fetches lineups/weather
  live, so their CSVs differ by DATA DRIFT as well as the calibrator
  (267/270 rows matched; some p_hr moved UP with posted lineups — not
  a calibrator effect). The calibrator-only claim is verified two ways:
  frozen-test top-K identical between (1) and (2), and a 20,000-point
  functional check of v2 vs v1 on identical raw inputs — equal below
  thresh, pure shrink above (max -0.0355), monotone. Top-25 of the
  final board: order plausible, top-end levels shrunk by up to -0.031
  (Schwarber 0.283→0.252), sum p_hr 33.32→33.23.

## Ops fixes after first solo runs (2026-08-02 evening)

1. **Memory**: `batter_events` rebuild now processes season-by-season
   with incremental parquet writes (peak RSS ~2.0 GB observed vs the
   multi-GB+swap all-at-once materialization), logs one progress line
   per season, and writes to `.tmp` + atomic rename so a killed rebuild
   can never leave a partial cache.
2. **Archive copies**: every predict run also writes
   `predictions/archive/{date}T{HHMM}.csv` — re-runs no longer destroy
   prior boards. First archive: `2026-08-02T2134.csv`.
3. **Date parsing**: `--date today`/`yesterday` resolve to real ISO
   dates inside `predict_date` (the literal "today" previously hit the
   schedule API and 400'd); `tests/test_predict_cli.py` covers
   today/yesterday/ISO/invalid (4 tests, green).

Post-force-kill cache audit: all 7 event/zone parquets opened clean
(the killed run died before its end-of-run write; nothing partial).
Verification run `predict --date today --refresh` end-to-end: exit 0,
**wall 2h40m** (CPU-bound in the monthly zone rebuild — sys time 46s,
no swap), all three tables printed (top-25 board, sleepers, market
comparison with 84 live rows), 270 batters, archive copy landed.

## Scheduling fix + second-half diagnostic (2026-08-02 late)

**Zone rebuild decoupled from the daily path**: `predict --refresh` no
longer rebuilds the monthly zone/arsenal surfaces (that step was the
entire 2h40m); it warns when surfaces exceed 45 days. New
`rebuild-zones` CLI; `retrain-production` now runs it first (weekly
cadence for monthly-design surfaces). Verified: full
`predict --date today --refresh` end-to-end in **39 seconds** (no new
statcast day; ~10-min class when a day lands), all three tables, archive
copy written.

**Second-half opportunity diagnostic (read-only,
`data/reports/second_half_opportunity.md`)**: on production's 446,670
temporal-block OOF rows, expanded-role players in Aug-Sep show gap
+0.0020 (CI [-0.0023, +0.0061] — NOT underpredicted), low-usage-stable
players are slightly OVERpredicted (+0.0026, CI excludes zero), and
low-HR-history terciles are flat late-season (+0.0007, CI spans zero).
**The "underpredicting expanded-role / low-HR guys in the second half"
hypothesis is not supported.** Only borderline cell: REGULARS in
Aug-Sep at -0.0028 (CI [-0.0056, 0.0000]) — opposite population, watch
passively. The one-day live supplemental (2026-08-01, 270 rows) was
overall dead-on (0.1224 vs 0.1222) with a ~1.3-sigma low-history hot
day — exactly the noise that creates the impression. No changes made.

**Night-before starter_id bug (2026-08-03, fixed)**: with 0 posted
lineups and partially unannounced probables, `fetch_day` built id
columns from dicts of None -> object dtype, and slate assembly's
`np.where` starter block kept it object, crashing the merge against
int64 pitcher hands. Fix: probable/starter id columns coerced to
nullable Int64 at the source (`_coerce_probable_ids`; empty/unknown ->
pd.NA) and the slate starter block rewritten dtype-preserving
(`Series.where` + `astype("Int64")`); the existing unknown-starter
fallback handles NA. Unit test added for the zero-posted-lineups case
(5/5 green). Verified end-to-end: `predict --date 2026-08-03` exit 0,
144 batters, 100% lineup_projected, starter_known 81% (the exact mixed
case that crashed), shadow 100% populated.

**Debut-window calibration diagnostic (read-only, 2026-08-03,
`data/reports/debut_window_calibration.md`)**: month-bucket x
career-PA-at-prediction cut on the same production OOF. True-debut
hitters (<150 career PA) in Aug-Sep: gap -0.0004, CI [-0.0045,
+0.0036] — **the PPI/expansion call-up population is NOT
underpredicted**; debut cells are flat in all three month buckets. Only
CI excluding zero in the grid: early-career (150-600 PA) in Jun-Jul,
-0.0042 [-0.0080, -0.0001] — marginal, midseason, wrong population, 1
of 9 cells at 95% (multiple-comparisons caveat). No changes made.

## HARD STOP (Phase 2 closed)

Promotion branch complete and committed. Group P (park-spray xHR +
pull-air + FB-EV + squared-up + age) remains shelved and is the
RECORDED NEXT CANDIDATE per the amendment. The half-life null result
stands as the measured answer on recency weighting. No further research
initiatives without authorization.

---

## Phase 4 — thin-history priors + new-signal features, two-track evaluation (2026-08-04 22:29, authorized)

Protocol restated before any building. Production
(`data/models/hr_model/production/`), the `p_candidate` shadow column,
and the daily predict/collect-odds/postmortem routine stay untouched
throughout. Nothing upstream of the feature store is modified and no
existing test is modified, EXCEPT the explicitly authorized extension of
`test_submodel_boundaries.py` (leaderboard snapshot-max-date
assertions). Overnight protocol: commit at every stage boundary,
record-before-overwrite, three distinct attempts then stop rather than
weakening anything. All selection on validation via the pre-registered
mechanical rules below. **Two hard stops, both requiring authorization:
(#1) after B2's tables — the single frozen-test pass for any Track 1
selection does NOT run tonight; (#2) after B3's tables — deployment of
any Track 2 winner as a second shadow column (`p_track2`, never
promotion) does NOT happen tonight.** Stop after B3's tables.

### Pre-registered design

**Stage B0 — ingestion** (all resumable with manifests, polite delays):

- **B0.1 MLB transactions 2016→present** (StatsAPI transactions
  endpoint): per-season parquet of (player_id, date, type) covering
  recalls, selections, options, IL placements/activations, DFAs,
  trades, debut-relevant moves. MLBAM person ids are consistent across
  majors/minors — verified on known call-ups and documented.
- **B0.2 AAA Statcast 2023→present, sport_id 11 ONLY** (Savant
  minor-league search CSV): daily pulls mirroring the MLB statcast
  ingester — per-day parquet, empty/failed manifests, resumable,
  ~2,700 games/season expected; EV/LA/spray/outcome + available pitch
  fields kept.
- **B0.3 Wave-2 leaderboards** (Savant leaderboard CSVs): attack angle,
  ideal-attack-angle rate, swing path tilt, attack direction (data
  begins April 2024); pitcher arm angle (2020+). LEAKAGE-CRITICAL:
  season-to-date values pulled today contain future information vs
  historical game dates. First investigate custom date-range parameters
  on the CSV endpoints; if supported, build monthly as-of snapshots
  (values through month M usable only for games after M ends). If not,
  restrict to prior-season values + forward-collected monthly snapshots
  starting now, documented honestly. `test_submodel_boundaries.py`
  extended: every leaderboard-derived table carries snapshot-max-date
  metadata asserted < usage date.

**Stage B1 — feature groups** (switchable side-tables keyed
(batter, game_pk) under `data/features/research/phase4/`, joined in
study code only, built on the existing as-of engine):

- **Group T** (Track 1): `t_days_since_callup` (capped 60, NaN if
  none), `t_is_debut_window` (career MLB PA < 150 AND recalled/selected
  within 14 days), `t_days_since_il_return` (capped 30),
  `t_callup_x_careerpa` (call-up-recency x career-PA interaction).
  Backtestable 2016+.
- **Group G** (Track 1): `g_batter_age` at game date + `g_batter_age_sq`
  (birthdates from the existing `data/raw/players/birthdates.parquet`,
  refreshed for new ids).
- **Group P2** (Track 1 probes, ONE bundle): eastward-timezone-shift
  flag + days-since-travel for the PITCHING team (schedule venue
  sequence); seasonal mean drag coefficient (Drag Dashboard backing
  JSON; trailing-to-date season mean, as-of); pitcher arm-angle main
  effect if B0.3's as-of construction permits.
- **Group A3** (Track 2): AAA priors — shrunk AAA barrel rate,
  hard-hit, pull-air, mean/p90 EV, HR-per-BBE over trailing AAA
  windows, entering the model ONLY for batters with < 200 MLB BBE at
  prediction time (blend weight decaying with MLB sample), strictly
  as-of on AAA game dates.
- **Group W2** (Track 2): batter attack angle, ideal-attack-angle rate,
  swing path tilt, attack direction (as-of per B0.3) + batter-attack-
  angle x pitcher-arm-angle interaction.

**Stage B2 — Track 1 evaluation** (classic split: train <=2022, val
2023). 10-seed studies (seeds 110..119, the Phase-2 machinery),
production config `97a4a8501759`, early stop on val hr_binary, on:
base(491); base+T; base+G; base+T+G; base+T+G+P2. Pre-registered
mechanical rule (amended form): select best mean val log loss iff
>= 0.0002 better than base AND >= 2.5x SE of the paired seed-mean
difference (sd(diffs, ddof=1)/sqrt(10)); tie-break simpler (fewer
groups; a simpler passing config within 0.0001 of the argmin wins).
Top-decile ECE and val-Q5 overshoot reported per config alongside (raw
val predictions, same machinery as Phases 1-2). HARD STOP #1: tables +
selection; no frozen-test pass tonight.

**Stage B3 — Track 2 evaluation** (forward split, run AFTER B2's tables
are written). A3/W2 have no 2023 data, so the classic split cannot
judge them. Train <= 2025 (2024-2025 included — **this consumes the old
frozen test for Track 2 models only**, documented as such); validate on
2026 March-July as a new temporal holdout. 10 seeds on: track2-base
(the 491 features retrained <=2025, the fair comparator); +A3; +W2;
+A3+W2. Same mechanical rule vs track2-base. Rookie/thin-history slice
(< 200 career BBE at prediction time) reported separately — A3's thesis
lives there. HARD STOP #2: tables + selection; any `p_track2` shadow
deployment awaits authorization and >= 3 weeks of live postmortem
grading.

### B0.1 — MLB transactions: COMPLETE (2026-08-04 22:40)

`hrmodel/ingest/transactions.py`: StatsAPI `/api/v1/transactions`,
month-chunked with retries + 0.6s politeness, per-season parquet at
`data/raw/transactions/season=YYYY.parquet` (full calendar years so
offseason moves are captured). Kept rows: CU/SE/OPT/DES/TR/CLW/OUT at
any level + Status Change rows with an MLB to-team whose description
matches IL placement/activation. **65,169 rows total, 11 seasons**
(2016: 5,268 ... 2026: 4,620), recalls 740-1,819/season, options
979-1,858/season.

- **Bug found & fixed during validation (values recorded before
  re-pull):** the IL was the "disabled list" before 2019, and the
  first-pass regex matched only "injured list" — 2016/2017/2018 stored
  just 8/25/203 IL rows. Regex extended to `(injured|disabled) list`;
  2016-2019 force re-pulled: IL placements now 549/696/730/723 —
  consistent with 2019+ (723-1,368). Nothing else changed.
- **MLBAM id consistency majors/minors: VERIFIED.** Elly De La Cruz
  (682829) appears under the SAME id as an AAA batter (74 pitches in
  the stored April-2023 window, Louisville), in the MLB transaction
  log (recalled 2023-06-06 by Cincinnati), and in our MLB batter event
  stream. Domínguez (691176), Holliday (702616), Caminero (691406)
  likewise consistent between transactions and MLB events (their AAA
  windows not yet stored at check time). No id mapping needed.

### B0.3 — wave-2 leaderboards: RESOLVED WITHOUT LEADERBOARD TABLES

Investigation (recorded before building): the bat-tracking leaderboard
CSV ignores `dateStart`/`dateEnd`/`startDate`/`endDate` (verified —
identical 522-row season-to-date payload with and without; only
`seasonStart/seasonEnd` work), and its CSV export lacks the attack-
angle columns entirely (they live only in the page's embedded season-
level JSON). Monthly as-of snapshots are therefore NOT obtainable from
the leaderboard. **However, the underlying per-pitch fields already
exist in our raw Statcast day files**: `attack_angle`,
`attack_direction`, `swing_path_tilt`, `bat_speed` non-null on ~46-48%
of pitches (= essentially all competitive swings) from 2024-04 onward
and 0% before (wave-2 start confirmed), and `arm_angle` at 59% of
pitches in 2020, 90%+ from 2022, ~100% from 2023. W2 and the arm-angle
features are therefore built per-pitch through the EXISTING as-of
engine — strictly stronger than monthly snapshots (exact event-level
as-of, no snapshot granularity, no snapshot-leakage surface at all).
The planned snapshot-max-date test extension is moot for leaderboards
(no leaderboard-derived table exists); `test_submodel_boundaries.py`
is instead extended with wave-2 boundary checks on the new side-tables
(no W2 feature value may derive from pre-2024-04-02 pitches; no
arm-angle value before 2020) — see B1. Season leaderboard JSON is kept
as an EXTERNAL VALIDATION reference only (our aggregated means checked
against Savant's published season values in B1).

### B0 addendum — drag data (2026-08-04 22:38)

`hrmodel/ingest/drag.py`: the Drag Dashboard page embeds its full
backing series as JSON — extracted directly (no separate endpoint):
**1,796 game dates 2016-04-04..2026-08-03** of league daily mean drag
coefficient -> `data/raw/drag/drag_daily.parquet` (refuses to overwrite
with fewer rows). Season means reproduce the known ball eras: 2019
lowest drag 0.328 (juiced), 2025 highest 0.352 (dead), 2017 0.335.

### B1 — feature groups: BUILT + validated (2026-08-04 23:00)

**Track 1 side-tables** (`build/phase4_track1.py` ->
`data/features/research/phase4/track1/season=*.parquet`, all 11
seasons, keys unique, row counts match slates exactly):

- Group T: call-up coverage grows 17% (2016) -> 92% (2026) — the
  expected transaction-history burn-in from the 2016-01-01 data start;
  debut-window rate stable at 2.9-3.8% of rows; hand-verified on Elly
  De La Cruz's 2023-06-06 debut (day 0: days_since_callup=0,
  is_debut_window=1, interaction=0 at zero career PA, growing exactly
  as PAs accrue).
- Group G: age coverage 100% (0 missing birthdates), mean 28.3-28.9 by
  season, range 19.6-45.4.
- Group P2: tz-shift distribution centered on 0 (range -6..+5 including
  international games), east flag 27%; days-since-travel mean 2.0;
  drag as-of matches era ordering; starter arm angle 0% pre-2020, 88%
  2020, 98-99% 2021+ (exactly the raw-field epoch).

**Track 2 side-tables** (`build/phase4_track2.py` ->
`.../track2/season=*.parquet`): W2 built from the per-pitch wave-2
fields (889,852 tracked swings, 873 batters, 2024+): league means match
Savant (attack angle ~9.1 deg, ideal-attack-angle rate 0.49, tilt
32.3 deg, attack direction -0.7); coverage ramps 0% (Mar 2024) -> 88%
(Apr) -> 100% (Jun+) as windows fill. `attack_direction` verified
batter-relative in the raw data (corr with field spray +0.39 for RHB,
-0.37 for LHB -> positive = oppo for both hands; no mirroring).
**External validation vs the Savant season leaderboard (503 batters,
2024, >=100 swings): correlations 0.985 (attack angle), 0.991 (ideal
rate), 0.997 (tilt), 0.974 (attack direction)** — small level offsets
(~1 deg) from Savant's competitive-swing filter, documented. A3 built
after the AAA backfill completes (below).

**New boundary tests** (authorized extension of
`test_submodel_boundaries.py`, 6 added): transactions as-of brute-force
(250 sampled rows recomputed independently from the raw transactions
parquet — exact match), drag as-of brute-force (60 rows, trailing
within-season mean strictly before date — exact), arm-angle epoch
(pre-2020 all-NaN, 2022+ >=90%), W2 wave-2 boundary (2023 all-NaN;
nothing on/before 2024-04-02), W2 as-of brute-force (20 rows: last-100
swings + trailing-365d league shrinkage recomputed in pandas — exact to
1e-9), A3 gate/visibility (masking outside the <200-MLB-BBE gate +
15-row brute-force with AAA games visible only from date+36h).

### B2 — Track 1 evaluation: COMPLETE (2026-08-05 00:06). HARD STOP #1

10 seeds 110-119, production config `97a4a8501759`, train 283,464 /
val 44,478 rows, early stop on val hr_binary, diagnostics on RAW val
predictions. Full tables: `data/reports/phase4_study.md` + `.json`.

| config | n_feat | mean logloss (sd) | mean AUC | top-dec ECE | q5 overshoot |
|---|---|---|---|---|---|
| base | 491 | 0.35994 (0.00005) | 0.6301 | 0.00593 | 0.0151 |
| base+T | 495 | 0.35997 (0.00009) | 0.6298 | 0.00503 | 0.0143 |
| base+G | 493 | 0.35985 (0.00011) | 0.6306 | 0.00731 | 0.0137 |
| base+T+G | 497 | 0.35991 (0.00010) | 0.6302 | 0.00597 | 0.0156 |
| **base+T+G+P2** | 502 | **0.35966 (0.00008)** | **0.6316** | **0.00435** | 0.0151 |

| config | paired gap vs base | SE | gap/SE | passes (>=0.0002 & >=2.5x) |
|---|---|---|---|---|
| base+T | -0.00003 | 0.00004 | -0.9x | FAIL |
| base+G | +0.00009 | 0.00004 | 2.4x | FAIL |
| base+T+G | +0.00003 | 0.00004 | 0.8x | FAIL |
| **base+T+G+P2** | **+0.00028** | **0.00004** | **8.0x** | **PASS** |

Per-seed val logloss:

| seed | base | base+T | base+G | base+T+G | base+T+G+P2 |
|---|---|---|---|---|---|
| 110 | 0.35989 | 0.35982 | 0.35975 | 0.35990 | 0.35976 |
| 111 | 0.35999 | 0.35993 | 0.35965 | 0.35979 | 0.35962 |
| 112 | 0.35995 | 0.35998 | 0.35996 | 0.36000 | 0.35964 |
| 113 | 0.35990 | 0.35992 | 0.35977 | 0.35972 | 0.35967 |
| 114 | 0.35993 | 0.35999 | 0.35995 | 0.36006 | 0.35972 |
| 115 | 0.36000 | 0.36006 | 0.35992 | 0.35984 | 0.35971 |
| 116 | 0.36001 | 0.35985 | 0.35990 | 0.35997 | 0.35962 |
| 117 | 0.35995 | 0.36011 | 0.35978 | 0.35991 | 0.35970 |
| 118 | 0.35983 | 0.36009 | 0.35983 | 0.35996 | 0.35968 |
| 119 | 0.35995 | 0.35999 | 0.35999 | 0.35997 | 0.35947 |

**TRACK 1 DECISION (mechanical): base+T+G+P2** — the first
configuration in any research phase to clear both gates: +0.00028 mean
val logloss at **8.0x SE**, better in **10/10 seeds**, +0.0015 AUC,
top-decile ECE 0.00435 vs base 0.00593, Q5 unchanged. No simpler
config passes, so the simplicity tie-break does not bind.

Observation recorded (not acted on — the rule selected mechanically):
T and G contribute ~nothing marginally (T -0.00003, G +0.00009 alone);
the jump appears only when P2 (starter arm angle + pitching-team
travel + drag) is added. A base+P2-alone configuration was NOT in the
pre-registered set, so no claim is made about P2 in isolation; the
selected set is the pre-registered base+T+G+P2.

**HARD STOP #1: the single frozen-test pass for base+T+G+P2 does NOT
run tonight — it awaits explicit authorization.** Proceeding to B3
(Track 2) per instruction.

### B0.2 — AAA backfill: COMPLETE (2026-08-05 00:15)

**578 day files stored, 124 empty days, ZERO failures all run** (both
manifests clean), 2,529,934 pitches, ~4.5 GB wall ~1.7 h at 2.5s
politeness. Per season: 2023 155d/2,230 games/693k pitches/5,601 HR;
2024 158d/2,238/677k/5,171; 2025 156d/2,238/673k/4,935; 2026 (through
2026-08-02) 109d/1,603/486k/3,640. EV tracking coverage 98.9-99.6% of
BBE. **Note on the spec's ~2,700 games/season estimate: actual is
~2,238** — the modern AAA schedule is 150 games x 30 teams / 2 = 2,250
scheduled; stored counts are 99.5% of that (rainouts). The one
remaining day (2026-08-03, Savant posting lag) stays "missing" per the
3-day guard and lands on the next update.

### B1 addendum — A3 built + validated (2026-08-05 00:16)

Track2 side-tables rebuilt with A3 for all seasons (A3 values 2023+,
W2 values 2024+, all-NaN before, keys unique, row counts match slates).
Thin-history gate (< 200 career MLB BBE at prediction): open on 13.7%
of 2024 rows / 16.4% of 2026 rows; **95.6-95.7% of gate-open rows carry
AAA priors** — AAA coverage of the MLB thin-history population is
near-total. AAA-prior distributions plausible (mean shrunk barrel 7.5%,
HR/BBE 5.0-5.4%, EV 88.2, EV p90 107; mean career AAA BBE at
prediction 250-365). Gate-open rows homer at 8.5-9.0% vs 11.9% for
veterans — a genuinely different population, as the A3 thesis assumes.

**Full battery: 50/50 PASS (7:46)** — all 24 original + Phase 1/2
additions + the 6 new Phase 4 boundary tests, now exercising real data
(A3 gate/visibility brute-force included; nothing skipped in the
boundary file: 13/13).

### B3 — Track 2 evaluation: COMPLETE (2026-08-05 02:11). HARD STOP #2

Forward split as pre-registered: train <= 2025 = 417,024 rows
(**the old frozen test 2024-2025 is hereby CONSUMED for Track 2 models
only** — these fits saw it as training data; the Stage-9/Phase-1/2
frozen-test numbers remain valid for their own artifacts, and Track 1
remains judged on the classic split); val = 2026-03-01..2026-07-31,
29,646 rows, of which **4,860 rookie rows** (< 200 career MLB BBE at
prediction; realized HR rate 0.090 vs 0.120 overall). 10 seeds 110-119,
production config, early stop on val hr_binary, raw-prediction
diagnostics; Q5 vs the 2026 closing-consensus archive. Full tables:
`data/reports/phase4_study.md` + `phase4_track2.json`.

| config | n_feat | mean logloss (sd) | mean AUC | eceT | q5 | rookie ll | rookie AUC | rookie gap |
|---|---|---|---|---|---|---|---|---|
| track2-base | 491 | 0.34537 (0.00007) | 0.6301 | 0.00815 | -0.0037 | 0.29584 | 0.6169 | +0.0088 |
| +A3 | 510 | 0.34528 (0.00007) | 0.6305 | 0.00775 | -0.0035 | 0.29541 | 0.6202 | +0.0062 |
| **+W2** | 508 | 0.34511 (0.00007) | 0.6316 | 0.00730 | +0.0011 | 0.29532 | 0.6188 | +0.0064 |
| +A3+W2 | 527 | **0.34507 (0.00013)** | **0.6318** | **0.00638** | -0.0011 | **0.29485** | **0.6235** | **+0.0052** |

| config | paired gap vs track2-base | SE | gap/SE | passes (>=0.0002 & >=2.5x) |
|---|---|---|---|---|
| +A3 | +0.00010 | 0.00003 | 3.1x | FAIL (gap < 0.0002) |
| +W2 | +0.00026 | 0.00003 | 7.9x | **PASS** |
| +A3+W2 | +0.00031 | 0.00006 | 4.9x | **PASS** |

Per-seed val logloss:

| seed | track2-base | +A3 | +W2 | +A3+W2 |
|---|---|---|---|---|
| 110 | 0.34538 | 0.34521 | 0.34519 | 0.34500 |
| 111 | 0.34538 | 0.34539 | 0.34518 | 0.34504 |
| 112 | 0.34528 | 0.34533 | 0.34507 | 0.34501 |
| 113 | 0.34542 | 0.34525 | 0.34506 | 0.34500 |
| 114 | 0.34538 | 0.34524 | 0.34497 | 0.34532 |
| 115 | 0.34532 | 0.34515 | 0.34517 | 0.34526 |
| 116 | 0.34541 | 0.34529 | 0.34505 | 0.34498 |
| 117 | 0.34554 | 0.34536 | 0.34514 | 0.34484 |
| 118 | 0.34535 | 0.34523 | 0.34518 | 0.34512 |
| 119 | 0.34527 | 0.34533 | 0.34510 | 0.34510 |

**TRACK 2 DECISION (mechanical): +W2** — both +W2 and +A3+W2 clear
both gates; the argmin is +A3+W2 (0.34507) but its advantage over the
simpler passing +W2 (0.34511) is 0.00004 < 0.0001, so the
pre-registered simplicity tie-break selects **+W2**.

Rookie/thin-history slice, reported as pre-registered (paired per-seed
gaps on the 4,860-row slice; A3's thesis lives here):

| comparison | rookie-ll gap | SE | gap/SE |
|---|---|---|---|
| +A3 vs base | +0.00043 | 0.00014 | 3.0x |
| +W2 vs base | +0.00052 | 0.00008 | 6.6x |
| +A3+W2 vs base | +0.00099 | 0.00013 | 7.5x |
| +A3+W2 vs +W2 | +0.00047 | 0.00012 | 3.9x |

Observations recorded (not acted on): (1) A3 behaves exactly as its
thesis predicts — nearly all of its value concentrates in the rookie
slice, where it adds +0.00047 at 3.9x SE ON TOP of W2, halves the base
model's rookie overprediction (+0.0088 -> +0.0052 mean gap), and lifts
rookie AUC 0.6169 -> 0.6235 in the stack; its OVERALL gap (+0.00010)
is simply too small for the gate because the slice is 16% of rows.
(2) The overall selection rule and the rookie-slice evidence point at
different configs; the rule's answer (+W2) stands tonight, and the
+A3+W2 rookie numbers are on the record for the review.

**HARD STOP #2: no `p_track2` shadow column is deployed tonight; no
frozen-test pass for Track 1's selection was run. Both await explicit
authorization.** Per protocol, any deployed Track 2 winner would be a
second shadow column only (never promotion), judged by >= 3 weeks of
live postmortem grading.

### Phase 4 state at close (2026-08-05 02:15)

- Production, `p_candidate` shadow, and the daily routine: UNTOUCHED
  all night (no file under `data/models/hr_model/production/` modified;
  predict/collect-odds/postmortem code untouched).
- New durable assets: transactions ingester + 11-season parquet; AAA
  statcast ingester + 578-day store (0 failures); drag ingester;
  track1/track2 side-table builders; two-track study module; 6 new
  boundary tests (battery 50/50).
- Selections on the record: Track 1 **base+T+G+P2** (8.0x SE, 10/10
  seeds); Track 2 **+W2** (7.9x SE; +A3+W2 within 0.00004 and best on
  the rookie slice).
- Awaiting authorization: (a) the ONE frozen-test pass for Track 1's
  base+T+G+P2 vs production reference; (b) `p_track2` shadow
  deployment for the Track 2 selection (and whether the rookie-slice
  evidence justifies deploying +A3+W2 instead is explicitly flagged
  for that review).

---

## Phase 4 close-out authorization (recorded verbatim, 2026-08-05, before execution)

> Phase 4 close-out: Track 1 frozen-test pass + Track 2 shadow
> deployment. Record this authorization verbatim in OVERNIGHT_REPORT.md
> first.
>
> Part 1 — Track 1 test (ONE pass). Candidate: base+T+G+P2, seed-42,
> calibrated by the standard procedure (isotonic + top-shrink, g tuned
> by pooled top-decile ECE on its own 2023 val predictions). Reference:
> production artifact as Stage 9 scored it (reproduction asserted).
> Score frozen test once; report full Stage-9 metrics for both, paired
> date-blocked bootstrap (10k) on Δ log loss, Brier, AUC, top-decile
> ECE, Q5 overshoot (market join), and the thin-history slice.
>
> Pre-registered promotion rule, mechanical: PROMOTE iff Δ test log
> loss 95% CI excludes zero in the candidate's favor AND test
> top-decile ECE does not worsen by >0.003 AND Q5 overshoot does not
> worsen by >0.003. If PROMOTE: full production retrain through the
> most recent completed date on 491+T+G+P2 with the standard procedure
> (5-fold temporal OOF, isotonic + automatic g re-tune), old artifact
> preserved at production_prev/ and emitted as p_prev in the CSV
> (p_candidate stays too), today's predict re-run with the five
> standard sanity checks plus before/after top-25, runbook updated.
> If NOT: report, record base+P2-alone val attribution as the
> designated next study, stop that branch.
>
> Part 2 — Track 2 shadow (no promotion path tonight). Deploy +A3+W2
> (not W2-only) as p_track2: single seed-42 model trained ≤2025 as
> evaluated, calibrated on its 2026 Mar–Jul holdout predictions, frozen
> vintage documented in meta. Rationale to record: the rookie slice was
> the pre-registered evaluation axis for A3 and its evidence (+0.00047
> @ 3.9× SE, overprediction halved) warrants live testing; the
> tie-break governed selection, deployment is the designated venue for
> slice-driven hypotheses. Emit p_track2 in the predict CSV and player
> card.
>
> Part 3 — postmortem becomes the multi-model arbiter (unconditional).
> Extend postmortem to score every prediction column present on each
> graded day (p_hr, p_candidate, p_prev if present, p_track2): per-day
> and cumulative log loss and Brier vs outcomes, plus a rookie-slice
> (<200 career BBE) cumulative breakdown of p_track2 vs p_hr — the live
> question. Minimum 3 weeks of graded days before any p_track2
> promotion discussion; note this in the report.
>
> Commit at each part, verify the daily routine end-to-end after all
> changes, stop.

## Part 1 — Track 1 frozen-test pass (2026-08-05 08:32): PROMOTE

Candidate built per authorization: seed-42 base+T+G+P2 (502 features,
best_iter 518, raw val ll 0.35951), standard calibrator fit on its own
2023 val predictions — the pooled-g curve is again cleanly V-shaped
with **g_ship = 0.95** (pooled eceT 0.00052 vs 0.00334 at identity);
artifact at `data/models/research/phase4_track1_candidate/`. Production
reference reproduced exactly (0.34729) before scoring. ONE test pass;
full report `data/reports/phase4_final_eval.md` (+ .json).

| config | log loss | Brier | AUC | ECE | top-dec ECE | Q5 overshoot | thin ll | thin gap | top5/10/20 |
|---|---|---|---|---|---|---|---|---|---|
| **candidate base+T+G+P2** | **0.34695** | **0.09999** | **0.6329** | **0.00745** | **0.01190** | **+0.0232** | **0.28310** | +0.0127 | .2415/.2253/.2038 |
| production reference | 0.34729 | 0.10010 | 0.6326 | 0.01065 | 0.02077 | +0.0289 | 0.28353 | +0.0130 | .2511/.2320/.2057 |

Paired date-blocked bootstrap (10,000 resamples, seed 42), candidate −
production:

| metric | mean Δ | 95% CI | excludes 0? |
|---|---|---|---|
| **log loss (gate)** | -0.00033 | [-0.00062, -0.00004] | **YES, in favor** |
| Brier | -0.00011 | [-0.00018, -0.00003] | yes |
| AUC | +0.00027 | [-0.00111, +0.00169] | no |
| top-decile ECE | -0.00859 | [-0.01344, -0.00357] | yes (improves) |
| Q5 overshoot | -0.00548 | [-0.00968, -0.00131] | yes (improves) |
| thin-history log loss | -0.00043 | [-0.00112, +0.00027] | no (favorable mean) |

Promotion gates (mechanical): Δll CI excludes zero in candidate's
favor **PASS**; Δ top-decile ECE -0.00886 vs slack +0.003 **PASS**;
Δ Q5 -0.00573 vs slack +0.003 **PASS**. **DECISION: PROMOTE.**

Notes recorded: this is the first candidate to beat production on test
log loss with a CI excluding zero (Phase 1's ensemble missed:
[-0.00029, +0.00008]); the top-K hit rates dip slightly (top-5 .2415
vs .2511) — top-K was not a gate, recorded as-is; the thin-history
slice improves in the mean but its CI spans zero. Proceeding to the
authorized promote branch: full retrain on 491+T+G+P2, prev artifact
preserved + `p_prev` shadow, sanity checks, runbook.

### Part 1 promote branch executed (2026-08-05 08:58)

Data refreshed through 2026-08-04 first (statcast + schedule/PA +
weather + xHR scoring + event caches + transactions/drag/AAA updates;
2026 slate rebuilt to 30,690 rows; all Phase 4 side-tables rebuilt to
match). Production retrained on the promoted configuration:

- **502 features (base+T+G+P2), 447,714 rows through 2026-08-04**,
  818 rounds (scaled from the Phase 4 candidate's 518 @ 283,464 —
  recorded in meta as `scaled_from.source: phase4_track1_candidate`).
- 5-fold temporal-block OOF: logloss 0.35231, AUC 0.6416. Honest
  cross-fit calibrated ECE **0.00167 overall / 0.00249 top decile**
  (raw 0.00255/0.00252) — far inside the < 0.01 target and the ~0.015
  runbook sentinel. Top-shrink **g re-tuned to 0.90** (pooled eceT
  curve min 0.00038 vs 0.00249 at identity; mid-grid, sentinel clear).
- **Outgoing artifact preserved byte-for-byte at
  `production_prev/`** (491 features, train_data_end 2026-07-31) and
  now served as the `p_prev` shadow column in the daily CSV;
  `p_candidate` stays. `retrain-production` performs the prev-snapshot
  automatically on every future retrain.
- Live path: `predict` now computes T/G/P2 features strictly as-of at
  prediction time (transactions/drag/venue-sequence/arm-angle from the
  raw stores; best-effort with loud warning — a feed outage degrades
  the 11 columns to NaN rather than killing the board);
  `predict --refresh` keeps transactions/drag/AAA current; runbook
  updated accordingly.

## Part 2 — p_track2 shadow deployed (2026-08-05 08:47)

Per authorization, **+A3+W2** (not the tie-break's W2-only) ships as the
`p_track2` shadow. Rationale recorded verbatim in the authorization
above: the rookie slice was the pre-registered evaluation axis for A3
and its evidence (+0.00047 @ 3.9x SE over +W2, overprediction halved)
warrants live testing; the tie-break governed selection, deployment is
the designated venue for slice-driven hypotheses.

- Artifact `data/models/research/p_track2/`: single seed-42 LightGBM,
  527 features (491 + A3 + W2), trained on 417,024 rows <= 2025 exactly
  as B3 evaluated it (early stop on the 2026 Mar-Jul holdout,
  best_iter 404, raw holdout logloss 0.34660), calibrated on that same
  holdout (29,736 rows post-refresh) with the standard isotonic +
  top-shrink — pooled-g curve selected **g_ship 0.80**. Meta documents
  the frozen vintage (`train_end_season: 2025`,
  `calibration_window: 2026-03-01..2026-07-31`, `frozen_vintage: true`)
  and the deployment rationale; weekly retrains never touch it.
- Predict integration: `p_track2` + `career_bbe` (career MLB BBE at
  prediction, keys the rookie slice) in the daily CSV; player card
  shows all three shadows (p_candidate | p_prev | p_track2). A3/W2
  features are computed LIVE and strictly as-of per board (AAA store
  refreshed in `--refresh`); scoring is best-effort — a failure
  degrades the columns to NaN with a warning.
- NO promotion path tonight: `p_track2` is graded by the postmortem
  arbiter (Part 3) and **>= 21 graded days are required before any
  promotion discussion**.

## Part 3 — postmortem is now the multi-model arbiter (2026-08-05)

`postmortem.py` extended (grading logic for existing sections
untouched; existing 8 postmortem tests green unmodified):

- **Every prediction column present on a graded board is scored**
  (`p_hr`, `p_candidate`, `p_prev`, `p_track2`) over the same
  per-board scope rows the decile grading uses, against the binary
  did-he-homer outcome: per-day log loss line in each day's block, and
  a cumulative **MODEL ARBITER** section (days present, rows, log
  loss, Brier, hits vs expected per column — sums stored in the
  per-day JSON so cumulative tallies aggregate exactly; columns absent
  from older boards simply don't contribute).
- **Rookie-slice breakdown** (< 200 career MLB BBE via the new
  `career_bbe` column): cumulative `p_track2` vs `p_hr` log loss with
  the delta printed — the live question the +A3+W2 deployment exists
  to answer.
- **Promotion clock printed in every report**: "p_track2 promotion
  clock: N/21 graded days accumulated (>= 3 weeks required before any
  promotion discussion)."
- Graded-day immutability unchanged (grade-once; old graded days keep
  their stored shape and are skipped, not re-graded).

## Close-out verification (2026-08-05 09:15) — daily routine end-to-end

`predict --date 2026-08-05` re-run on the promoted artifact: exit 0,
**zero warnings** (all live feature paths and all three shadows
scored), 270 batters, archive copy landed.

Five standard sanity checks — ALL PASS:
1. p_hr range [0.013, 0.310];
2. sum p_hr 35.8 (~31-36 expected at 270 rows);
3. board top-5 = Alvarez, Caminero, Schwarber, Langeliers, Ohtani —
   plausible;
4. lineups posted, starter_known 100%;
5. production meta current (train_data_end 2026-08-04, config
   base+T+G+P2, g 0.90).

Shadow coverage 100% on all of p_candidate / p_prev / p_track2 /
career_bbe. corr(p_hr, p_prev) 0.973 — the promoted model agrees with
its predecessor in the bulk and differs where the new features bind.
corr(p_hr, p_track2) 0.953. On the 38 rookie rows (< 200 career BBE):
mean p_track2 0.1005 vs p_hr 0.1066 — the AAA-prior shrinkage visibly
pulls rookie levels down on day one, exactly the deployed hypothesis.

Before/after top-25 (before board archived pre-retrain on the old
artifact, same morning): 19/25 names shared; biggest moves down
Goodman -0.042, Caminero -0.036, Wood -0.025; in: Burger, Adames,
Walker, Neto, Eldridge, Montgomery; out: De La Cruz, Suárez,
Hernández, García Jr., Stewart, Steer. Both boards are archived
(before 2026-08-05T0837, after T0913) so the postmortem grades the one
actually standing at each game's first pitch.

Postmortem run: graded 2026-08-04 (boards predating the deployment
carry p_hr/p_candidate only — correctly scored just those; per-day
line p_hr 0.3239 vs p_candidate 0.3276), MODEL ARBITER cumulative
section rendering, **promotion clock 0/21** (p_track2 first appears on
today's boards, so its clock starts with tomorrow's grading).

**Full battery: 50/50 PASS (7:42).** All four parts committed
separately. Production now serves the Phase 4 configuration; p_prev
and p_track2 accumulate live evidence daily; postmortem is the
arbiter. STOP.

---

## Phase 5A — evaluation-regime upgrade + objective-separated boards (2026-08-05 21:37, authorized)

Protocol restated before any work: production, all shadows
(p_candidate / p_prev / p_track2), and the daily routine stay
untouched. No new predictive features, no training of production
models, no frozen-test contact. Overnight protocol applies
(record-before-overwrite, three-strikes-stop, commit at each numbered
stage).

### Stage 1 — amended p_track2 promotion rule, PRE-REGISTERED (recorded verbatim, 2026-08-05 21:37, before any other Phase 5A work)

> promotion after the clock requires ALL of — (a) ≥21 graded days AND
> ≥250 rookie-slice (<200 career BBE) rows AND ≥25 rookie-slice homers
> observed; (b) cumulative rookie-slice log-loss delta (p_track2 −
> p_hr) favorable with a day-block bootstrap 95% CI excluding zero;
> (c) overall log-loss delta not unfavorable beyond +0.0005. If (a)
> unmet at day 21, the clock extends automatically until met; if (b)
> inconclusive at day 35, the decision defers to the next scheduled
> research review.

This amends and supersedes the bare "≥21 graded days" clock recorded
at Phase 4 Part 3. The postmortem promotion-clock line will report
progress against all three (a) thresholds.

### Stage 2 — integrity verification (2026-08-05 21:48)

- **Uniqueness assertion on (batter, game_pk)** added as a hard gate in
  three places: `slate.assemble` (the shared train/serve path),
  `build_season` (post-labels), and `predict_date` (post-merges, before
  scoring) — `slate.assert_batter_game_unique` raises with row count +
  examples on any duplication.
- **One-off full-slate audit: PASS.** 447,714 rows, 2016–2026:
  0 duplicate (batter, game_pk) rows; 4,515 (batter, official_date)
  pairs with >1 row all carry distinct game_pks (true doubleheaders /
  makeups — zero fan-out); 0 game_pks under more than one
  official_date (no rescheduled game appears under both original and
  makeup dates); all 7,254 game_number=2 rows carry the doubleheader
  flag.
- **Row-count figure corrected**: median regular-season slate day =
  **270 rows** (p90 288, max 360 on doubleheader-heavy days); full
  seasons ≈ **43.7k rows** (2026 partial 30,690). Repo-wide search for
  the erroneous "~2,200 rows/day": the ONLY occurrence was the
  `test_slate.py` docstring (which already debunked it); README and
  data/reports never carried it. Docstring rewritten to state
  ~270/day, ~44k/season.

### Stage 3 — λ study: Board-2 default selection rule, PRE-REGISTERED (2026-08-05 21:52, before any study numbers were computed)

The Discovery Board's default λ will be selected mechanically from the
study as: **the largest λ in {0, 0.25, 0.5, 0.75, 1.0} whose pooled
mean per-day precision@10 cost vs λ=0 is ≤ 0.010** (i.e. at most one
extra top-10 miss per 100 picks, day-block bootstrap mean). If no
λ > 0 qualifies, the Discovery Board keeps λ=0.75 with its measured
cost printed in its header (discovery is its stated objective; the
MAX HIT-RATE board carries the accuracy objective either way).
Study inputs: production temporal-block OOF predictions
(`production_oof.parquet`, honest cross-fit calibrated column), joined
back to the slate for the baseline features; archived live boards as a
small sanity slice. Read-only throughout.

### Stage 3 — λ study RESULTS (2026-08-05 21:58; full tables `data/reports/lambda_study.md` + `.json`)

439,200 slate rows / 1,807 days (2016–2026; 8,514 rows on sub-5-game
postseason-style days excluded — a top-25 board on a 2-game slate is
not the product). OOF alignment verified exactly (elementwise y match
after reproducing the retrain's sort). Pooled means, day-block
bootstrap 95% CIs:

| λ | precision@5 | precision@10 | precision@25 | recall@10 |
|---|---|---|---|---|
| 0 | 0.2497 | 0.2350 | 0.2136 | 0.0852 |
| 0.25 | 0.2530 | 0.2359 | 0.2111 | 0.0857 |
| 0.5 | 0.2466 | 0.2319 | 0.2082 | 0.0841 |
| 0.75 | 0.2394 | 0.2277 | 0.2058 | 0.0828 |
| 1.0 | 0.2329 | 0.2235 | 0.2039 | 0.0812 |

Paired per-day differences vs λ=0 (the real measurement):

- **λ=0.75 top-10 hit-rate cost (headline): −0.0073 [−0.0119,
  −0.0029] — a REAL cost, CI excludes zero** (≈0.7 fewer hits per 100
  top-10 picks; at @5 the cost is −0.0103 [−0.0178, −0.0031]).
- λ=0.25 is free at the top (Δ@5 +0.0033, Δ@10 +0.0009, CIs span 0)
  with a tiny real @25 cost (−0.0025 [−0.0041, −0.0008]).
- λ=1.0: −0.0116 @10, fails the 0.010 gate.
- Expected-vs-observed hits@10 track each other closely at every λ
  (e.g. λ=0.75: expected 2.298 vs observed 2.277) — the calibrated
  probabilities honestly price the blended board's picks.

**Board-2 default under the pre-registered rule: λ = 0.75** (largest
λ with mean @10 cost ≤ 0.010; measured cost 0.0073). The rule
selected mechanically; the measured cost is now printed in the
Discovery Board header, and the new MAX HIT-RATE board carries the
pure-accuracy objective. Archived-board sanity slice: only 2 gradable
days (noise; machinery confirmed).

### Stage 4 — boards restructured by objective (2026-08-05 22:05)

Predict output is now four numbered boards:

1. **MAX HIT-RATE BOARD** (primary position, NEW): top 25 by pure
   calibrated `p_hr`, plus a display-only **E[HR]** column — hurdle
   expectation `p_hr × (1 + E[extra HR | HR≥1])`, the extra-HR term
   estimated from the 2016–2026 regular-season slate (52,745 HR games)
   by batter power tercile (`b_hr_per_pa_750` edges 0.0269/0.0356),
   EB-shrunk k=500 toward the league mean 0.0702 → multipliers
   1.0466 / 1.0581 / 1.0891. Constants + provenance in `predict.py`;
   no model change, CSV ranking key stays `p_hr`.
2. **DISCOVERY BOARD (blended)**: the existing λ-blend table
   unchanged (λ default 0.75, re-confirmed by the study), with the
   measured top-10 hit-rate cost printed in its header.
3. **UNDER-THE-RADAR**: unchanged rules, renumbered.
4. **MARKET COMPARISON** + open→now movement: unchanged, renumbered.

CSV additions: `e_hr`, `rank_hit` (Board 1 rank), `rank_disc`
(Board 2 rank) — archives now record both boards exactly as they
stood, so the postmortem can grade each board without reconstruction.
Player card shows both ranks + E[HR]. Verified end-to-end on
2026-08-04 (270 batters, all four boards + player-card fields).

### Stage 5 — postmortem/metric expansion (2026-08-05 22:25)

`postmortem.py` extended (grading stays read-only + deterministic):

- **Board 1 and Board 2 graded separately** — board1 = MAX HIT-RATE
  top-25 by p_hr (archived `rank_hit` when present, identical p_hr-rank
  reconstruction for older archives); board2 = the blended board
  (renamed from "main"). Each reports hits vs summed expectation AND a
  **captured-HR count crediting multi-HR games**; radar gains the same.
- **Day-level top-K over the graded-scope union**: precision@5/10/20,
  recall@10 (denominator = all homerers in graded games incl.
  off-board), running expected-vs-observed hits@10 (+ captured-HR@10).
- **Slices**: cumulative p_hr scoring split by lineup-confirmed vs
  projected rows, and by board-cutoff bucket from archive timestamps
  (night-before / morning < 13:00 ET / afternoon) — each with n, log
  loss, Brier, hits vs expected, and **per-cutoff reliability** over
  fixed probability bins [0,.05,.10,.15,.20,1] whose (n, Σp, hits)
  sums aggregate exactly across days.
- **Day-block bootstrap 95% CIs (2,000 resamples, seed 42)** on every
  paired shadow-vs-p_hr cumulative Δ log loss (new per-day paired
  sums stored per column) and on the rookie-slice Δ — the estimator
  the amended promotion rule's gate (b) requires.
- **Promotion clock rewritten to the amended rule**: prints progress
  on all of (a) days/rookie-rows/rookie-HR thresholds, (b) rookie Δll
  CI status, (c) overall Δll vs the +0.0005 slack.
- Schema migration per the established precedent (2026-08-04): the 2
  stored days pre-dating the expansion were re-graded
  deterministically — every pre-existing field reproduces identically;
  the new fields are additive. One test assertion updated to the
  renamed "board2" label (rendering-tolerance test; purpose
  unchanged); all 8 postmortem tests green.
- First cumulative readout with the new metrics (2 days): board1 5
  hits vs 11.25 expected, board2 6 vs 10.81; paired Δll p_candidate
  +0.00253 [+0.00049, +0.00361] — the shelved Phase 1 candidate is
  now measurably BEHIND production live (early, but the CI excludes
  zero); afternoon-cutoff top bin overshoot visible (pred 0.220 obs
  0.000 on n=27) — small-n noise to watch, not act on.

### Stage 6 — negative-control battery (2026-08-05 22:55)

New `tests/test_negative_controls.py`, 4 tests:

- **(a) +7-day-shifted weather**: first design (join to the same
  venue's game 7 days later) had only 16% coverage — the weekly
  schedule rhythm means the team is usually on the road 7 days out —
  and was rejected as inadequate, values recorded. Redesign runs the
  PRODUCTION weather join (`game_weather`, hourly archive,
  nearest-hour) at first pitch + 7 days: 100% coverage. Result: val
  ll true 0.36032 vs shifted 0.36059 — **wrong-week weather hurts,
  does not help: PASS** (assertion: shifted may not beat true by
  > 0.0001).
- **(b) random-noise feature**: first attempt under the loose canary
  config (num_leaves 63, lr 0.1, no min_data_in_leaf) FAILED —
  **noise ranked #15/492 by gain** (recorded; an unregularized fit
  demonstrably launders noise into "importance"). The control now
  fits the PRODUCTION config (num_leaves 31, min_data_in_leaf 1000,
  lr 0.02, ff 0.65, bagging 0.7, λ2 1.0 — the regularization whose
  effectiveness is exactly the claim under test): noise ranks
  **189/492** by gain — PASS (gate: outside top-100, unchanged).
  Side lesson on the record: gain rankings from unregularized fits
  should never be trusted for feature triage.
- **(c) postmortem temporal hygiene**: a board archived after first
  pitch is never selected for grading (day skips outright when no
  pre-first-pitch board exists), and `market_drift` ignores any
  snapshot label other than the declared reference+closing — extra
  "post-board" snapshot rows leave results bit-identical and the
  board frame unmutated. Both PASS.

### Stage 7 — evaluation regime formalized (standing protocol)

Recorded here and in README ("Evaluation regime"): **the 2024–2025
frozen test is RETIRED as arbiter** — touched once per phase through
Phase 4 and consumed as training data by Track 2; its recorded numbers
stand as historical record only, and no future decision may cite a new
pass over it. Future feature/model candidates are judged by:

1. **Validation-stage selection**: the mechanical 10-seed gate,
   unchanged (≥ 0.0002 mean AND ≥ 2.5× paired SE, simplicity
   tie-break within 0.0001).
2. **Rolling-origin confirmation** (replaces the frozen-test pass):
   train ≤ Y−1 → test year Y for Y in 2019–2025, candidate vs
   reference on identical rows; report per-year Δ plus mean / median /
   worst-year / years-won; deployment discussion requires winning the
   mean and ≥ 4 of 7 years with no catastrophic worst year.
3. **2026-forward prequential grading** via the postmortem arbiter:
   daily grading of production + all shadows on data postdating every
   training/selection decision, day-block bootstrap CIs on cumulative
   paired deltas, promotion rules pre-registered before the clock
   starts.

### Stage 8 — close-out verification (2026-08-05 23:20)

`predict --date 2026-08-05` end-to-end on the untouched production
artifact: exit 0, 270 batters, archive copy landed
(2026-08-05T2218.csv), **all four boards rendered** (MAX HIT-RATE
with E[HR], DISCOVERY with the measured λ-cost in its header, radar,
market + open→now).

Five standard sanity checks — ALL PASS: (1) p_hr range
[0.010, 0.344]; (2) sum p_hr 34.5 (~31–36 expected); (3) board-1
top-5 = Alvarez, Caminero, Schwarber, Devers, Machado — plausible;
(4) lineups posted 100%, starter_known 100%; (5) production meta
current (train_data_end 2026-08-04, base+T+G+P2, g=0.90 — untouched
all phase). Shadows/new columns 100% populated (p_candidate, p_prev,
p_track2, career_bbe, e_hr, rank_hit, rank_disc);
corr(p_hr, p_prev) 0.971, corr(p_hr, p_track2) 0.951; 46 rookie rows
with mean p_track2 0.1028 vs p_hr 0.1120 (AAA shrinkage visible);
board1/board2 top-25 overlap 19/25 — the two objectives genuinely
diverge on 6 slots today.

Postmortem re-run: 2 graded days (today correctly skipped as
incomplete), all new sections rendering; promotion clock printing the
amended three-gate rule at (a) 0/21 days, 0/250 rookie rows, 0/25
rookie HR. **Full battery 54/54 PASS** (50 prior + 4 negative
controls). Production, all shadows, and the daily routine untouched
throughout Phase 5A. STOP.

---

## Phase 5B — market-residual hybrid model (2026-08-05, authorized)

Protocol restated before any work: the independent production model,
its features, all existing shadows (p_candidate / p_prev / p_track2),
and the daily routine stay UNTOUCHED. The hybrid is a NEW, separate
artifact. Overnight protocol applies (record-before-overwrite,
three-strikes-stop, commit per stage). **Pre-registered deployment
rule executes mechanically — no promotion of anything, ever, in this
phase; "deployment" means shadow + display only.**

### Stage 1 — pre-registered design (recorded 2026-08-05, before any computation)

**Training data.** One row per (batter, game_pk, cutoff) for cutoff ∈
{morning, closing}, official dates 2023-05-03 (first odds-archive
date) → 2026-07-31. A row qualifies iff the slate row joins a
de-vigged consensus at that exact snapshot, produced by the SAME
map_names + devig pipeline that built `implied.parquet` (rebuilt from
the raw odds store with per-book detail kept; consensus asserted equal
to `implied.parquet` on the overlap). Coverage reported by season ×
cutoff. Columns:

- the 502 production features (production `features.json`, slate +
  Track 1 side-tables);
- `base_margin` = logit(de-vigged consensus at that snapshot), clip
  1e-5;
- market-quality features computable at that snapshot only:
  `mq_n_books`; `mq_book_disp` = sample std (ddof=1, NaN when
  n_books < 2) of per-book de-vigged probs; `mq_best_vs_consensus` =
  max per-book de-vigged prob − consensus median; `mq_move_from_prior`
  = consensus(cutoff) − consensus(earliest strictly-earlier snapshot
  class of the same (game, batter): night-before open capture <
  morning < closing) with `mq_has_prior` indicator (else NaN + 0 — for
  morning rows the archive holds no earlier snapshot, so
  training-coverage of this feature lives on closing rows;
  serving-time morning rows use the open capture when one exists);
  `mq_snapshot_age_min` = minutes from snapshot_ts to first pitch
  (commence_time), from the raw archive;
- `is_closing` cutoff indicator;
- `p_indep_oof` = production's stored temporal-block OOF prediction
  (`production_oof.parquet`, honest cross-fit calibrated column
  `oof_cal_cv`), aligned by reproducing the retrain's sort and
  asserted: row count 447,714 exact and elementwise y == hr_binary.
  **OOF-vs-live regime note (documented up front):** the OOF column is
  cross-fit — the model scoring a row never trained on that row's
  contiguous date block — but its sibling folds DO train on blocks
  after the row's date (a 2024 row is scored by a model that saw
  2025-26). At serving time p_indep is the live production prediction
  (trained strictly through yesterday). The feature is therefore
  slightly stronger in training than live; this is the standard OOF
  stacking regime, accepted and recorded here.

**Strict temporal rule, asserted in code every build:** no market
field of a row may derive from any snapshot later than the row's
cutoff. Executable check: the full morning-cutoff feature block must
reproduce IDENTICALLY when every closing-snapshot input row is deleted
from the pipeline input; assertion runs inside the builder.

**Model.** LightGBM residual on `base_margin` via init_score,
objective cross_entropy, labels hr_binary. Predictions =
sigmoid(base_margin + model margin). Light tuning, ≤12 configs:
12 sampled without replacement (seed 42) from the 16-cell grid
num_leaves {15,31} × min_data_in_leaf {500,2000} × lr {0.02,0.05} ×
λ2 {1,5}; selected INSIDE fold 1's train era only — internal temporal
split train ≤ 2023-08-31 / val 2023-09-01→2023 end, early stopping
(patience 100, max 3000) on val hr_binary log loss; the winning config
+ its best_iter are then FROZEN for all folds (per-fold rounds =
best_iter scaled by train-row ratio, the production convention; fold
tests are never touched during tuning). Calibration per final model:
production's recipe — 5-fold temporal-block OOF within that model's
train era, pooled isotonic + top-shrink auto-g (`build_top_shrink`).

**Rolling-origin folds.** F1 train 2023-05-03→2023 end, test 2024;
F2 train ≤2024, test 2025; F3 train ≤2025, test 2026-03→2026-07-31.

**Baselines per fold, per cutoff** (evaluated on the IDENTICAL test
rows as the hybrid):
(i) calibrated-market — isotonic fit per cutoff on the fold's
train-era (consensus → hr_binary), applied to test consensus (the
fair de-shaded market);
(ii) independent production-config model — production hyperparameters
+ 502 features, retrained on ALL slate rows in the fold's train
window (2023-05-03 → fold boundary; market-blind so no join required
— same era, more rows is the honest market-blind reference), rounds
scaled from the production reference, calibrated with the production
recipe on its own train era. Era note recorded: this baseline is
deliberately era-matched to the hybrid, hence weaker than the real
production artifact (which trains from 2016); the market scorecard
(2026-08-01) already benchmarks real production vs the market.

**Metrics.** Per fold × cutoff: log loss, Brier, AUC, top-decile ECE
for hybrid and both baselines; day-block bootstrap (2,000 resamples,
seed 42) 95% CIs on per-fold Δ log loss and Δ Brier (hybrid −
baseline); pooled-across-folds day-block CI on Δ log loss per cutoff
per baseline (the gate estimator). All to
`data/reports/hybrid_eval.md`.

**Deployment gate (mechanical, verbatim):** the hybrid must beat BOTH
baselines on log loss in ≥2 of 3 folds at each cutoff, with the
pooled-across-folds day-block CI excluding zero against each baseline
(at each cutoff). If the gate fails: report, stop, no deployment.

**Deployment (only if gate passes; shadow + display only).** Serving
hybrid trained on all qualifying rows through 2026-07-31 with the
frozen config; persisted to `data/models/hybrid/` (model + calibrator
+ feature list + config hash + data-end + snapshot rules). Predict CLI
emits `p_hybrid` from the latest stored snapshot matching the run
(morning runs → morning-class snapshot, later runs → latest), NaN +
"—" where no snapshot joins. New Board 5 "MAX ACCURACY
(MARKET-HYBRID)": top 25 by p_hybrid, coverage line in the header,
labeled as inheriting market opinion. Exclusions enforced in code:
p_hybrid never appears in, or influences, the market-edge tables, the
drift grading, or the sleeper/radar logic — those measure the
independent model by definition. Player card shows p_hybrid.

**Postmortem + CI hygiene.** p_hybrid graded like every other column;
Board 5 added to per-board grading; global display rule: any
cumulative delta CI prints "insufficient days (<10)" instead of a
verdict until ≥10 graded days back it, applied retroactively to the
p_candidate line. Verification recorded now, before the change: the
spec's premise "postmortem auto-detects p_ columns" is FALSE — grading
uses the hard-coded tuple `MODEL_COLS = (p_hr, p_candidate, p_prev,
p_track2)` (postmortem.py:82); p_hybrid will be added explicitly.

### Stage 2 — dataset build #1 (strict de-vig): 2026 coverage COLLAPSED; amendment recorded before any model run

First build under the Stage 1 spec (strict two-sided de-vig, identical
to `implied.parquet`) — coverage by season × cutoff, values recorded:

| season | slate rows in window | morning joined | closing joined |
|---|---|---|---|
| 2023 | 36,432 | 33,655 (92.4%) | 35,484 (97.4%) |
| 2024 | 44,496 | 39,926 (89.7%) | 43,668 (98.1%) |
| 2025 | 44,586 | 39,551 (88.7%) | 42,881 (96.2%) |
| **2026** | 29,736 | **3,265 (11.0%)** | **3,320 (11.2%)** |

Diagnosis (verified directly in the raw store): the raw 2026 archive is
COMPLETE (130 day files, all non-empty, thousands of rows/day) but 2026
books post **Yes-only** HR boards — two-sided quote fraction 0.467
(2024-06) → 0.18 (2025) → **0.00 on many 2026 days** (3 books). The
strict rule "discard Yes-only quotes with no two-sided reference"
therefore deletes almost all of 2026. This is the same regime shift the
live collector already handles with a measured fallback overround
(`_recent_booksum`, daily_collect.py, 2026-08-01) — so the strict
historical rule now also MISMATCHES the serving regime the hybrid would
run under.

**Amendment 5B-1 (recorded openly BEFORE any hybrid model training;
no model, baseline, or evaluation has been fit at this point):** the
hybrid dataset de-vig follows the LIVE collector's rule, applied
historically and mechanically: per date d, Yes-only players with no
two-sided reference are de-vigged with the imputed overround
booksum_fallback(d) = median two-sided booksum over official dates
[d-14, d-1]; if < 50 two-sided quotes in that window, expand to
[d-45, d-1]; if still < 50, the constant 1.08 (the live collector's
documented fallback). Rows de-vigged this way carry a new indicator
feature `mq_devig_fallback` = 1 (the model sees the regime). Players
WITH a two-sided reference are de-vigged exactly as before —
byte-identical to `implied.parquet` (asserted on the non-fallback
subset). The trailing-window booksum uses only days strictly before d,
so the strict no-later-snapshot rule is preserved; its executable
assertion is refined to the per-date form (morning features of date d
must be identical when date d's closing input rows are deleted; input
window [d-45, d] so the trailing booksum is unchanged), checked on a
stratified sample of dates every build. `devig()` gains an additive
`devig_fallback` output column so live files carry the same indicator
for serving. F3's test era (2026) is exactly the era this restores;
evaluating the hybrid there under the strict rule would grade it on an
11% unrepresentative sliver while serving would run on the fallback
regime.

### Stage 2 — dataset build #2 (Amendment 5B-1): COMPLETE (2026-08-05 22:50)

`hrmodel/model/hybrid_data.py` → `data/features/hybrid/dataset.parquet`:
**299,678 rows** (one per batter × game_pk × cutoff), 59,758
fallback-devigged (mostly 2026, as diagnosed). All three build
assertions PASS every build:

1. **Strict no-later-snapshot rule** (per-date executable form): 49
   sampled dates, 11,441 morning rows bit-identical with same-day
   closing input rows deleted.
2. **Archive consistency**: all 250,258 non-fallback overlap rows
   equal `implied.parquet` exactly (max |Δp| < 1e-12, n_books equal).
3. **p_indep_oof alignment**: 447,714 rows exact vs production meta;
   elementwise official_date and label equality.

Coverage by season × cutoff (joined / slate rows in window):

| season | morning | closing |
|---|---|---|
| 2023 (May+) | 33,976 / 36,432 (93.3%) | 36,164 (99.3%) |
| 2024 | 42,515 / 44,496 (95.5%) | 44,206 (99.4%) |
| 2025 | 41,773 / 44,586 (93.7%) | 44,195 (99.1%) |
| 2026 (≤07-31) | 27,444 / 29,736 (92.3%) | 29,405 (98.9%) |

`devig()` gained three additive output columns (`book_disp`,
`best_p_devig`, `devig_fallback`) so live files carry the same
market-quality inputs for serving; existing consumers select columns
explicitly and are unaffected.

### Amendment 5B-2 (recorded BEFORE any model fit; results-blind)

Stage 1 wrote that the independent baseline's boosting rounds "scale
from the production reference" (best_iter 518 @ 283,464 rows). At F1's
train size (36,432 slate rows) that convention yields ~67 rounds at
lr 0.02 — a severely UNDERFIT strawman whose only effect would be to
bias the deployment gate toward PASS. Amended mechanically, in the
hybrid's favor's OPPOSITE direction: the independent baseline gets its
reference iteration from the SAME internal fold-1 temporal split the
hybrid's tuning uses (train ≤ 2023-08-31, val 2023-09-01→2023 end,
early stopping on val hr_binary, production config), then per-fold
rounds = that best_iter scaled by train-row ratio — identical
procedure, era-matched, not underfit by construction. The hybrid's own
convention is unchanged from Stage 1. No model of any kind had been
fit when this was recorded.

### Stage 3 — hybrid model + rolling-origin evaluation: GATE PASS (2026-08-05 23:12)

Full tables: `data/reports/hybrid_eval.md` (+ `.json`). Tuning inside
fold 1 only (12 of 16 grid cells, seed-42 sample): **frozen config
num_leaves 15, min_data_in_leaf 2000, lr 0.02, λ2 5.0, best_iter 61 @
70,140 rows** (residual models converge in tens of iterations — the
market prior already carries most of the signal). Independent-baseline
reference (Amendment 5B-2): iter 182 @ 28,098 rows, same internal
split.

Per fold × cutoff (log loss; hybrid / calibrated-market / independent;
Δ = hybrid − baseline, day-block bootstrap 95% CI):

| fold | cutoff | n | hybrid | market | indep | Δ vs market | Δ vs indep |
|---|---|---|---|---|---|---|---|
| F1 (test 2024) | morning | 42,515 | **0.34834** | 0.34955 | 0.35135 | −0.00122 [−0.00218, −0.00046] | −0.00301 [−0.00449, −0.00164] |
| F1 | closing | 44,206 | **0.34480** | 0.34606 | 0.34817 | −0.00126 [−0.00228, −0.00028] | −0.00338 [−0.00480, −0.00207] |
| F2 (test 2025) | morning | 41,773 | **0.35456** | 0.35500 | 0.35478 | −0.00044 [−0.00109, +0.00034] | −0.00022 [−0.00132, +0.00098] |
| F2 | closing | 44,195 | **0.35062** | 0.35088 | 0.35105 | −0.00026 [−0.00102, +0.00063] | −0.00044 [−0.00142, +0.00059] |
| F3 (test 2026) | morning | 27,444 | **0.35099** | 0.35114 | 0.35231 | −0.00015 [−0.00073, +0.00043] | −0.00132 [−0.00235, −0.00030] |
| F3 | closing | 29,405 | **0.34648** | 0.34657 | 0.34822 | −0.00009 [−0.00062, +0.00046] | −0.00174 [−0.00267, −0.00078] |

AUC ordering hybrid > market > indep in every cell (e.g. F3 closing
0.6341 / 0.6327 / 0.6245). The de-shaded (isotonic) market baseline
beats the RAW consensus by ~0.002-0.004 log loss everywhere — the
shading correction is real and the market baseline is not a strawman.

**Deployment gate (mechanical):**

| cutoff | fold wins vs market | vs indep | pooled Δll vs market | pooled Δll vs indep | verdict |
|---|---|---|---|---|---|
| morning | 3/3 | 3/3 | −0.00066 [−0.00114, −0.00021] | −0.00155 [−0.00232, −0.00082] | PASS |
| closing | 3/3 | 3/3 | −0.00059 [−0.00109, −0.00006] | −0.00186 [−0.00260, −0.00116] | PASS |

**GATE: PASS** — beats BOTH baselines in 3/3 folds at each cutoff
(needed ≥2/3) and all four pooled day-block CIs exclude zero.
Deployment (shadow + display only, NO promotion of anything) proceeds
per the pre-registered rule.

Observations recorded (not acted on): (1) per-fold significance lives
mostly in F1; F2/F3 per-fold CIs vs the market span zero while the
pooled CIs (the gate estimator) exclude it. (2) F1's top-decile ECE is
elevated (0.021-0.022, calibrator trained on 2023 only); it drops to
0.001-0.005 by F2/F3 as the calibration era grows. (3) The hybrid's
edge over the CALIBRATED market narrows over time (−0.0012 → −0.0003
→ −0.0001) — consistent with the market sharpening; the edge over the
era-matched independent model persists (−0.003 → −0.0004 → −0.0015).

### Stage 4 — deployment (shadow + display only): COMPLETE (2026-08-05 23:25)

- **Serving artifact** `data/models/hybrid/`: frozen config on ALL
  299,678 qualifying rows through **2026-07-31**, 337 rounds (scaled
  from 61 @ 70,140), production calibration recipe (5-fold temporal
  OOF isotonic + top-shrink, **g = 0.90**, pooled OOF ll 0.35234);
  model + calibrator + feature list (511) + config hash
  `ee41a335005d` + data-end + snapshot rules all in meta. NOT a
  promotion — meta's `role` field states the shadow+display-only rule.
- **Predict CLI**: `p_hybrid` + `rank_hybrid` in the CSV;
  `hybrid_predict` joins the latest stored snapshot matching the run
  (live file when the collector ran → is_closing by the ≤90-min
  first-pitch age rule; else archive closing-else-morning), computes
  the mq_* block live (old live files lacking the new devig columns
  degrade those features to NaN), serves p_indep = live production
  p_hr per the documented regime, and returns NaN (rendered "—")
  where no snapshot joins. Smoke test on today's live file: 270/270
  rows joined, morning-class.
- **Board 5 "MAX ACCURACY (MARKET-HYBRID)"**: top 25 by p_hybrid,
  coverage line in the header, labeled as inheriting market opinion.
- **Exclusions enforced in code**: p_hybrid is computed strictly AFTER
  market_edge / lift / score / sleeper_rank / rank_hit / rank_disc
  exist on the frame, with asserts making the ordering load-bearing;
  the drift grading reads p_hr only. p_hybrid appears nowhere in the
  edge tables, radar, or discovery logic.
- Player card shows p_hybrid + hybrid board rank alongside the other
  shadows.

### Stage 5 — postmortem integration + CI hygiene: COMPLETE (2026-08-05 23:30)

- **Auto-detect premise verified FALSE and fixed**: grading uses the
  hard-coded roster `MODEL_COLS` (now documented as such in a comment);
  `p_hybrid` added explicitly — it is graded per-day and cumulatively
  like every other column, with paired Δll vs p_hr, on every board
  that carries it.
- **Board 5 per-board grading**: board5 = top-25 by archived
  `rank_hybrid` (p_hybrid-rank reconstruction for boards lacking it),
  graded alongside board1/board2/radar with hits vs expected,
  captured-HR, and a hybrid-coverage count (`n_scored`); day and
  cumulative lines render only on days whose boards carry p_hybrid, so
  no stored day is re-graded (schema is additive).
- **Global CI display rule (retroactive)**: any cumulative delta CI
  prints "insufficient days (<10) for a CI verdict" instead of a CI
  until ≥10 graded days back it — applied to every shadow Δll line,
  the rookie-slice delta, and the promotion clock's gate (b) display.
  Verified live: the p_candidate line now reads
  `Δll p_candidate vs p_hr (paired, 2 day(s), 414 rows): +0.00253 —
  insufficient days (<10) for a CI verdict` (previously it printed a
  CI + verdict at 2 days). The p_track2 promotion RULE itself is
  unchanged (its gate (a) already requires ≥21 days).
- All 8 postmortem tests green unmodified; live postmortem run clean
  (2 graded days re-rendered identically, 2026-08-05 correctly skipped
  as incomplete).

### Stage 6 — close-out: COMPLETE (2026-08-06)

- **Battery: 54/54 PASS.** The overnight rerun
  (`battery_5b_rerun.log`) was cut off before pytest printed its
  summary line (log holds only the 54-dot `[100%]` progress line), so
  the battery was re-run in full today: exit code 0, 54 dots, no
  F/E markers, and `pytest --collect-only` confirms exactly 54 tests
  collected. No test was modified in this stage.
- **Nothing retrained or re-run**: serving artifact
  `data/models/hybrid/` (hash `ee41a335005d`, data through
  2026-07-31, g = 0.90) untouched, as were the Stage 2 dataset and the
  Stage 3 eval report.
- **Today's predict (2026-08-06, run 15:13 local)**: 198 batters,
  hybrid coverage 151/198 on Board-eligible rows; Board 5 and Board 1
  top-10s recorded in the final report. Board 5 and Board 1 agree on
  Schwarber/Harper at 1-2; the hybrid pulls p_hr's more extreme
  probabilities toward the market (e.g. Schwarber 0.392 → 0.292 vs
  market 0.327) and drops Board 1's market-outlier picks (Alonso at
  market 0.023, and the two market-NaN rows) from its top 10.
- **Source note for the record**: the season × cutoff coverage table
  is persisted in the Stage 2 build output (`hybrid_data_build2.log`
  JSON block), not in `data/reports/hybrid_eval.md` — the eval report
  carries the fold × cutoff gate tables and the gate verdict (PASS).
- Phase 5B is closed. Production model, existing shadows, and daily
  routine were untouched for the entire phase; the hybrid remains
  shadow + display only, with promotion out of scope per the
  pre-registered rule.

## Phase 5C — opportunity decomposition (2026-08-06, authorized)

Scope: (C0) odds-join integrity fix; (C1) PA-count distribution
sub-model; (C2) starter-survival sub-model + continuous per-PA
starter-exposure; (C3) feature group S wired with strict sub-model
boundary discipline; (C4) pre-registered gating — 10-seed Amendment-1
gate, then rolling-origin confirmation — with a HARD STOP before any
production retrain regardless of outcome. Production, all shadows, and
the hybrid artifact stay UNTOUCHED throughout; the hybrid is not
rebuilt or retrained in this phase (C0 only quantifies contamination).
Overnight protocol: record-before-overwrite, three-strikes-stop,
commit per stage, everything foreground-or-logged.

### Stage C0 — odds-join integrity: COMPLETE (2026-08-06)

**Root cause of the Pete Alonso row (market_implied 0.023 vs model
0.233).** NOT a name mismatch (the mapping resolved the real Pete
Alonso in the real BAL@LAA game), NOT a wrong market line (point==0.5
filter held), NOT a price-parse error (+4000 parsed correctly). The
quote was REAL but was a placeholder-board stub: williamhill_us posted
partial boards for two late West-coast games (824804 BAL@LAA: Alonso,
Henderson, Beavers, Schanuel at +4000, Cowser +2000; 824481: Muncy,
Serven, Butler, Williams at +2000..+4000) hours before real props
opened. Every such row was single-book, Yes-only (no Under quote), and
survived ONLY via the Amendment 5B-1 fallback overround — no
cross-book agreement and no observed overround ever validated it. The
join then consumed it silently: Alonso got market_edge +0.21 (edge
tables) and, worse, the bogus consensus fed the hybrid's base_margin —
stored p_hybrid 0.0075 / rank ~145 for all three affected Orioles.

**Guards added (all additive; no change to consensus semantics or any
stored artifact):**
- `devig.quarantine_mask` — mechanical, pre-registered rule: a row is
  quarantined iff (single book AND no No-side quote) AND (implied
  < 0.03 against model > 0.10, OR implied > 0.55 against model
  < 0.05) — thresholds identical to the historical scan below.
  Documented as methodological choice #7 in devig.py. Multi-book rows
  are exempt by design: the median consensus lies within cross-book
  agreement by construction.
- `predict._join_market` — quarantined rows get `market_quarantined=1`
  (new CSV column via MARKET_COLS), market_implied/market_edge nulled
  (market_now/move inherit the null), price columns kept visible for
  transparency, per-row WARNING logged. Never silently joined.
- `hybrid_predict` — the same mask (vs serving p_hr) excludes
  quarantined rows before base_margin: treated as no-snapshot rows,
  p_hybrid NaN, coverage count drops accordingly. The serving artifact
  itself is untouched.
- `daily_collect.live_today` — always-printed anomaly line: count of
  single-book unvalidated quotes and, of those, extremes (implied
  <0.03 or >0.55) with per-game counts. Collector-side early warning;
  the model-aware quarantine lives at the joins.
- Tests: new `test_market_guards.py`, 7 tests (mask unit cases + a
  tmp-parquet integration test on `_join_market`) — battery now 61.

**Verification on today's real data:** guard quarantines exactly 3/162
live rows (Alonso implied 0.0226 vs model 0.2334; Henderson and
Beavers 0.0226 vs 0.1662 — all +4000 single-book stubs). Today's
predict re-run post-guard (prior board preserved at
archive/2026-08-06T1513.csv): the 3 rows show market NaN + flag,
p_hybrid NaN, hybrid coverage 150/198, Board 5 unchanged at the top
(Schwarber/Harper) and no longer carrying the contaminated ranks.
Residual risk recorded: (a) Schanuel's +4000 stub escapes because his
model p (0.0985) sits just under the 0.10 band — accepted cost of a
mechanical rule; (b) a placeholder board posted by TWO books in
agreement (e.g. game 824401's whole-board longshots, median implied
0.044, both books) is cross-book "validated" and passes — the
collector anomaly line is the surveillance for this class.

**Historical contamination scan (pre-registered thresholds, full
hybrid training join = the full historical odds join, 299,678 rows,
morning+closing 2023-05-03..2026-07-31):** flagged rows = **0
(0.0000%)** — [implied<0.03 & model>0.10]: 0; [implied>0.55 &
model<0.05]: 0. Only 2 rows in the entire archive have implied < 0.03
at all, and both carry model p ≤ 0.0175 (genuine fringe agreement);
only 2 rows have implied > 0.55 (Schwarber-class, model agrees).
Season × cutoff distribution of flagged rows: empty. The archive's
historical devig used the STRICT rule (Yes-only quotes with no
two-sided reference discarded; the 6,612 fallback rows added by
Amendment 5B-1 for 2026 coverage all fall inside the plausibility
band, implied 0.0231-0.5857 with no model conflict). **Contamination
0.0000% < 0.5% ⇒ NO hybrid rebuild flag. The placeholder-board
pathology is a live-collector phenomenon only.**

### Stage C1 — PA-count distribution model: design (recorded before computation)

- **Labels**: actual PA count per (starting batter, game) from the PA
  table (game_type R), 2016-present; classes {<=2, 3, 4, 5, >=6}.
  Games entirely absent from the PA table (postponed/suspended; 73 such
  games in 2016-17 alone) are DROPPED, not labeled 0; a lineup batter
  with 0 PA in a played game is a genuine rare outcome and stays in
  class <=2 (129/88,758 rows in the 2016-17 smoke frame, mostly slot 9).
- **Training frame**: the slate feature store (one row per starting
  batter per game — every feature as-of by construction), plus two
  columns built here: team_obp_30 and team_pa_pg_30 (trailing 30
  calendar days, games strictly before the row's date, same season;
  league same-day fill under 15 games; global constants 0.315/38.0 when
  no team is thick). **Amendment C1-1**: the design's "runs/game" is
  implemented as trailing team PA-per-game — final scores are not
  stored in the schedule tables (would need new ingestion), and PA/game
  is computable as-of from the SAME table as the labels and is the
  mechanically closer driver of individual PA counts. Team-offense
  windowing is one shared query-based function (team_offense_for) used
  identically at training and serving (C3 parity).
- **Features (14)**: lineup_slot, is_home, team_obp_30, team_pa_pg_30,
  px_allowed_blend = coalesce(p_xwobacon_allowed_400, _1200, _prev),
  pg_expected_bf, pen_k_rate_200, pen_hr_per_pa_allowed_200,
  hr_pf_overall, elevation_m, temp_c, month, game_number, is_night.
- **Model**: LightGBM multiclass (5 classes). Tuning: exactly 8 configs
  (num_leaves {15,31} x min_data_in_leaf {200,1000} x learning_rate
  {0.05,0.1}), earliest fold ONLY (train 2016-18, val 2019, early stop
  50); config + iteration count frozen for all later folds (no
  per-fold early stopping — later folds never peek).
- **Baseline**: empirical class distribution by lineup_slot x
  home/away from each fold's training window (Laplace +1; unseen cells
  get the global training distribution).
- **Evaluation**: rolling-origin, train <= Y-1 -> test Y for
  Y = 2019..2026 (2026 partial); multiclass log loss vs baseline per
  fold + E[PA] MAE diagnostic. Report: data/reports/pa_count_eval.json.
- **Outputs per row**: 5-class distribution, E[PA], Var[PA], P(PA>=5).
  E/Var use class-conditional PA means/variances measured on the
  scoring model's own training window only.
- **Boundary discipline (C3)**: side tables per season — seasons >=
  2019 scored strictly forward (model trained < Y); 2016-2018 scored
  season-blocked OOF within the earliest window; per-season JSON meta
  records mode/train_seasons/train_max_date; serving model trains on
  all completed seasons and scores only current-season dates.

### Stage C2 — starter-survival model: design (recorded before computation)

- **Labels**: batters_faced of is_starter appearances joined to
  regular-season games, 2016-present.
- **Form chosen by fold-1 log loss on the bucket classes {<=12, 13-18,
  19-24, 25+}** (train 2016-18, val 2019), documented in the eval
  report: (a) discrete-time hazard — one row per BF index k=1..bf,
  exit indicator at the final index, binary LightGBM h(k|x); survival
  chains S(q)=prod(1-h); no censoring (every start ends); vs (b)
  multiclass over the 4 buckets, with S(q) inside a bucket from the
  training-window empirical conditional. Tuning budget: 8 bucket
  configs (same grid as C1) + 8 hazard variants (4 configs x rounds
  {200,400}, fixed rounds because the expanded hazard set has no
  clean early-stop val), all inside fold 1 only.
- **Features (14, as-of)**: pg_expected_bf, pg_days_rest,
  pg_is_starter_role, pg_velo_l3, pg_velo_decline, pg_career_starts
  (slate builder, as-of by construction), bf_l3 (mean BF of the 3 most
  recent PRIOR starts, shifted), team_bf_shrunk (same-season expanding
  team mean starter BF strictly before the date, shrunk n/(n+20) to
  the same-day league expanding mean, fallback 22.0), opp_obp_30 /
  opp_pa_pg_30 (opposing lineup, reusing C1's shared as-of windower),
  hr_pf_overall, elevation_m, temp_c, month.
- **Baseline**: empirical bucket distribution by month x
  is_starter_role (Laplace +1) from each fold's training window.
- **Evaluation**: rolling-origin train < Y -> test Y, Y=2019..2026,
  bucket log loss vs baseline. Report: data/reports/starter_bf_eval.json.
- **Per-(batter,game) exposure vector (the deliverable)**: the
  batter's j-th PA (j=1..5) is his team's (slot + 9*(j-1))-th PA, and
  it is against the starter iff the starter's total BF reaches that
  count — sx_p_passj = S(slot + 9*(j-1)), continuous and unclipped
  (the 0.4-0.85 starter_pa_share clip's conceptual replacement; the
  old feature is untouched). Stored per season keyed (batter,
  game_pk); starts-grain bucket probs stored alongside.
- **Boundary discipline**: identical to C1 (forward >= 2019,
  season-blocked OOF 2016-18, per-season meta, serving model on all
  completed seasons). Deterministic LightGBM params in both sub-models
  (deterministic/force_row_wise/num_threads=4) so the C3
  refit-and-compare tests can assert exact equality.

**Amendment C1-2 (recorded 2026-08-06 18:10, before any gate)**: the
first C1 run froze the raw fold-1 iteration count (81) for all later
folds; the partial fold table showed the expected underfit signature as
the training window grew (2019 −0.034 vs baseline, 2021 −0.030, but
2022 +0.010 and 2023 −0.0003; first-run log preserved in
pa_count_build.log history). Rounds now scale rows-proportionally from
the tuned fold (best_iter x n_rows / ref_rows) — the SAME convention
Stage 10 and the Phase 5B serving artifact use. The frozen fold-1
CONFIG (nl31/md200/lr0.05, val ll 1.04171) is unchanged; the amendment
touches round counts only and was made on sub-model diagnostics, never
on any C4 gate output (no gate had been run). Run stopped and
restarted; the C4 gate tables will come exclusively from the amended
build.

### Stage C1 — PA-count distribution model: COMPLETE (2026-08-06 18:13)

Frame: 440,442 rows, 2016-2026 (dead games dropped per design). Frozen
config nl31 / md200 / lr0.05 (fold-1 val ll 1.04171 @ 81 iters,
ref_rows 131,202); rounds scale rows-proportionally (Amendment C1-2).

| fold | n | model ll | baseline ll | Δ | verdict |
|---|---|---|---|---|---|
| 2019 | 43,722 | 1.04171 | 1.07586 | -0.03415 | WIN |
| 2020 | 16,164 | 1.17664 | 1.15225 | +0.02439 | loss (COVID season) |
| 2021 | 43,722 | 1.02925 | 1.05915 | -0.02990 | WIN |
| 2022 | 43,740 | 1.04348 | 1.02972 | +0.01376 | loss |
| 2023 | 43,740 | 1.06185 | 1.05942 | +0.00242 | loss (thin) |
| 2024 | 43,722 | 1.04317 | 1.04585 | -0.00267 | WIN |
| 2025 | 43,740 | 1.05411 | 1.05327 | +0.00084 | loss (thin) |
| 2026 | 30,690 | 1.08454 | 1.08290 | +0.00164 | loss (thin, partial) |

E[PA] MAE 0.55-0.63 across folds. **Honest read**: large wins in the
pre-rule-change era (2019/2021), a clear COVID-season miss, and
near-ties (±0.003) from 2023 on — the slot x home/away empirical
baseline is strong in the current era. The sub-model's value to the
main model is NOT this head-to-head: group S feeds E[PA]/Var[PA]/
P(PA>=5) as continuous features and C4's pre-registered gate is the
only arbiter. Recorded as-is; no post-hoc tweaking of the frozen
config. Side tables season=2016..2026 (3 OOF + 8 forward) + serving
model (253 rounds, train<=2025-09-28) written with per-season
boundary metadata; eval: data/reports/pa_count_eval.json.

### Stage C2 — starter-survival model: COMPLETE (2026-08-06 18:14)

**Form choice (fold-1, documented)**: HAZARD — discrete-time survival
over BF (nl15 / md1000 / lr0.05, 200 rounds, ref_rows 14,563 starts)
at fold-1 bucket ll 0.93353 vs the best bucket-multiclass config
0.94434 (nl31/md200/lr0.05). 8 bucket configs + 8 hazard variants
tried, fold 1 only.

| fold | n starts | model ll | baseline ll | Δ | verdict |
|---|---|---|---|---|---|
| 2019 | 4,844 | 0.93353 | 1.08934 | -0.15581 | WIN |
| 2020 | 1,794 | 1.08515 | 1.29406 | -0.20891 | WIN |
| 2021 | 4,851 | 1.00607 | 1.17280 | -0.16673 | WIN |
| 2022 | 4,847 | 0.93694 | 1.07132 | -0.13438 | WIN |
| 2023 | 4,855 | 0.91187 | 1.03215 | -0.12028 | WIN |
| 2024 | 4,855 | 0.89828 | 0.99748 | -0.09920 | WIN |
| 2025 | 4,856 | 0.91090 | 1.00154 | -0.09064 | WIN |
| 2026 | 3,403 | 0.88588 | 1.02460 | -0.13871 | WIN |

**8/8 fold wins** vs the month x is_starter_role empirical baseline,
margins -0.091..-0.209. Exposure vectors verified on season 2024:
bounded [0,1], monotone pass1 >= pass2 on 100% of rows, slot-graded
exactly as the mechanism implies (P(3rd PA vs starter): slot 1 = 0.840
-> slot 9 = 0.129; P(4th PA vs starter) <= 0.063 everywhere — the
4th-time-through is nearly extinct, which the 0.4-0.85 clip could
never express). Side tables (starts-grain bucket probs + batter-grain
sx_p_pass1..5) for 2016-2026 with boundary metadata; serving hazard
model train<=2025-09-28. Eval: data/reports/starter_bf_eval.json.

### Stage C3 — feature group S + boundary discipline: COMPLETE (2026-08-06 18:21)

- **Group S (9 columns)**: pa_e, pa_var, pa_p_ge5, sx_p_pass1..5,
  sx_starter_share = E[# PA vs starter] / E[PA] with P(PA>=1)=P(PA>=2)
  =1 approximation (the <=2 class cannot split 0/1 from 2; sub-2-PA
  starters are ~1% of rows — recorded). Assembly:
  hrmodel/build/group_s.py; side_table_frame() for training/eval
  (439,812 rows 2016-2026, ZERO nulls, E[PA] mean 4.02, starter-share
  median 0.625), compute_live() for serving — both through the same
  formula and the same feature-construction functions.
- **Predict wiring**: group S computed live in predict_date's assemble
  path (after track1, before model predict), best-effort with NaN
  degradation + loud warning, exactly the track1 pattern. Live smoke
  on today's board: **198/198 rows with starter exposure**; C0
  quarantine and hybrid exclusion unchanged.
- **Boundary tests** (test_submodel_boundaries.py, +6): per-season
  metadata assertions for both sub-models (forward: train_max_date <
  season start; OOF: scored season excluded from its own window),
  serving-meta assertions, and refit-and-compare on the 2019 forward
  fold for BOTH sub-models demanding exact (<1e-9) reproduction of
  stored probabilities under the recorded config/window.
- **Determinism fix found by the refit test**: starter_bf's frame
  used unstable quicksorts on tie-heavy keys, so row order (and hence
  LightGBM fits) depended on how many seasons were loaded — the 2019
  refit from a subset build differed by up to 0.178 in bucket probs.
  Fixed with stable mergesorts + a canonical (game_pk, pitcher_id)
  final sort; side tables + serving artifact rebuilt under the frozen
  tuning (--skip-tune). Rebuilt fold table (still 8/8 WINs; shifts
  <= 0.004): 2019 -0.15509, 2020 -0.21295, 2021 -0.16653,
  2022 -0.13284, 2023 -0.12239, 2024 -0.09823, 2025 -0.09104,
  2026 -0.13828. All 6 new boundary tests green after the rebuild;
  pa_count reproduced exactly on the first attempt.

### Stage C4 — gating: pre-registration (recorded 2026-08-06 18:22, before any gate computation)

- **Gate (a) seed gate**: 10 seeds (110-119), base (502 production
  features = 491 slate + 11 track1) vs base+S (+9 group-S columns from
  the boundary-disciplined side tables), classic split train <= 2022 /
  val 2023, production params (ablation_alpha1) with per-seed early
  stopping — the exact Phase 4 study machinery. **Amendment-1 rule**:
  PASS iff paired mean logloss gap >= 0.0002 AND >= 2.5x SE of the
  per-seed paired diffs. Diagnostics (AUC, top-decile ECE) reported
  either way.
- **Gate (b) rolling-origin confirmation** (only on (a) PASS): folds
  train < Y -> test Y, Y=2019..2026 (2026 partial), both configs,
  production config + rows-proportional rounds (ablation best_iter
  scaled by rows/283,464 — the production retrain convention; no early
  stopping, no peeking). Require ALL of: favorable mean Δll, base+S
  wins >= 5 of 8 folds, pooled-across-folds day-block bootstrap 95% CI
  on Δll excluding zero (identical estimator to the 5B hybrid gate).
- **If (a) FAILS**: stop after reporting — the sub-models remain
  valuable for the future simulator; record that.
- **HARD STOP regardless of outcome**: no production retrain, no
  promotion, nothing written outside data/reports. Deliverables: seed
  table, rolling table, C0 contamination report, per-fold sub-model
  standalone tables. Implementation: hrmodel/model/phase5c_gate.py
  (report-only module).

### Stage C4 — gate results: SEED GATE FAIL, phase closed at the pre-registered stop (2026-08-06 18:57)

| seed | base ll | base+S ll | paired diff |
|---|---|---|---|
| 110 | 0.35972 | 0.35985 | +0.00013 |
| 111 | 0.35956 | 0.35971 | +0.00015 |
| 112 | 0.35989 | 0.35996 | +0.00008 |
| 113 | 0.35974 | 0.35999 | +0.00025 |
| 114 | 0.35972 | 0.35997 | +0.00025 |
| 115 | 0.35974 | 0.35978 | +0.00004 |
| 116 | 0.35969 | 0.35981 | +0.00013 |
| 117 | 0.35956 | 0.35986 | +0.00030 |
| 118 | 0.35970 | 0.35990 | +0.00020 |
| 119 | 0.35979 | 0.35990 | +0.00011 |

Means: base ll 0.35971 (AUC 0.6313, eceT 0.00377) vs base+S ll
0.35987 (AUC 0.6309, eceT 0.00360). Paired gap **-0.00016**
(base+S WORSE on all 10 seeds), SE 0.000026, gap/SE **-6.2x** →
**FAIL** on both Amendment-1 conditions. This is not a near-miss: the
sign is uniformly unfavorable — the 9 group-S columns cost the
production configuration a small but systematic amount on the classic
split. Consistent with the C1 standalone finding (the empirical
opportunity baseline is strong in the current era, so E[PA]/exposure
add mostly redundant-or-noisy signal on top of lineup_slot,
pg_expected_bf, starter_pa_share and friends already in the 502).

**Pre-registered consequence executed**: rolling-origin confirmation
NOT run (rule: only on (a) PASS); no production retrain, no promotion
— HARD STOP honored; nothing outside data/reports was written by the
gate. The sub-models and their boundary-disciplined side tables remain
committed and maintained for the future simulator (per-PA opportunity
decomposition is exactly the simulator's input grammar), and the
exposure vectors stand ready if a future phase revisits the 0.4-0.85
starter-share clip inside the production feature set. Gate artifact:
data/reports/phase5c_gate.json.

**Phase 5C summary**: C0 integrity fix live (quarantine + anomaly
line, contamination 0.0000%), C1/C2 sub-models built with full
boundary discipline (battery 67/67), C3 group S wired train/serve
parity, C4 gate FAILED honestly at the seed stage and the phase
stopped exactly where the pre-registration said it must. Production
model, all shadows, the hybrid artifact, and the daily routine were
untouched throughout.

---

## Phase 5D — event-driven rescoring + fun grading (2026-08-06, authorized)

Scope restated before any work: pure operations — production, all
shadows, the hybrid artifact, and every model stay UNTOUCHED. D1 watch
daemon (poll schedule/lineups, re-score on material changes to pending
games only), D2 postmortem additions (board-vintage line + non-scientific
parlay line), D3 end-to-end verification. Foreground only; commit per
stage.

### Stage D1 — watch daemon: COMPLETE (2026-08-06 20:15)

`python -m hrmodel watch [--interval 300]` (`hrmodel/watch.py`):

- **Polling**: inside a run window (default 09:00–23:00 local,
  configurable) the daemon re-fetches today's schedule + posted lineups
  via the existing `predict.fetch_day` every interval. `fetch_day`
  gained two additive fields (`status` = detailedState,
  home/away `probable_name`) — column-additive, no consumer selects
  positionally.
- **Change detection is PENDING-GAMES-ONLY by construction**:
  a game qualifies iff first pitch is still in the future and
  abstract_status is not Live/Final; in-progress and final games are
  excluded entirely (pinch-hitter/substitution churn is not a trigger).
  Material triggers per pending game: lineup first posted, posted
  lineup changed (scratch/swap/slot move, rendered as out/in/moved),
  probable first announced / changed / withdrawn, game time changed,
  postponement (checked before the pending gate so the status flip
  itself cannot mask it). The first poll establishes a baseline and
  never triggers.
- **On trigger**: live odds snapshot via the collector's `live_today`
  (rate-limited to >= 10 min between pulls regardless of trigger
  count), in-process `predict_date` re-run (no --refresh; archive copy
  lands as usual inside predict), then a compact CHANGE REPORT: what
  triggered per affected game; Board 1/2/5 entrants/exits from the
  archived rank columns (old vs new CSV joined on batter+team); the 5
  largest |Δp_hr| and |Δp_hybrid| moves old→new over pending-game rows
  only; new `market_quarantined` flags. Full predict board output is
  redirected to the day's watch log so the terminal stays compact.
- **Diagnosability**: heartbeat line every poll (n games,
  pending/in-progress/final counts); everything (heartbeats, triggers,
  reports, full predict output) appends to
  `data/reports/watch_log/YYYY-MM-DD.log`; clean Ctrl-C summary;
  `--max-polls N` for bounded runs (used by tonight's live
  verification). A failed poll or failed re-predict logs and continues;
  a dead odds API never blocks re-scoring.
- No notifications beyond the terminal.

### Stage D2 — postmortem additions: COMPLETE (2026-08-06 20:14)

- **(a) Board-vintage line per graded day**: for each graded matchup,
  the age of the board it was graded against in minutes before first
  pitch (doubleheader pairs = one matchup, sharing the earlier game's
  board), listed per game with median/min/max, plus a cumulative pooled
  line — the metric that shows what D1 buys. Stored per day in the
  postmortem JSON (`vintage`).
- **(b) "Parlay of the day"**, labeled (fun, NON-SCIENTIFIC) in every
  rendering: Board-5 top-3 (archived rank_hybrid when present, else
  p_hybrid rank) at the day's LATEST grading board (same choice as the
  drift join — most complete lineups); each leg graded did-he-homer-
  today over ALL the date's games; per-day line with per-leg HIT/miss
  and E[all 3] = p1·p2·p3; cumulative record (parlays hit, legs hit,
  Σ expected parlay products vs realized). Pure function
  `parlay_of_day` (unit-testable); `None` on days whose grading boards
  carry < 3 hybrid-scored rows.
- **Schema migration per the established precedent** (keyed on the new
  `vintage` field): the 3 stored days re-graded deterministically —
  pre-existing fields reproduce identically, new fields additive; all
  8 postmortem tests green unmodified.
- Live readout: 2026-08-05 graded tonight after the routine ingestion
  catch-up (statcast 08-05 + schedule rebuild — the morning --refresh
  that had not run today); its vintage line median 125m (min 90m —
  Angels@Orioles, max 275m); cumulative vintage median 174m over 38
  graded matchups. **No parlay line yet, correctly**: every graded
  day's grading boards predate the 2026-08-05 23:25 hybrid deployment
  (the 08-05 boards carrying p_hybrid were archived after first
  pitches and are rightly not grading boards). Today's boards carry
  p_hybrid, so the first live parlay line lands at tomorrow's grading.

### Stage D3 — end-to-end verification: COMPLETE (2026-08-06 20:30)

- **Trigger-path unit tests** (`tests/test_watch.py`, 5 tests):
  simulated lineup change (scratch + slot swap) and simulated
  probable-pitcher change both fire the injected re-predict and render
  a CHANGE REPORT (asserted contents: trigger lines, odds note, Δp_hr
  move with old→new, new quarantine flag, non-pending-team moves
  excluded from the Δ lists); in-progress games NEVER trigger — both
  via steady-state churn on a Live game's feed and via a pending game
  that went Live between polls with a changed feed; baseline poll
  never predicts; the >= 10 min odds rate limit holds across
  back-to-back triggers ("pull skipped" on the second); per-day
  trigger log written. Plus 2 new postmortem tests: `parlay_of_day`
  (leg grading incl. multi-game HR aggregation, expected = 3-leg
  product, None on pre-5B boards / < 3 scored rows / rank fallback,
  JSON-serializable) and vintage+parlay line rendering (day +
  cumulative).
- **Live watcher run** against tonight's real slate
  (`watch --interval 120 --max-polls 3`, 20:23–20:28 ET): three
  heartbeats — `11 games — 1 pending, 4 in-progress, 6 final` —
  correct for the hour (six early games final, four evening games in
  progress, the late West-coast game pending); baseline established on
  poll 1, zero triggers (the pending game's lineup was already posted
  at baseline — nothing material changed), clean stop at --max-polls,
  heartbeats mirrored to `data/reports/watch_log/2026-08-06.log`. No
  natural CHANGE REPORT occurred in the window, as allowed by the
  verification plan (heartbeats with correct counts are the tonight
  criterion; the report path is unit-covered).
- **Postmortem run**: 3 graded days (08-03/04/05) all rendering the
  new vintage line (cumulative median board age 174m over 38 graded
  matchups, min 11m, max 746m); parlay line correctly absent
  (no graded day's grading boards carry p_hybrid yet — first live
  parlay lands at tomorrow's grading of today's boards).
- **Battery: 74/74 PASS** (67 prior + 5 watch + 2 postmortem; exit 0,
  74 dots, `--collect-only` confirms 74).

**Phase 5D closed.** Pure operations throughout: production, all
shadows, the hybrid artifact, every model artifact, and all stored
evaluation reports untouched; the only data writes were the routine
ingestion catch-up (statcast 08-05, schedule rebuild), the postmortem
state/report, and the new watch log.
