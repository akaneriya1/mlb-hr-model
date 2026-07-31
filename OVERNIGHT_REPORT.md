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
