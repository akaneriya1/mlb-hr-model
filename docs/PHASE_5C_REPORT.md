# Phase 5C — Final Report

Phase 5C is complete — five stages, five commits (`bcbd0a4`, `70035ef`, `88e0e5e`, `91e5b5a`, `230824a`), and the phase ended at the pre-registered stop with production, all shadows, and the hybrid untouched throughout. Final report:

## Stage C0 — odds-join integrity

**Root cause of the Alonso row**: not a name mismatch, not a wrong line, not a price-parse error. williamhill_us posted placeholder boards (+4000 stubs) for two late West-coast games hours before real props opened; the quotes were single-book, Yes-only, and survived solely via the Amendment 5B-1 fallback overround — never validated by cross-book agreement or an observed No side. Downstream, Alonso carried a fake +0.21 market edge and — worse — the bogus consensus fed the hybrid's base_margin (stored p_hybrid 0.0075, rank ~145, for Alonso/Henderson/Beavers).

**Fixes (all additive)**: a mechanical `quarantine_mask` (single-book AND no No-side AND implied <0.03 vs model >0.10, or >0.55 vs <0.05) applied at both the predict market join (flag column, implied/edge nulled, prices kept visible, per-row warning) and the hybrid's serving join (quarantined = no snapshot, p_hybrid NaN); an always-printed anomaly line in collect-odds; 7 new tests. Verified live: exactly 3/162 rows quarantined today, board re-run clean. Residual risks recorded: Schanuel's stub escapes (model 0.0985, just under the band) and a two-book coordinated placeholder board would pass — the collector anomaly line is the surveillance for both.

**Historical contamination scan**: **0 of 299,678 hybrid training rows (0.0000%)** flagged at the pre-registered thresholds — season × cutoff distribution empty; only 2 archive rows have implied <0.03 at all and both agree with the model (≤0.018). Well under the 0.5% threshold ⇒ **no hybrid rebuild flag**. The pathology is live-collector-only.

## Stages C1/C2 — sub-model standalone performance

**C1, PA-count distribution** (5 classes, frozen nl31/md200/lr0.05; Amendments: PA/game replaces runs/game as the offense feature; rows-proportional rounds):

| fold | model ll | baseline ll | Δ |
|---|---|---|---|
| 2019 | 1.04171 | 1.07586 | **−0.03415** |
| 2020 | 1.17664 | 1.15225 | +0.02439 (COVID) |
| 2021 | 1.02925 | 1.05915 | **−0.02990** |
| 2022 | 1.04348 | 1.02972 | +0.01376 |
| 2023 | 1.06185 | 1.05942 | +0.00242 |
| 2024 | 1.04317 | 1.04585 | **−0.00267** |
| 2025 | 1.05411 | 1.05327 | +0.00084 |
| 2026 | 1.08454 | 1.08290 | +0.00164 |

Honest read: big wins pre-2022, near-ties since — the slot × home/away empirical baseline is strong in the current era.

**C2, starter survival** (hazard form beat bucket on fold 1, 0.93425 vs 0.94434; deterministic rebuild): **8/8 fold wins** vs the empirical baseline, margins −0.091 to −0.213. The exposure vectors behave exactly as the mechanism implies — P(3rd PA vs starter) runs 0.84 (leadoff) → 0.13 (9-hole), and the 4th time through the order is nearly extinct (≤0.063 everywhere) — continuous structure the old 0.4–0.85 clip could never express.

## Stage C3 — group S + discipline

9 columns wired train/serve parity (439,812 side-table rows, zero nulls; live: 198/198 rows). The new exact refit-and-compare test **caught a real defect** — starter_bf's frame order depended on unstable sorts, so refits from subset builds diverged by up to 0.178; fixed with stable sorts + canonical ordering and rebuilt. Battery 67/67.

## Stage C4 — gate: FAIL, phase closed

| seed | base ll | base+S ll | diff |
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

Paired gap **−0.00016** — base+S was worse on **all 10 seeds** (−6.2× SE). Both Amendment-1 conditions fail; this is a clean negative, not a near-miss. The 502-feature model already encodes opportunity well enough (lineup_slot, pg_expected_bf, starter_pa_share) that group S adds only noise at the margin. Per the pre-registration: the rolling-origin table was **not run**, and the HARD STOP was honored — no production retrain of any kind occurred, and nothing was written outside `data/reports`. The sub-models stay committed and boundary-tested as the input grammar for the future simulator, which was recorded as their fallback value from the start.
