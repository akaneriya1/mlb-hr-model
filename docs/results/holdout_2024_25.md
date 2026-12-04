# Canonical holdout report — production configuration, 2024-2025

_Generated 2026-12-04T20:28:08+00:00 by `python -m hrmodel evaluate` (hrmodel/model/canonical_eval.py). No model was trained to produce it._

**What is scored.** The production configuration (502 features, production hyperparameters, isotonic + top-end shrink calibration) as its out-of-time twin `data/models/research/phase4_track1_candidate`: trained on seasons <= 2022, calibrated on 2023 (g = 0.95), never fit on 2024-25. The deployed artifact itself trains on 2024-25 and cannot be evaluated on them. Equivalence to `model/production_config.json` and reproduction of the recorded Phase 4 test log loss are asserted on every run.

**Selection caveat.** 2024-25 was consulted in four research phases, so these numbers carry some selection optimism; the set is retired as an arbiter for new decisions.

## Full holdout — 89,082 player-games over 419 dates, HR rate 0.1156

| model | log loss | Brier | AUC | ECE | top-decile ECE | top-5 | top-10 | top-20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **hrmodel (production config)** | 0.34695 | 0.09999 | 0.6329 | 0.0074 | 0.0119 | 0.242 | 0.225 | 0.204 |
| (a) league base rate | 0.35827 | 0.10229 | 0.5000 | 0.0058 | nan | 0.122 | 0.122 | 0.124 |
| (b) batter HR/PA x mean PA | 0.35061 | 0.10069 | 0.6077 | 0.0050 | 0.0050 | 0.242 | 0.214 | 0.189 |
| (c) batter HR/PA x expected PA (slot) | 0.34979 | 0.10055 | 0.6128 | 0.0045 | 0.0063 | 0.244 | 0.214 | 0.192 |
| (d) previous-season HR rank | 0.35409 | 0.10137 | 0.5829 | 0.0107 | 0.0039 | 0.194 | 0.187 | 0.181 |

Top-K = share of each day's K highest-ranked batters who homered (pooled over days).

## Versus the betting market — 79,226 rows (88.9%) with both morning and closing de-vigged prices, 419 dates

| model | log loss | Brier | AUC | ECE | top-decile ECE |
|---|---:|---:|---:|---:|---:|
| **hrmodel (production config)** | 0.35523 | 0.10296 | 0.6281 | 0.0072 | 0.0144 |
| market, morning (de-vigged consensus) | 0.35799 | 0.10350 | 0.6270 | 0.0250 | 0.0312 |
| market, closing (de-vigged consensus) | 0.35793 | 0.10348 | 0.6278 | 0.0252 | 0.0307 |
| 50/50 blend: model + closing | 0.35545 | 0.10295 | 0.6321 | 0.0155 | 0.0161 |
| (a) league base rate | 0.36583 | 0.10518 | 0.5000 | 0.0019 | nan |
| (b) batter HR/PA x mean PA | 0.35846 | 0.10361 | 0.6048 | 0.0039 | 0.0059 |
| (c) batter HR/PA x expected PA (slot) | 0.35780 | 0.10348 | 0.6090 | 0.0037 | 0.0044 |
| (d) previous-season HR rank | 0.36176 | 0.10427 | 0.5810 | 0.0092 | 0.0047 |

## Paired date-block bootstrap vs the market (new analysis)

10,000 resamples of game dates with replacement (seed 42), the same methodology as the pre-registered promotion gates. Delta = first minus second; negative = first has lower log loss. `P(<0)` = share of resamples below zero.

| comparison | Δ log loss | 95% CI | P(<0) |
|---|---:|---:|---:|
| model - closing | -0.00271 | [-0.00339, -0.00201] | 1.000 |
| blend - closing | -0.00249 | [-0.00280, -0.00217] | 1.000 |
| model - morning | -0.00276 | [-0.00345, -0.00207] | 1.000 |

| comparison | Δ Brier | 95% CI | P(<0) |
|---|---:|---:|---:|
| model - closing | -0.000527 | [-0.000686, -0.000369] | 1.000 |
| blend - closing | -0.000532 | [-0.000612, -0.000452] | 1.000 |
| model - morning | -0.000542 | [-0.000697, -0.000385] | 1.000 |

| comparison | Δ AUC | 95% CI | P(<0) |
|---|---:|---:|---:|
| model - closing | +0.0003 | [-0.0027, +0.0033] | 0.426 |
| blend - closing | +0.0042 | [+0.0027, +0.0058] | 0.000 |
| model - morning | +0.0011 | [-0.0018, +0.0042] | 0.232 |

**How to read this.** The log-loss and Brier edges are robust (every resample below zero), but the AUC difference vs the closing market is not distinguishable from zero: the model and the market rank batters about equally well. Most of the edge is calibration — the de-vigged consensus has ECE 0.0252 vs the model's 0.0072, and even baseline (c) scores 0.35780 vs the closing market's 0.35793 on these rows. The defensible claim is 'better-calibrated probabilities than the de-vigged closing consensus', not 'better information than the market'. The blend's significant AUC gain says the two carry partly different information.

## Calibration at the top

- Top predicted decile: mean predicted minus observed = +0.0119 (positive = overconfident).
- 'Q5 overshoot' (quintile where the model sits furthest ABOVE the closing market): +0.0241.

## Flat-stake betting simulation (existing methodology, market/clv_eval.simulate)

1 unit on Yes at the snapshot's best posted price when the model exceeds that price's raw implied probability by more than the threshold. Bootstrap 95% CIs resample bets.

| snapshot | threshold | bets | win rate | ROI | ROI 95% CI | mean CLV | CLV 95% CI |
|---|---:|---:|---:|---:|---|---:|---|
| morning | 0.02 | 8,935 | 0.147 | +0.050 | [-0.0034, +0.1058] | +0.0134 | [+0.0131, +0.0136] |
| closing (reference) | 0.02 | 8,818 | 0.146 | +0.047 | [-0.0083, +0.1027] | — | n/a |
| morning | 0.04 | 2,629 | 0.166 | +0.058 | [-0.0356, +0.1536] | +0.0147 | [+0.0142, +0.0153] |
| closing (reference) | 0.04 | 2,513 | 0.167 | +0.089 | [-0.0142, +0.1897] | — | n/a |
| morning | 0.06 | 637 | 0.196 | +0.081 | [-0.1030, +0.2677] | +0.0168 | [+0.0155, +0.0181] |
| closing (reference) | 0.06 | 604 | 0.197 | +0.064 | [-0.1240, +0.2486] | — | n/a |

## Monthly discrimination

| month | n | HR rate | AUC |
|---:|---:|---:|---:|
| 3 | 2,106 | 0.1178 | 0.6047 |
| 4 | 14,130 | 0.1036 | 0.6305 |
| 5 | 14,760 | 0.1099 | 0.6277 |
| 6 | 14,436 | 0.1171 | 0.6377 |
| 7 | 13,248 | 0.1243 | 0.6346 |
| 8 | 15,048 | 0.1251 | 0.6282 |
| 9 | 13,788 | 0.1131 | 0.6325 |
| 10 | 1,530 | 0.1196 | 0.6763 |
| 11 | 36 | 0.1111 | 0.4609 |

Figures: `docs/figures/`.
