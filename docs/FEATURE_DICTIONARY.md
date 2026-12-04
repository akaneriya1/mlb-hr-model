# hrmodel feature dictionary (auto-generated)

## Batter PA-window stats

Windows count plate appearances. `bh_` variants are the platoon split vs the opposing starter's hand (k doubled). Every rate ships with a `_n` raw-denominator column.

| feature | numerator | denominator | shrinkage k | windows |
|---|---|---|---|---|
| `b_hr_per_pa_{W}` | `is_hr` | `one` | 250 | 100, 250, 750, prev-season |
| `b_iso_{W}` | `iso_tb` | `is_ab` | 250 | 100, 250, 750, prev-season |
| `b_bb_rate_{W}` | `is_bb` | `one` | 250 | 100, 250, 750, prev-season |
| `b_k_rate_{W}` | `is_k` | `one` | 250 | 100, 250, 750, prev-season |
| `b_swing_rate_{W}` | `n_swings` | `n_pitches` | 300 | 100, 250, 750, prev-season |
| `b_swstr_rate_{W}` | `n_whiffs` | `n_swings` | 300 | 100, 250, 750, prev-season |
| `b_avg_bat_speed_{W}` | `bat_speed_v` | `has_bat_speed` | 100 | 100, 250, 750, prev-season |
| `b_fast_swing_rate_{W}` | `is_fast_swing` | `has_bat_speed` | 100 | 100, 250, 750, prev-season |

## Batter BBE-window stats

Windows count batted-ball events. `avg_ev_sq` becomes `ev_p90` (normal-approx rolling 90th percentile of EV).

| feature | numerator | denominator | shrinkage k | windows |
|---|---|---|---|---|
| `b_barrel_rate_{W}` | `is_barrel` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_pulled_barrel_rate_{W}` | `is_pulled_barrel` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_hard_hit_rate_{W}` | `is_hard_hit` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_sweet_spot_rate_{W}` | `is_sweet_spot` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_fb_rate_{W}` | `is_fb` | `one` | 40 | 30, 100, 400, prev-season |
| `b_avg_launch_angle_{W}` | `la_v` | `tracked_la` | 40 | 30, 100, 400, prev-season |
| `b_avg_ev_{W}` | `ev_v` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_avg_ev_sq_{W}` | `ev_sq` | `tracked` | 40 | 30, 100, 400, prev-season |
| `b_xwobacon_{W}` | `xwoba_v` | `has_xwoba` | 120 | 30, 100, 400, prev-season |
| `b_xhr_per_bbe_{W}` | `xhr_v` | `one` | 60 | 30, 100, 400, prev-season |

## Pitcher BF-window stats

Windows count batters faced. `ph_` variants split vs batter side. `pen_` variants aggregate the opposing team's relief PAs over windows (200, 600).

| feature | numerator | denominator | shrinkage k | windows |
|---|---|---|---|---|
| `p_k_rate_{W}` | `is_k` | `one` | 250 | 100, 400, 1200, prev-season |
| `p_bb_rate_{W}` | `is_bb` | `one` | 250 | 100, 400, 1200, prev-season |
| `p_swstr_rate_{W}` | `n_whiffs` | `n_swings` | 300 | 100, 400, 1200, prev-season |
| `p_hr_per_pa_allowed_{W}` | `is_hr` | `one` | 500 | 100, 400, 1200, prev-season |
| `p_gb_rate_{W}` | `is_gb` | `is_bbe` | 100 | 100, 400, 1200, prev-season |
| `p_barrel_rate_allowed_{W}` | `is_barrel` | `tracked` | 40 | 100, 400, 1200, prev-season |
| `p_hard_hit_allowed_{W}` | `is_hard_hit` | `tracked` | 40 | 100, 400, 1200, prev-season |
| `p_fb_rate_allowed_{W}` | `is_fb` | `is_bbe` | 40 | 100, 400, 1200, prev-season |
| `p_xwobacon_allowed_{W}` | `xwoba_v` | `has_xwoba` | 120 | 100, 400, 1200, prev-season |
| `p_xhr_per_bbe_allowed_{W}` | `xhr_v` | `is_bbe` | 60 | 100, 400, 1200, prev-season |

## Batter pitch-class stats

cls in fast, break, off (game-class row windows). Dot-producted with starter usage into `arsenal_fit_*`.

| feature | numerator | denominator | shrinkage k | windows |
|---|---|---|---|---|
| `bcls_{cls}_whiff_{W}` | `whiffs` | `swings` | 150 | 150, prev-season |
| `bcls_{cls}_xwobacon_{W}` | `xwoba_sum` | `xwoba_n` | 60 | 150, prev-season |
| `bcls_{cls}_xhr_bbe_{W}` | `xhr_sum` | `bbe` | 40 | 150, prev-season |

## Pitcher game-stream (`pg_`)

`days_rest` (clipped 0-30), `expected_bf` (shrunk mean BF over last 10 starts), `is_starter_role` (>=60% of last 10 appearances are starts), `velo_l3` / `velo_30d` / `velo_decline` (FF+SI release speed), usage fractions over trailing 365d: `pg_usage_ff`, `pg_usage_si`, `pg_usage_ct`, `pg_usage_sl`, `pg_usage_cb`, `pg_usage_ch`, `pg_usage_sp`

## Matchup & context

`zone_fit` (7x7 batter damage surface x pitcher location distribution, monthly, trailing 24/12 months through prior month), `platoon_adv`, `starter_pa_share`, `blended_*` mixes, `expected_pa` (slot x home/away, train years only), park (`hr_pf_overall`, `hr_pf_side`, `elevation_m`), weather (`temp_c`, `wind_out_mps` positive=out to CF, `wind_cross_mps`, `humidity_pct`, `pressure_hpa`, `roof_likely_closed`), `lineup_slot`, `is_home`, `month`, `is_night`, `is_doubleheader`, `b_career_pa`.
