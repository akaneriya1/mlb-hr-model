"""Auto-generate the feature dictionary from the stat definitions in code.

Writes ``data/reports/feature_dictionary.md`` enumerating every feature
family with its numerator/denominator, windows, and shrinkage constant.
"""

from __future__ import annotations

from hrmodel import config
from hrmodel.build.player_day import (
    BATTER_BBE_STATS,
    BATTER_PA_STATS,
    PITCH_CLASSES,
    PITCHER_STATS,
)
from hrmodel.build.zonefit import CLASS3_SQL, CLASS_STATS


def generate() -> str:
    lines = ["# hrmodel feature dictionary (auto-generated)\n"]

    def table(title: str, stats, windows, prefix: str, note: str) -> None:
        lines.append(f"## {title}\n\n{note}\n")
        lines.append("| feature | numerator | denominator | shrinkage k | windows |")
        lines.append("|---|---|---|---|---|")
        for s in stats:
            ws = ", ".join(str(w) for w in windows) + ", prev-season"
            lines.append(f"| `{prefix}{s.name}_{{W}}` | `{s.num_col}` | "
                         f"`{s.den_col}` | {s.k:g} | {ws} |")
        lines.append("")

    table("Batter PA-window stats", BATTER_PA_STATS, config.BATTER_PA_WINDOWS,
          "b_", "Windows count plate appearances. `bh_` variants are the "
          "platoon split vs the opposing starter's hand (k doubled). Every "
          "rate ships with a `_n` raw-denominator column.")
    table("Batter BBE-window stats", BATTER_BBE_STATS, config.BATTER_BBE_WINDOWS,
          "b_", "Windows count batted-ball events. `avg_ev_sq` becomes "
          "`ev_p90` (normal-approx rolling 90th percentile of EV).")
    table("Pitcher BF-window stats", PITCHER_STATS, config.PITCHER_BF_WINDOWS,
          "p_", "Windows count batters faced. `ph_` variants split vs "
          "batter side. `pen_` variants aggregate the opposing team's "
          f"relief PAs over windows {(200, 600)}.")
    table("Batter pitch-class stats", CLASS_STATS, (150,), "bcls_{cls}_",
          "cls in " + ", ".join(CLASS3_SQL) + " (game-class row windows). "
          "Dot-producted with starter usage into `arsenal_fit_*`.")

    lines.append("## Pitcher game-stream (`pg_`)\n")
    lines.append("`days_rest` (clipped 0-30), `expected_bf` (shrunk mean BF "
                 "over last 10 starts), `is_starter_role` (>=60% of last 10 "
                 "appearances are starts), `velo_l3` / `velo_30d` / "
                 "`velo_decline` (FF+SI release speed), usage fractions over "
                 "trailing 365d: " +
                 ", ".join(f"`pg_usage_{c}`" for c in PITCH_CLASSES) + "\n")
    lines.append("## Matchup & context\n")
    lines.append(
        "`zone_fit` (7x7 batter damage surface x pitcher location "
        "distribution, monthly, trailing 24/12 months through prior month), "
        "`platoon_adv`, `starter_pa_share`, `blended_*` mixes, "
        "`expected_pa` (slot x home/away, train years only), park "
        "(`hr_pf_overall`, `hr_pf_side`, `elevation_m`), weather (`temp_c`, "
        "`wind_out_mps` positive=out to CF, `wind_cross_mps`, "
        "`humidity_pct`, `pressure_hpa`, `roof_likely_closed`), "
        "`lineup_slot`, `is_home`, `month`, `is_night`, `is_doubleheader`, "
        "`b_career_pa`.\n")
    return "\n".join(lines)


def main() -> None:
    # tracked so the README can link it (data/ is not distributed)
    out = config.PROJECT_ROOT / "docs" / "FEATURE_DICTIONARY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
