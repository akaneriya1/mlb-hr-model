"""Central configuration for the hrmodel pipeline.

Every tunable constant in the project lives here: filesystem layout, season
range, rolling-window sizes, empirical-Bayes shrinkage constants, label
blending alpha, and split boundaries. Modules must import from here rather
than hard-coding values.

Invariants
----------
- Row grain of the training table is (batter_id, game_pk).
- Temporal splits: train <= TRAIN_END_SEASON, val == VAL_SEASON,
  test in TEST_SEASONS. Never random splits.
- All paths are relative to DATA_DIR which is gitignored.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STATCAST_DIR = RAW_DIR / "statcast"
SCHEDULE_DIR = RAW_DIR / "schedule"
WEATHER_DIR = RAW_DIR / "weather"
INTERIM_DIR = DATA_DIR / "interim"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = DATA_DIR / "models"
REPORTS_DIR = DATA_DIR / "reports"
PREDICTIONS_DIR = PROJECT_ROOT / "predictions"

# Manifest of statcast dates that failed to download (retried at end of run).
STATCAST_FAILED_MANIFEST = STATCAST_DIR / "_failed_dates.json"

# ---------------------------------------------------------------------------
# Seasons & splits
# ---------------------------------------------------------------------------
FIRST_SEASON = 2015          # first Statcast season
def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    # Before March, the "current" completed-data season is last year.
    return today.year if today.month >= 3 else today.year - 1

# Approximate season windows used to bound daily statcast pulls. Regular
# season + postseason; generous margins are fine because empty days return
# no rows and are cached as empty parquet files.
SEASON_DATE_RANGES: dict[int, tuple[str, str]] = {
    2015: ("2015-04-05", "2015-11-01"),
    2016: ("2016-04-03", "2016-11-02"),
    2017: ("2017-04-02", "2017-11-01"),
    2018: ("2018-03-29", "2018-10-28"),
    2019: ("2019-03-20", "2019-10-30"),  # opener in Japan
    2020: ("2020-07-23", "2020-10-27"),  # COVID 60-game season
    2021: ("2021-04-01", "2021-11-02"),
    2022: ("2022-04-07", "2022-11-05"),
    2023: ("2023-03-30", "2023-11-01"),
    2024: ("2024-03-20", "2024-10-30"),  # Seoul series opener
    2025: ("2025-03-18", "2025-11-01"),  # Tokyo series opener
    2026: ("2026-03-25", "2026-11-04"),
}

TRAIN_END_SEASON = 2022      # train <= 2022
VAL_SEASON = 2023            # validation
TEST_SEASONS = (2024, 2025)  # frozen test
SLATE_FIRST_SEASON = 2016    # 2015 burns in as history only

# ---------------------------------------------------------------------------
# Label blending
# ---------------------------------------------------------------------------
ALPHA_DEFAULT = 0.65
ALPHA_GRID = (1.0, 0.8, 0.65, 0.5, 0.35)

# ---------------------------------------------------------------------------
# Rolling windows (count-based, strictly as-of)
# ---------------------------------------------------------------------------
BATTER_PA_WINDOWS = (100, 250, 750)      # PA-denominated stats
BATTER_BBE_WINDOWS = (30, 100, 400)      # batted-ball-denominated stats
PITCHER_BF_WINDOWS = (100, 400, 1200)    # batters-faced windows

# ---------------------------------------------------------------------------
# Empirical-Bayes shrinkage constants k (rate_shrunk = (s + k*lg) / (n + k)).
# League rate is the trailing-365-day league mean as of the row's date.
# Platoon splits double these.
# ---------------------------------------------------------------------------
SHRINKAGE_K: dict[str, float] = {
    # fast-stabilizing EV-based stats (denominator: BBE)
    "barrel_rate": 40.0,
    "pulled_barrel_rate": 40.0,
    "hard_hit_rate": 40.0,
    "sweet_spot_rate": 40.0,
    "fb_rate": 40.0,
    "xhr_per_bbe": 60.0,
    "xwobacon": 120.0,
    # slow stats (denominator: PA)
    "iso": 250.0,
    "hr_per_pa": 250.0,
    "bb_rate": 250.0,
    "k_rate": 250.0,
    # swing-denominated
    "swstr_rate": 300.0,
    "swing_rate": 300.0,
    "fast_swing_rate": 100.0,
    # pitcher-specific overrides
    "hr_per_pa_allowed": 500.0,   # HR/FB mostly noise for pitchers
    "gb_rate": 100.0,
}
PLATOON_K_MULTIPLIER = 2.0

# ---------------------------------------------------------------------------
# Zone-fit grid
# ---------------------------------------------------------------------------
ZONE_GRID_N = 7                     # 7x7 extended zone
ZONE_X_RANGE = (-1.5, 1.5)          # plate_x feet
ZONE_Z_RANGE = (-0.5, 1.5)          # normalized (plate_z - sz_bot)/(sz_top - sz_bot)
ZONE_GAUSS_SIGMA = 0.9              # smoothing kernel in cell units
ZONE_REFRESH = "monthly"            # surfaces precomputed monthly (staleness tradeoff)

# ---------------------------------------------------------------------------
# Mixture weighting (starter vs bullpen exposure)
# ---------------------------------------------------------------------------
STARTER_SHARE_CLIP = (0.40, 0.85)
STARTER_BF_NORM = 38.0              # expected_bf / 38 -> raw share
BULLPEN_LOOKBACK_DAYS = 14
BULLPEN_LOAD_DAYS = 3

# ---------------------------------------------------------------------------
# Ingestion politeness
# ---------------------------------------------------------------------------
STATCAST_SLEEP_SECONDS = 2.5
REQUEST_TIMEOUT = 30

# Statcast bat-tracking fields exist only from the 2023 All-Star break on.
BAT_TRACKING_START = "2023-07-14"

# Model artifacts
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Fresh-clone guard: data/ is not distributed with the repository
# ---------------------------------------------------------------------------
def _populated(p: Path) -> bool:
    return p.is_file() or (p.is_dir() and any(p.iterdir()))


def require_data(command: str, *paths: Path, any_of: tuple[Path, ...] = (),
                 hint: str = "") -> None:
    """Exit with a clear message (no traceback) if a CLI command's inputs
    are absent — e.g. on a fresh clone, where data/ does not exist."""
    def rel(p: Path) -> str:
        return str(p.relative_to(PROJECT_ROOT))

    missing = [rel(p) for p in paths if not _populated(p)]
    if any_of and not any(_populated(p) for p in any_of):
        missing.append(" or ".join(rel(p) for p in any_of))
    if not missing:
        return
    lines = [f"`hrmodel {command}` requires data/ (not included in the "
             "repository). Missing:"]
    lines += [f"  - {m}" for m in missing]
    if hint:
        lines.append(hint)
    lines.append("See README 'Data not included' for the rebuild sequence.")
    raise SystemExit("\n".join(lines))
