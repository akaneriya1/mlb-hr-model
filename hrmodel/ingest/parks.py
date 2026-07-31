"""Static park metadata table, 2015-present.

One row per MLB StatsAPI ``venue_id`` that hosted a regular- or post-season
game since 2015, including relocations (Rangers' two parks, A's Oakland ->
Sacramento, Rays' Steinbrenner Field 2025, Blue Jays' Buffalo/Dunedin 2020-21)
and special-event venues (London, Seoul, Tokyo, Mexico City, Williamsport,
Field of Dreams, Rickwood, Bristol, Fort Bragg, Omaha, Puerto Rico, Vegas).

Sources
-------
- ``lat, lon, elevation_m, roof_type, cf_azimuth_deg, tz``: MLB StatsAPI
  ``/v1/venues?hydrate=location,fieldInfo`` (pulled once 2026-07-30 and
  hard-coded; ``azimuthAngle`` is the compass bearing home plate -> center
  field). Venues where the API lacked coordinates/azimuth are hand-filled
  and flagged ``approx=True``.
- ``hr_pf_*``: Baseball Savant statcast park factors (3-year rolling HR
  factor by batter handedness, 100 = neutral), read off Savant circa the
  2024 season and hand-rounded. These are static approximations — they do
  NOT track year-to-year changes (e.g. Camden's 2022 LF wall move is baked
  in at its post-2022 value). Documented tradeoff: park factors move slowly
  and the model also sees raw park identity via venue features.

Design choice for international/special venues: kept, with neutral (100)
park factors and ``approx=True``; they are a handful of games and the model
sees elevation/roof/weather directly.

Roof mapping: API "Open" -> open, "Retractable" -> retractable,
"Dome" -> fixed.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

_FT_PER_M = 3.28084

# venue_id, name, lat, lon, elev_ft, roof, cf_az, tz, pf, pf_lhb, pf_rhb, approx
_PARKS: list[tuple] = [
    (1,    "Angel Stadium",               33.8002,  -117.8824,  151, "open",        43.6, "America/Los_Angeles", 106, 104, 108, False),
    (2,    "Oriole Park at Camden Yards", 39.2838,   -76.6217,   33, "open",        31.0, "America/New_York",     96, 108,  85, False),
    (3,    "Fenway Park",                 42.3465,   -71.0974,   21, "open",        45.0, "America/New_York",     90,  78,  98, False),
    (4,    "Rate Field",                  41.8300,   -87.6342,  595, "open",       127.0, "America/Chicago",     116, 118, 114, False),
    (5,    "Progressive Field",           41.4959,   -81.6853,  653, "open",         0.0, "America/New_York",     98, 100,  96, False),
    (7,    "Kauffman Stadium",            39.0516,   -94.4805,  856, "open",        46.0, "America/Chicago",      82,  80,  84, False),
    (10,   "Oakland Coliseum",            37.7515,  -122.2007,   10, "open",        55.0, "America/Los_Angeles",  84,  82,  86, False),
    (12,   "Tropicana Field",             27.7678,   -82.6525,   15, "fixed",      359.0, "America/New_York",     96,  95,  97, False),
    (13,   "Globe Life Park in Arlington",32.7513,   -97.0827,  545, "open",       135.0, "America/Chicago",     110, 110, 110, False),
    (14,   "Rogers Centre",               43.6416,   -79.3892,  270, "retractable",345.0, "America/Toronto",     104, 106, 102, False),
    (15,   "Chase Field",                 33.4453,  -112.0667, 1086, "retractable",  0.0, "America/Phoenix",      97, 100,  95, False),
    (16,   "Turner Field",                33.7350,   -84.3890, 1000, "open",        29.0, "America/New_York",     98,  98,  98, True),
    (17,   "Wrigley Field",               41.9482,   -87.6555,  595, "open",        37.0, "America/Chicago",     102, 100, 104, False),
    (19,   "Coors Field",                 39.7560,  -104.9941, 5190, "open",         4.0, "America/Denver",      112, 113, 111, False),
    (22,   "Dodger Stadium",              34.0737,  -118.2405,  515, "open",        26.0, "America/Los_Angeles", 110, 112, 108, False),
    (31,   "PNC Park",                    40.4469,   -80.0058,  780, "open",       116.0, "America/New_York",     91,  86,  94, False),
    (32,   "American Family Field",       43.0284,   -87.9710,  597, "retractable",129.0, "America/Chicago",     112, 114, 110, False),
    (680,  "T-Mobile Park",               47.5913,  -122.3325,   10, "retractable", 49.0, "America/Los_Angeles",  96,  98,  94, False),
    (2392, "Daikin Park",                 29.7570,   -95.3555,   45, "retractable",343.0, "America/Chicago",     106, 100, 112, False),
    (2394, "Comerica Park",               42.3391,   -83.0487,  600, "open",       150.0, "America/Detroit",      92,  94,  90, False),
    (2395, "Oracle Park",                 37.7784,  -122.3894,    0, "open",        85.0, "America/Los_Angeles",  82,  72,  88, False),
    (2397, "Tokyo Dome",                  35.7056,   139.7519,   26, "fixed",        0.0, "Asia/Tokyo",          100, 100, 100, True),
    (2523, "George M. Steinbrenner Field",27.9800,   -82.5070,   34, "open",        60.0, "America/New_York",    115, 125, 106, True),
    (2529, "Sutter Health Park",          38.5799,  -121.5125,   24, "open",        46.0, "America/Los_Angeles", 104, 102, 105, True),
    (2535, "Hiram Bithorn Stadium",       18.4167,   -66.0728,   16, "open",        10.0, "America/Puerto_Rico", 100, 100, 100, True),
    (2536, "TD Ballpark",                 27.9746,   -82.7913,   19, "open",       138.0, "America/New_York",    100, 100, 100, True),
    (2602, "Great American Ball Park",    39.0974,   -84.5066,  535, "open",       122.0, "America/New_York",    131, 135, 128, False),
    (2680, "Petco Park",                  32.7079,  -117.1573,   23, "open",         0.0, "America/Los_Angeles",  95,  92,  98, False),
    (2681, "Citizens Bank Park",          39.9054,   -75.1672,   20, "open",         9.0, "America/New_York",    113, 112, 114, False),
    (2701, "Estadio de Beisbol Monterrey",25.7230,  -100.3110, 1770, "open",       145.0, "America/Monterrey",   100, 100, 100, True),
    (2735, "Journey Bank Ballpark",       41.2420,   -77.0475,  525, "open",        45.0, "America/New_York",    100, 100, 100, True),
    (2756, "Sahlen Field",                42.8808,   -78.8740,  585, "open",       157.0, "America/New_York",    103, 103, 103, True),
    (2889, "Busch Stadium",               38.6226,   -90.1929,  460, "open",        62.0, "America/Chicago",      88,  87,  89, False),
    (3289, "Citi Field",                  40.7575,   -73.8456,   10, "open",        13.0, "America/New_York",    101, 103,  99, False),
    (3309, "Nationals Park",              38.8729,   -77.0075,   35, "open",        28.0, "America/New_York",    100,  98, 102, False),
    (3312, "Target Field",                44.9818,   -93.2779,  828, "open",       129.0, "America/Chicago",      96,  94,  98, False),
    (3313, "Yankee Stadium",              40.8292,   -73.9265,   55, "open",        75.0, "America/New_York",    117, 128, 108, False),
    (3949, "Rickwood Field",              33.5023,   -86.8564,  560, "open",        60.0, "America/Chicago",     100, 100, 100, True),
    (4169, "loanDepot park",              25.7780,   -80.2195,   10, "retractable",128.0, "America/New_York",     92,  90,  94, False),
    (4705, "Truist Park",                 33.8907,   -84.4676, 1001, "open",       145.0, "America/New_York",    105, 102, 107, False),
    (5010, "Fort Bragg Field",            35.1390,   -78.9990,  200, "open",        45.0, "America/New_York",    100, 100, 100, True),
    (5150, "Gocheok Sky Dome",            37.4982,   126.8670,   66, "fixed",        0.0, "Asia/Seoul",          100, 100, 100, True),
    (5325, "Globe Life Field",            32.7473,   -97.0818,  545, "retractable", 30.0, "America/Chicago",      98, 100,  96, False),
    (5340, "Estadio Alfredo Harp Helu",   19.4042,   -99.0907, 7349, "open",        30.0, "America/Mexico_City", 100, 100, 100, True),
    (5355, "Las Vegas Ballpark",          36.1526,  -115.3299, 2750, "open",        45.0, "America/Los_Angeles", 100, 100, 100, True),
    (5365, "TD Ameritrade Park",          41.2586,   -95.9378, 1033, "open",       120.0, "America/Chicago",     100, 100, 100, True),
    (5381, "London Stadium",              51.5386,    -0.0166,   33, "open",        45.0, "Europe/London",       100, 100, 100, True),
    (5445, "Field of Dreams",             42.4982,   -91.0565,  984, "open",        30.0, "America/Chicago",     100, 100, 100, True),
    (6130, "Bristol Motor Speedway",      36.5156,   -82.2569, 1500, "open",        45.0, "America/New_York",    100, 100, 100, True),
]

COLUMNS = [
    "venue_id", "name", "lat", "lon", "elevation_ft", "roof_type",
    "cf_azimuth_deg", "tz", "hr_pf_overall", "hr_pf_lhb", "hr_pf_rhb", "approx",
]


@lru_cache(maxsize=1)
def park_table() -> pd.DataFrame:
    """The park table with elevation converted to meters."""
    df = pd.DataFrame(_PARKS, columns=COLUMNS)
    df["elevation_m"] = (df.pop("elevation_ft") / _FT_PER_M).round(1)
    return df


def unmatched_venues(venue_ids: pd.Series) -> pd.Series:
    """Venue ids present in schedule data but missing from the park table."""
    known = set(park_table()["venue_id"])
    return venue_ids[~venue_ids.isin(known)].drop_duplicates()
