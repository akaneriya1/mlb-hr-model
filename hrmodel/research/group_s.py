"""Phase 5C Stage C3: feature group S — opportunity decomposition.

Group S (9 columns):
  pa_e, pa_var, pa_p_ge5          — PA-count distribution (Stage C1)
  sx_p_pass1..sx_p_pass5          — per-pass starter-exposure (Stage C2)
  sx_starter_share                — survival-implied starter share

sx_starter_share = E[# PA vs starter] / E[PA], with
E[# PA vs starter] = sum_j sx_p_passj * P(PA >= j). P(PA >= 1) and
P(PA >= 2) are taken as 1 (the <=2 class cannot split 0/1 from 2;
starting batters with < 2 PA are ~1% of rows — approximation recorded
in OVERNIGHT_REPORT Phase 5C); P(PA >= 3) = 1 - pa_p_le2,
P(PA >= 4) = pa_p_4 + pa_p_5 + pa_p_ge6, P(PA >= 5) = pa_p_ge5.

Two access paths, one formula:
  side_table_frame(seasons) — training/eval: joins the stored
    cross-fit/forward side tables (boundary discipline enforced at
    build time, asserted by test_submodel_boundaries.py).
  compute_live(feats_df, date, games) — serving: scores today's slate
    with the two serving models through the SAME feature-construction
    functions the builders used (attach_features / team_offense_for /
    survival), then applies the same formula. Wired into
    predict_date's assemble path best-effort, like the track1 block.
"""

from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from hrmodel import config
from hrmodel.research import pa_count as pc
from hrmodel.research import starter_bf as sb

log = logging.getLogger(__name__)

GROUP_S = ["pa_e", "pa_var", "pa_p_ge5",
           "sx_p_pass1", "sx_p_pass2", "sx_p_pass3", "sx_p_pass4",
           "sx_p_pass5", "sx_starter_share"]


def _starter_share(df: pd.DataFrame) -> pd.Series:
    p_ge = {1: 1.0, 2: 1.0,
            3: 1.0 - df["pa_p_le2"],
            4: df["pa_p_4"] + df["pa_p_5"] + df["pa_p_ge6"],
            5: df["pa_p_ge5"]}
    e_vs = sum(df[f"sx_p_pass{j}"] * p_ge[j] for j in range(1, 6))
    return (e_vs / df["pa_e"]).clip(0, 1)


def side_table_frame(seasons: list[int]) -> pd.DataFrame:
    """(batter, game_pk) + the 9 group-S columns from stored side
    tables (cross-fit within training years, strictly forward after)."""
    pa = pd.concat([pd.read_parquet(pc.SIDE_DIR / f"season={s}.parquet")
                    for s in seasons if
                    (pc.SIDE_DIR / f"season={s}.parquet").exists()],
                   ignore_index=True)
    sx = pd.concat([pd.read_parquet(sb.SIDE_DIR / f"season={s}.parquet")
                    for s in seasons if
                    (sb.SIDE_DIR / f"season={s}.parquet").exists()],
                   ignore_index=True)
    df = pa.merge(sx, on=["batter", "game_pk"], how="inner")
    df["sx_starter_share"] = _starter_share(df)
    return df[["batter", "game_pk"] + GROUP_S]


# ---------------------------------------------------------------------------
# live serving
# ---------------------------------------------------------------------------
def _live_pa_probs(feats_df: pd.DataFrame, games: pd.DataFrame
                   ) -> tuple[np.ndarray, dict]:
    meta = json.loads((pc.MODEL_DIR / "meta.json").read_text())
    b = lgb.Booster(model_file=str(pc.MODEL_DIR / "model.txt"))
    sl = feats_df.copy()
    if "team_id" not in sl.columns:
        gm = games.set_index("game_pk")
        sl["team_id"] = np.where(
            sl["is_home"].astype(bool),
            sl["game_pk"].map(gm["home_team_id"]),
            sl["game_pk"].map(gm["away_team_id"]))
    sl["season"] = pd.to_datetime(sl["official_date"]).dt.year
    day = pc.team_game_table([int(sl["season"].iloc[0])])
    sl["game_date"] = pd.to_datetime(sl["official_date"])
    team = pc.team_offense_for(sl, day)
    sl = sl.merge(team, on=["team_id", "season", "game_date"], how="left")
    sl = sl.rename(columns={"t_obp": "team_obp_30",
                            "t_pa_pg": "team_pa_pg_30"})
    sl["px_allowed_blend"] = (sl["p_xwobacon_allowed_400"]
                              .fillna(sl["p_xwobacon_allowed_1200"])
                              .fillna(sl["p_xwobacon_allowed_prev"]))
    p = b.predict(sl[meta["features"]],
                  num_iteration=meta["num_iteration"])
    return p, meta


def _live_survival(feats_df: pd.DataFrame, date: str,
                   games: pd.DataFrame) -> pd.DataFrame:
    """(game_pk, starter_id) -> survival curve columns s1..s45 for
    today's starters, from the serving artifact."""
    meta = json.loads((sb.MODEL_DIR / "meta.json").read_text())
    cfg = meta["tuning"]
    b = lgb.Booster(model_file=str(sb.MODEL_DIR / "model.txt"))
    season = int(pd.to_datetime(date).year)

    st = (feats_df.dropna(subset=["starter_id"])
          .drop_duplicates(["game_pk", "starter_id"])
          [["game_pk", "starter_id", "is_home", "pg_expected_bf",
            "pg_days_rest", "pg_is_starter_role", "pg_velo_l3",
            "pg_velo_decline", "pg_career_starts", "hr_pf_overall",
            "elevation_m", "temp_c", "month"]].copy())
    st["starter_id"] = st["starter_id"].astype(int)
    # the starter pitches for the OPPOSING side of the batters' rows —
    # rows carry the batting team's is_home, so the starter's team is
    # the other one, and he FACES the batting team
    gm = games.set_index("game_pk")
    st["opp_team_id"] = np.where(          # team the starter faces
        st["is_home"].astype(bool),
        st["game_pk"].map(gm["home_team_id"]),
        st["game_pk"].map(gm["away_team_id"]))
    st["team_id"] = np.where(              # the starter's own team
        st["is_home"].astype(bool),
        st["game_pk"].map(gm["away_team_id"]),
        st["game_pk"].map(gm["home_team_id"]))

    # as-of history from the current season's stored appearances
    apps = pd.read_parquet(
        config.SCHEDULE_DIR / f"season={season}" /
        "pitcher_appearances.parquet")
    gg = pd.read_parquet(
        config.SCHEDULE_DIR / f"season={season}" / "games.parquet",
        columns=["game_pk", "game_type", "official_date"])
    h = apps[apps["is_starter"]].merge(
        gg[gg["game_type"] == "R"], on="game_pk", how="inner")
    h["game_date"] = pd.to_datetime(h["official_date"])
    h = h[h["game_date"] < pd.Timestamp(date)]
    bf3 = (h.sort_values("game_date").groupby("pitcher_id")
           ["batters_faced"].apply(lambda s: s.tail(3).mean())
           .rename("bf_l3"))
    st = st.join(bf3, on="starter_id")
    tm = (h.groupby("team_id")["batters_faced"].agg(["mean", "count"]))
    lgm = float(h["batters_faced"].mean()) if len(h) else sb.LEAGUE_BF_FALLBACK
    st = st.join(tm, on="team_id")
    n = st["count"].fillna(0)
    st["team_bf_shrunk"] = ((n * st["mean"].fillna(0) + sb.SHRINK_K * lgm)
                            / (n + sb.SHRINK_K))
    day = pc.team_game_table([season])
    q = st[["opp_team_id", "game_pk"]].copy()
    q["team_id"] = st["opp_team_id"]
    q["season"] = season
    q["game_date"] = pd.Timestamp(date)
    off = pc.team_offense_for(q, day).drop_duplicates(
        ["team_id"]).set_index("team_id")
    st["opp_obp_30"] = st["opp_team_id"].map(off["t_obp"])
    st["opp_pa_pg_30"] = st["opp_team_id"].map(off["t_pa_pg"])

    st = st.reset_index(drop=True)
    if cfg["form"] == "hazard":
        S = sb.hazard_survival(b, st)
    else:
        # the serving model is saved at exactly its scaled round count —
        # predict with all trees, never truncate at the fold-1 iter
        p = b.predict(st[sb.FEATURES])
        cond = np.array(meta["bucket_cond_survival"])
        S = p @ cond
    out = st[["game_pk", "starter_id"]].copy()
    for qi in range(1, sb.MAX_Q + 1):
        out[f"s{qi}"] = S[:, qi - 1]
    return out


def compute_live(feats_df: pd.DataFrame, date: str,
                 games: pd.DataFrame) -> pd.DataFrame:
    """(batter, game_pk) + group S for today's slate. NaN rows where a
    starter is unknown (survival undefined)."""
    p, meta = _live_pa_probs(feats_df, games)
    out = feats_df[["batter", "game_pk", "starter_id",
                    "lineup_slot"]].copy()
    probs = pd.DataFrame(
        p, columns=[f"pa_p_{c}" for c in pc.CLASS_NAMES],
        index=out.index)
    pa_out = pc.emit_outputs(p, meta["class_stats"])
    pa_out.index = out.index
    out = pd.concat([out, probs,
                     pa_out[["pa_e", "pa_var", "pa_p_ge5"]]], axis=1)

    surv = _live_survival(feats_df, date, games)
    out = out.merge(surv, on=["game_pk", "starter_id"], how="left")
    M = out[[f"s{q}" for q in range(1, sb.MAX_Q + 1)]].to_numpy()
    rows = np.arange(len(out))
    slot = out["lineup_slot"].fillna(5).astype(int).to_numpy()
    have = out["s1"].notna().to_numpy()
    for j in range(1, 6):
        qpos = np.clip(slot + 9 * (j - 1), 1, sb.MAX_Q)
        v = np.where(have, M[rows, qpos - 1], np.nan)
        out[f"sx_p_pass{j}"] = v
    out["sx_starter_share"] = _starter_share(out)
    return out[["batter", "game_pk"] + GROUP_S]
