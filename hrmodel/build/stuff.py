"""Group A research features: physics-only per-pitch "stuff" model.

Two LightGBM heads score every pitch from release physics ONLY — no
location, no count, no outcome enters the feature set:

- ``stuff_whiff``: P(whiff | swing), binary head fit on swings.
- ``stuff_xhr``: expected xHR per batted ball (the existing xHR sub-model's
  cross-fit scores are the contact target), cross-entropy head fit on BBE.

Features (11): release_speed, release_spin_rate, pfx_x (hand-mirrored),
pfx_z, release_extension, release_pos_x (hand-mirrored), release_pos_z,
spin_axis (hand-mirrored), plus differentials vs the pitcher's OWN prior
fastball centroid (velo gap, pfx_x gap, pfx_z gap). Hand-mirroring puts
LHP and RHP in one physics space (x -> -x, axis -> 360 - axis for LHP).
The fastball centroid is an expanding mean over the pitcher's PREVIOUS
games only (FF/FA/SI/FT), so no same-game information enters the
differentials. spin_axis is entirely null in 2015 (Statcast added it in
2016); LightGBM handles the NaNs natively.

Temporal protocol (documented, tested in test_submodel_boundaries.py)
--------------------------------------------------------------------
Pitches in seasons <= TRAIN_END_SEASON (2022) are scored by 5-fold
cross-fit (fold assignment over ALL <=2022 pitches; each fold's model is
fit on the OTHER folds' swings/BBE), so no pitch is scored by a model
that saw its own outcome. Pitches in 2023+ are scored by the FROZEN
model trained on all <=2022 data. Era-drift caveat: the post-2022
stuff -> outcome mapping (e.g. sweeper proliferation, ball changes) is
scored by a 2022-frozen mapping; scores remain a valid pitch-quality
index but their league level can drift — the downstream as-of features
shrink toward the trailing-365d league mean, which absorbs level drift.

Feature aggregation (existing as-of engine, strictly before first pitch)
-----------------------------------------------------------------------
- Pitcher usage-weighted mean stuff (a plain mean over the last N
  pitches IS usage-weighted), overall + per 3-way pitch class, at
  100/400/1200-BF windows implemented as 390/1560/4680-PITCH count
  windows (league ~3.9 pitches per BF; the engine counts stream rows and
  the stream is per-pitch). Columns ``st_*_{100bf,400bf,1200bf}``.
- Stuff trend: mean over last 3 starts minus mean over last 30 days.
- Batter side: as-of mean stuff FACED over the last 750/3000 pitches
  seen (opponent-quality context), ``bst_*``.

Outputs
-------
- ``data/interim/research/stuff_scores.parquet``: per-pitch scores.
- ``data/models/research/stuff/``: frozen + fold models, ``meta.json``
  recording the training-data max date (leakage-audited).
- ``data/features/research/stuff/season=YYYY.parquet``: slate-aligned
  side-table keyed (batter, game_pk).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import roc_auc_score

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.asof import StatDef, asof_day_window, asof_window_features
from hrmodel.build.pa import pa_path
from hrmodel.build.slate import slate_path

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

INTERIM_RESEARCH = config.INTERIM_DIR / "research"
PITCH_PATH = INTERIM_RESEARCH / "stuff_pitches.parquet"
SCORES_PATH = INTERIM_RESEARCH / "stuff_scores.parquet"
MODEL_DIR = config.MODELS_DIR / "research" / "stuff"
FEATS_DIR = config.FEATURES_DIR / "research" / "stuff"

PHYS_FEATURES = [
    "release_speed", "release_spin_rate", "pfx_x_m", "pfx_z",
    "release_extension", "release_pos_x_m", "release_pos_z", "spin_axis_m",
    "fb_velo_gap", "fb_pfx_x_gap", "fb_pfx_z_gap",
]

PARAMS = dict(
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=500,
    feature_fraction=1.0,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbosity=-1,
    seed=config.RANDOM_SEED,
)
MAX_ROUNDS = 1500
EARLY_STOP = 60
N_FOLDS = 5

FASTBALL_TYPES = ("FF", "FA", "SI", "FT")
# BF-window equivalents in pitches (league ~3.9 pitches/BF)
PITCH_WINDOWS = (390, 1560, 4680)
BF_NAMES = {390: "100bf", 1560: "400bf", 4680: "1200bf"}
BATTER_WINDOWS = (750, 3000)
STUFF_K = 200.0        # pitches of shrinkage toward trailing league mean
KEY_COLS = ["batter", "game_pk"]


CLS_ID = {name: i for i, name in enumerate(pdy.CLASS3)}  # fast=0, break=1, off=2


def _class3_id_case() -> str:
    return "CASE " + " ".join(
        f"WHEN pitch_type IN ({', '.join(repr(t) for t in types)}) THEN {CLS_ID[name]}"
        for name, types in pdy.CLASS3.items()
    ) + " ELSE NULL END"


# ---------------------------------------------------------------------------
# 1. Pitch physics table (pure DuckDB — the 8.9M-row frame is never
#    materialized in pandas; a first OOM-killed attempt did exactly that)
# ---------------------------------------------------------------------------
def build_pitch_table(force: bool = False,
                      columns: list[str] | None = None) -> pd.DataFrame:
    if not PITCH_PATH.exists() or force:
        _build_pitch_parquet()
    return pd.read_parquet(PITCH_PATH, columns=columns)


def _duck() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute(f"SET temp_directory='{config.DATA_DIR / 'duckdb_tmp'}'")
    return con


def _build_pitch_parquet() -> None:
    seasons = [s for s in range(config.FIRST_SEASON, config.current_season() + 1)
               if pa_path(s).exists()]
    globs = [str(config.STATCAST_DIR / f"season={s}" / "date=*.parquet")
             for s in seasons]
    from hrmodel.build.zonefit import SWING_DESCRIPTIONS

    fb = ", ".join(repr(t) for t in FASTBALL_TYPES)
    swings = ", ".join(repr(d) for d in SWING_DESCRIPTIONS)
    xhr_path = config.INTERIM_DIR / "xhr" / "bbe_scores.parquet"
    PITCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = _duck()
    # pass 1: per (pitcher, game) fastball sums -> strictly-prior expanding
    # centroid via window functions (same math as the original pandas pass)
    con.execute(f"""
        CREATE TEMP TABLE fb_prior AS
        WITH fbg AS (
            SELECT pitcher, game_pk, MIN(CAST(game_date AS DATE)) AS gd,
                   SUM(release_speed) AS v_sum, COUNT(release_speed) AS v_n,
                   SUM(CASE WHEN p_throws = 'L' THEN -pfx_x ELSE pfx_x END)
                       AS px_sum,
                   COUNT(pfx_x) AS px_n,
                   SUM(pfx_z) AS pz_sum, COUNT(pfx_z) AS pz_n
            FROM read_parquet({globs}, union_by_name=true)
            WHERE game_type IN ('R','F','D','L','W') AND pitch_type IN ({fb})
            GROUP BY pitcher, game_pk
        )
        SELECT pitcher, game_pk,
               (SUM(v_sum) OVER w - v_sum)
                   / NULLIF(SUM(v_n) OVER w - v_n, 0) AS prior_fb_velo,
               (SUM(px_sum) OVER w - px_sum)
                   / NULLIF(SUM(px_n) OVER w - px_n, 0) AS prior_fb_pfx_x,
               (SUM(pz_sum) OVER w - pz_sum)
                   / NULLIF(SUM(pz_n) OVER w - pz_n, 0) AS prior_fb_pfx_z
        FROM fbg
        WINDOW w AS (PARTITION BY pitcher ORDER BY gd, game_pk
                     ROWS UNBOUNDED PRECEDING)
    """)
    # pass 2: full per-pitch physics + gaps, straight to parquet
    con.execute(f"""
        COPY (
        SELECT p.game_pk, p.at_bat_number::SMALLINT AS at_bat_number,
               p.pitch_number::SMALLINT AS pitch_number,
               p.pitcher, p.batter, p.season::SMALLINT AS season,
               CAST(p.game_date AS DATE) AS game_date,
               ({_class3_id_case()})::TINYINT AS cls_id,
               (p.pitch_type IN ({fb})) AS is_fastball,
               (p.description IN ({swings})) AS is_swing,
               (p.description IN ('swinging_strike','swinging_strike_blocked'))
                   AS is_whiff,
               (p.description = 'hit_into_play') AS is_bbe,
               (CASE WHEN p.description = 'hit_into_play'
                     THEN x.xhr END)::FLOAT AS xhr,
               p.release_speed::FLOAT AS release_speed,
               p.release_spin_rate::FLOAT AS release_spin_rate,
               (CASE WHEN p.p_throws = 'L' THEN -p.pfx_x ELSE p.pfx_x END)::FLOAT
                   AS pfx_x_m,
               p.pfx_z::FLOAT AS pfx_z,
               p.release_extension::FLOAT AS release_extension,
               (CASE WHEN p.p_throws = 'L' THEN -p.release_pos_x
                     ELSE p.release_pos_x END)::FLOAT AS release_pos_x_m,
               p.release_pos_z::FLOAT AS release_pos_z,
               (CASE WHEN p.p_throws = 'L' THEN fmod(360 - p.spin_axis, 360)
                     ELSE p.spin_axis END)::FLOAT AS spin_axis_m,
               (p.release_speed - f.prior_fb_velo)::FLOAT AS fb_velo_gap,
               ((CASE WHEN p.p_throws = 'L' THEN -p.pfx_x ELSE p.pfx_x END)
                   - f.prior_fb_pfx_x)::FLOAT AS fb_pfx_x_gap,
               (p.pfx_z - f.prior_fb_pfx_z)::FLOAT AS fb_pfx_z_gap
        FROM read_parquet({globs}, union_by_name=true) p
        -- plain equi-join (a filter inside this ON clause degenerates to a
        -- nested-loop join: 2440s/season vs 0.2s); the CASE above keeps xhr
        -- only on the contact pitch
        LEFT JOIN (SELECT game_pk, at_bat_number, xhr
                   FROM read_parquet('{xhr_path}')) x
          ON p.game_pk = x.game_pk AND p.at_bat_number = x.at_bat_number
        LEFT JOIN fb_prior f
          ON p.pitcher = f.pitcher AND p.game_pk = f.game_pk
        WHERE p.game_type IN ('R','F','D','L','W')
          AND ({_class3_id_case()}) IS NOT NULL
        ) TO '{PITCH_PATH}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{PITCH_PATH}')").fetchone()[0]
    con.close()
    log.info("stuff pitch table: %d pitches -> %s", n, PITCH_PATH)


# ---------------------------------------------------------------------------
# 2. Fit + score
# ---------------------------------------------------------------------------
def _fit_head(X: pd.DataFrame, label: np.ndarray, objective: str,
              val_frac: float = 0.1) -> lgb.Booster:
    """One head with an internal random validation split for early stopping."""
    rng = np.random.RandomState(config.RANDOM_SEED)
    val_mask = rng.rand(len(X)) < val_frac
    dtr = lgb.Dataset(X[~val_mask], label=label[~val_mask])
    dva = lgb.Dataset(X[val_mask], label=label[val_mask], reference=dtr)
    return lgb.train({**PARAMS, "objective": objective, "metric": objective},
                     dtr, MAX_ROUNDS, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def fit_and_score(force: bool = False) -> pd.DataFrame:
    if SCORES_PATH.exists() and not force:
        return pd.read_parquet(SCORES_PATH)
    meta_df = build_pitch_table(columns=[
        "game_pk", "at_bat_number", "pitch_number", "pitcher", "batter",
        "season", "game_date", "cls_id", "is_swing", "is_whiff", "is_bbe",
        "xhr"])
    X = build_pitch_table(columns=PHYS_FEATURES)  # float32, ~400MB
    n = len(meta_df)
    train_mask = (meta_df["season"] <= config.TRAIN_END_SEASON).to_numpy()
    train_max_date = str(meta_df.loc[train_mask, "game_date"].max())
    log.info("stuff: %d pitches total, %d in train (<=%d), train max date %s",
             n, int(train_mask.sum()), config.TRAIN_END_SEASON, train_max_date)

    rng = np.random.RandomState(config.RANDOM_SEED)
    fold = np.full(n, -1, dtype=np.int8)
    fold[train_mask] = rng.randint(0, N_FOLDS, size=int(train_mask.sum()))

    heads = {
        "whiff": dict(mask=meta_df["is_swing"].to_numpy(),
                      y=meta_df["is_whiff"].to_numpy(float),
                      objective="binary"),
        "xhr": dict(mask=(meta_df["is_bbe"] & meta_df["xhr"].notna()).to_numpy(),
                    y=meta_df["xhr"].fillna(0.0).to_numpy(float),
                    objective="cross_entropy"),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict = {"train_end_season": config.TRAIN_END_SEASON,
                  "train_max_date": train_max_date,
                  "features": PHYS_FEATURES, "n_folds": N_FOLDS,
                  "params": PARAMS, "heads": {}}
    for name, h in heads.items():
        out = np.full(n, np.nan)
        # cross-fit within <=2022
        for f in range(N_FOLDS):
            fit_rows = np.flatnonzero(train_mask & (fold != f) & h["mask"])
            m = _fit_head(X.iloc[fit_rows], h["y"][fit_rows], h["objective"])
            pred_rows = np.flatnonzero(fold == f)
            out[pred_rows] = m.predict(X.iloc[pred_rows],
                                       num_iteration=m.best_iteration)
            m.save_model(str(MODEL_DIR / f"{name}_fold{f}.txt"),
                         num_iteration=m.best_iteration)
            log.info("stuff %s fold %d/%d: best_iter %d", name, f + 1, N_FOLDS,
                     m.best_iteration)
        # frozen <=2022 model scores 2023+
        fit_rows = np.flatnonzero(train_mask & h["mask"])
        mf = _fit_head(X.iloc[fit_rows], h["y"][fit_rows], h["objective"])
        future = np.flatnonzero(~train_mask)
        for lo in range(0, len(future), 2_000_000):
            idx = future[lo:lo + 2_000_000]
            out[idx] = mf.predict(X.iloc[idx], num_iteration=mf.best_iteration)
        mf.save_model(str(MODEL_DIR / f"{name}_frozen.txt"),
                      num_iteration=mf.best_iteration)
        meta_df[f"stuff_{name}"] = out.astype("float32")
        # diagnostics: in-train OOF quality + val-season (2023) quality
        oof = train_mask & h["mask"]
        val = (meta_df["season"] == config.VAL_SEASON).to_numpy() & h["mask"]
        diag = {"frozen_best_iter": mf.best_iteration}
        if name == "whiff":
            diag["oof_auc"] = float(roc_auc_score(h["y"][oof], out[oof]))
            diag["val2023_auc"] = float(roc_auc_score(h["y"][val], out[val]))
        else:
            diag["oof_corr"] = float(np.corrcoef(h["y"][oof], out[oof])[0, 1])
            diag["val2023_corr"] = float(np.corrcoef(h["y"][val], out[val])[0, 1])
        meta["heads"][name] = diag
        log.info("stuff %s: %s", name, diag)

    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    del X
    keep = ["game_pk", "at_bat_number", "pitch_number", "pitcher", "batter",
            "season", "game_date", "cls_id", "is_swing", "is_bbe",
            "stuff_whiff", "stuff_xhr"]
    scores = meta_df[keep]
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(SCORES_PATH, index=False)
    return scores


# ---------------------------------------------------------------------------
# 3. As-of feature aggregation
# ---------------------------------------------------------------------------
STUFF_STATS = [
    StatDef("stuff_whiff", "sw_v", "one", STUFF_K),
    StatDef("stuff_xhr", "sx_v", "one", STUFF_K),
]


def _pitch_stream(scores: pd.DataFrame) -> pd.DataFrame:
    """Per-pitch event stream with leak-adjusted game timestamps."""
    games = pdy.game_index()[["game_pk", "ts"]]
    ev = scores.merge(games, on="game_pk", how="inner")
    amd = pdy.game_actual_max_date()
    ev = ev.merge(amd, on="game_pk", how="left")
    ev = pdy.adjust_event_ts(ev, ev["actual_date"].fillna(ev["ts"].dt.date))
    ev = ev.drop(columns=["actual_date"])
    ev["seq"] = (ev["at_bat_number"].astype(np.int32) * 32
                 + ev["pitch_number"].astype(np.int32))
    ev["one"] = 1.0
    ev["sw_v"] = ev["stuff_whiff"].astype(np.float64)
    ev["sx_v"] = ev["stuff_xhr"].astype(np.float64)
    return ev[["game_pk", "pitcher", "batter", "ts", "seq", "cls_id", "one",
               "sw_v", "sx_v"]]


def _rename_bf(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        for w, name in BF_NAMES.items():
            suf = f"_{w}"
            if c.endswith(suf + "_n"):
                ren[c] = c[: -len(suf + "_n")] + f"_{name}_n"
            elif c.endswith(suf):
                ren[c] = c[: -len(suf)] + f"_{name}"
    return df.rename(columns=ren)


def pitcher_stuff_features(queries: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """st_* block for queries [pitcher, ts]: overall + per-class windows,
    plus last-3-starts-vs-30-day trend."""
    pev = ev.rename(columns={"pitcher": "ent"})
    q = queries.rename(columns={"pitcher": "ent"})
    blocks = [
        _rename_bf(asof_window_features(pev, q, "ent", STUFF_STATS,
                                        PITCH_WINDOWS, "st_", seq_col="seq"))
    ]
    for cls in pdy.CLASS3:
        sub = pev[pev["cls_id"] == CLS_ID[cls]]
        blk = asof_window_features(sub, q, "ent", STUFF_STATS, PITCH_WINDOWS,
                                   f"st_{cls}_", seq_col="seq")
        blocks.append(_rename_bf(blk))

    # trend: per-game stream; last 3 STARTS mean minus last 30 days mean
    pg = (ev.groupby(["pitcher", "game_pk"], sort=False)
          .agg(ts=("ts", "first"), sw_v=("sw_v", "sum"), sx_v=("sx_v", "sum"),
               one=("one", "sum")).reset_index())
    pge = pdy.pitcher_game_events()[["pitcher", "game_pk", "is_start"]]
    pg = pg.merge(pge, on=["pitcher", "game_pk"], how="left")
    pg["is_start"] = pg["is_start"].fillna(0.0)
    pg = pg.rename(columns={"pitcher": "ent"})
    starts = pg[pg["is_start"] > 0]
    l3 = asof_window_features(starts, q, "ent", STUFF_STATS, (3,), "st_l3g_",
                              seq_col=None)
    d30 = asof_day_window(pg, q, "ent", ["sw_v", "sx_v", "one"], 30, "st_")
    trend = pd.DataFrame(index=queries.index)
    n30 = d30["st_one_30d"].replace(0, np.nan)
    for stat, vcol in (("stuff_whiff", "sw_v"), ("stuff_xhr", "sx_v")):
        m30 = d30[f"st_{vcol}_30d"] / n30
        trend[f"st_trend_{stat}"] = l3[f"st_l3g_{stat}_3"].to_numpy() - m30.to_numpy()
    out = pd.concat(blocks + [trend], axis=1)
    out.index = queries.index
    return out


BATTER_FACED_STATS = [
    StatDef("stuff_whiff_faced", "sw_v", "one", STUFF_K),
    StatDef("stuff_xhr_faced", "sx_v", "one", STUFF_K),
]


def batter_stuff_faced(queries: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    bev = ev.rename(columns={"batter": "ent"})
    q = queries.rename(columns={"batter": "ent"})
    out = asof_window_features(bev, q, "ent", BATTER_FACED_STATS,
                               BATTER_WINDOWS, "bst_", seq_col="seq")
    out.index = queries.index
    return out


# ---------------------------------------------------------------------------
# 4. Slate-aligned side-tables
# ---------------------------------------------------------------------------
def stuff_feats_path(season: int) -> Path:
    return FEATS_DIR / f"season={season}.parquet"


def build_season(season: int, ev: pd.DataFrame, force: bool = False) -> Path | None:
    out = stuff_feats_path(season)
    if out.exists() and not force:
        return out
    sp = slate_path(season)
    if not sp.exists():
        return None
    slate = pd.read_parquet(sp)[["batter", "game_pk", "ts", "starter_id"]]
    slate["ts"] = pd.to_datetime(slate["ts"], utc=True)

    bq = slate[["batter", "ts"]].copy()
    b_block = batter_stuff_faced(bq, ev)

    sq = (slate.dropna(subset=["starter_id"])
          [["starter_id", "game_pk", "ts"]]
          .drop_duplicates(["starter_id", "game_pk"])
          .rename(columns={"starter_id": "pitcher"}))
    sq["pitcher"] = sq["pitcher"].astype("int64")
    p_block = pitcher_stuff_features(sq[["pitcher", "ts"]], ev)
    p_tbl = pd.concat([sq[["pitcher", "game_pk"]].reset_index(drop=True),
                       p_block.reset_index(drop=True)], axis=1)
    key = slate[["starter_id", "game_pk"]].copy()
    key.columns = ["pitcher", "game_pk"]
    p_joined = key.merge(p_tbl, on=["pitcher", "game_pk"], how="left").drop(
        columns=["pitcher", "game_pk"])
    p_joined.index = slate.index

    df = pd.concat([slate[KEY_COLS].reset_index(drop=True),
                    b_block.reset_index(drop=True),
                    p_joined.reset_index(drop=True)], axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("stuff feats season %s: %d rows x %d cols", season, len(df),
             len(df.columns) - 2)
    return out


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
        if slate_path(s).exists()
    ]
    scores = fit_and_score()
    ev = _pitch_stream(scores)
    del scores
    for season in seasons:
        build_season(season, ev, force=force)


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         force: bool = typer.Option(False, "--force"),
         refit: bool = typer.Option(False, "--refit")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if refit:
        fit_and_score(force=True)
    build(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
