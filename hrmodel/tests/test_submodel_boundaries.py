"""Temporal-boundary audit for Phase 1 research sub-models (stuff + embed).

The research feature groups introduce sub-models with their own training
data (stuff heads, k-means shape clusters, per-season batter embeddings).
These tests make their expanding-window protocol enforced rather than
aspirational:

1. Every artifact's METADATA must show training-data max date strictly
   before the data it scores: stuff/k-means < VAL_SEASON start; each
   per-season embedding artifact < that season's first date.
2. One season's embedding is verified end-to-end by REFIT-AND-COMPARE
   from raw physics: recompute cluster assignments from the frozen
   k-means artifact, rebuild the (batter, cluster) residual matrices for
   seasons < S, re-run the SVD, and compare against the persisted
   artifact.
3. Thin/absent batters must carry zero latent vectors + the emb_thin
   flag in the slate-aligned side-tables.

All tests skip cleanly when the research artifacts have not been built.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hrmodel import config

REFIT_SEASON = 2020  # moderate prior-data size; deterministic SVD check


def _season_start(season: int) -> pd.Timestamp:
    return pd.Timestamp(config.SEASON_DATE_RANGES[season][0])


# ---------------------------------------------------------------------------
# 1. Metadata boundaries
# ---------------------------------------------------------------------------
def test_stuff_artifact_boundary():
    meta_path = config.MODELS_DIR / "research" / "stuff" / "meta.json"
    if not meta_path.exists():
        pytest.skip("stuff artifacts not built yet")
    meta = json.loads(meta_path.read_text())
    assert meta["train_end_season"] == config.TRAIN_END_SEASON
    tmax = pd.Timestamp(meta["train_max_date"])
    val_start = _season_start(config.VAL_SEASON)
    assert tmax < val_start, (
        f"stuff train max date {tmax} not before val season start {val_start}")
    # frozen scoring boundary == research train boundary
    assert tmax.year <= config.TRAIN_END_SEASON


def test_kmeans_artifact_boundary():
    meta_path = config.MODELS_DIR / "research" / "embed" / "kmeans_meta.json"
    if not meta_path.exists():
        pytest.skip("embed k-means artifact not built yet")
    meta = json.loads(meta_path.read_text())
    tmax = pd.Timestamp(meta["train_max_date"])
    assert meta["train_end_season"] == config.TRAIN_END_SEASON
    assert tmax < _season_start(config.VAL_SEASON)
    assert tmax.year <= config.TRAIN_END_SEASON


def test_embed_season_artifacts_boundary():
    from hrmodel.build.embed import EMBED_MODEL_DIR

    metas = sorted(EMBED_MODEL_DIR.glob("season=*.json"))
    if not metas:
        pytest.skip("embed per-season artifacts not built yet")
    checked = 0
    for mp in metas:
        meta = json.loads(mp.read_text())
        season = meta["season"]
        tmax = pd.Timestamp(meta["train_max_date"])
        start = _season_start(season)
        assert tmax < start, (
            f"embed season {season}: train max date {tmax} not before "
            f"season start {start}")
        assert meta["train_seasons_max"] < season
        checked += 1
    assert checked >= 8, "too few embedding artifacts audited"


def test_park_xhr_artifact_boundary():
    meta_path = config.MODELS_DIR / "research" / "park_xhr" / "meta.json"
    if not meta_path.exists():
        pytest.skip("park_xhr artifacts not built yet")
    meta = json.loads(meta_path.read_text())
    assert meta["train_end_season"] == config.TRAIN_END_SEASON
    tmax = pd.Timestamp(meta["train_max_date"])
    assert tmax < _season_start(config.VAL_SEASON), (
        f"park_xhr train max date {tmax} not before val season start")
    assert tmax.year <= config.TRAIN_END_SEASON
    assert len(meta["venues"]) >= 30


def test_park_xhr_frozen_reproduces_future_scores():
    """Stored 2023+ scores must reproduce from the frozen <=2022 model file
    — guards against an accidental refit-with-future-data ever landing in
    the scores parquet."""
    import duckdb
    import lightgbm as lgb

    from hrmodel.build.park_xhr import FEATURES, MODEL_DIR, SCORES_PATH
    from hrmodel.build.pa import pa_path

    season = config.TEST_SEASONS[0]
    if not (SCORES_PATH.exists() and (MODEL_DIR / "frozen.txt").exists()
            and pa_path(season).exists()):
        pytest.skip("park_xhr artifacts not built yet")
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    venues = meta["venues"][:5] + meta["venues"][-2:]

    con = duckdb.connect()
    phys = con.execute(
        f"""
        SELECT game_pk, at_bat_number, batter,
               launch_speed, launch_angle,
               abs(spray_angle) AS abs_spray,
               spray_angle AS spray_field,
               CAST(is_pulled AS TINYINT) AS pull_flag,
               season
        FROM read_parquet('{pa_path(season)}')
        WHERE is_bbe AND is_tracked_bbe AND launch_angle IS NOT NULL
        USING SAMPLE 20000 ROWS (reservoir, 42)
        """
    ).df()
    stored = pd.read_parquet(
        SCORES_PATH,
        columns=["game_pk", "at_bat_number", "batter", "season"]
        + [f"pv_{v}" for v in venues])
    stored = stored[stored["season"] == season].drop(columns=["season"])
    j = phys.merge(stored, on=["game_pk", "at_bat_number", "batter"],
                   how="inner")
    assert len(j) > 10000
    frozen = lgb.Booster(model_file=str(MODEL_DIR / "frozen.txt"))
    X = j[[c for c in FEATURES if c != "venue_id"]].copy()
    for v in venues:
        X["venue_id"] = np.int32(v)
        pred = frozen.predict(X[FEATURES])
        # stored as float32; 1e-5 bounds storage rounding only
        assert np.allclose(pred, j[f"pv_{v}"].to_numpy(), atol=1e-5), (
            f"stored 2023+ scores for venue {v} do not reproduce from the "
            "frozen model")


# ---------------------------------------------------------------------------
# 2. Refit-and-compare one season from raw physics
# ---------------------------------------------------------------------------
def test_embed_refit_and_compare():
    from hrmodel.build.embed import (
        CLUSTER_FEATURES,
        CLUSTERS_PATH,
        KMEANS_PATH,
        SVD_RANK,
        assign_clusters_array,
        embed_model_path,
        residual_matrices,
    )
    from hrmodel.build.stuff import PITCH_PATH

    art_path = embed_model_path(REFIT_SEASON)
    if not (art_path.exists() and CLUSTERS_PATH.exists() and PITCH_PATH.exists()):
        pytest.skip("embed artifacts not built yet")
    from sklearn.decomposition import TruncatedSVD

    art = np.load(art_path)
    km = np.load(KMEANS_PATH)

    pitches = pd.read_parquet(
        PITCH_PATH,
        columns=["game_pk", "at_bat_number", "pitch_number", "batter",
                 "season", "game_date", "is_swing", "is_whiff", "is_bbe",
                 "xhr"] + CLUSTER_FEATURES)
    prior = pitches[pitches["season"] < REFIT_SEASON].reset_index(drop=True)
    del pitches

    # (a) recompute cluster assignments from raw physics + frozen centers
    recomputed = assign_clusters_array(
        prior[CLUSTER_FEATURES].to_numpy(np.float64),
        {"means": km["means"], "stds": km["stds"], "centers": km["centers"]})
    stored = pd.read_parquet(
        CLUSTERS_PATH,
        columns=["game_pk", "at_bat_number", "pitch_number", "batter",
                 "season", "game_date", "cluster", "is_swing", "is_whiff",
                 "is_bbe", "xhr"])
    stored_prior = stored[stored["season"] < REFIT_SEASON].reset_index(drop=True)
    del stored
    key = ["game_pk", "at_bat_number", "pitch_number"]
    a = prior[key + ["batter", "game_date", "is_swing", "is_whiff",
                     "is_bbe", "xhr"]].copy()
    a["cluster"] = recomputed
    a = a.sort_values(key, kind="mergesort").reset_index(drop=True)
    b = stored_prior.sort_values(key, kind="mergesort").reset_index(drop=True)
    assert len(a) == len(b)
    match = (a["cluster"].to_numpy() == b["cluster"].to_numpy())
    assert match.mean() > 0.9999, (
        f"cluster assignments not reproducible: {1 - match.mean():.2%} differ")

    # (b) rebuild the residual matrices from the recomputed assignments
    mats = residual_matrices(a)
    assert np.array_equal(mats["batters"], art["batters"])
    assert np.allclose(mats["W"], art["W"], atol=1e-10)
    # X sums float32 xhr values, so row order changes the accumulation:
    # measured order-only effect 1.1e-8 on a 0.137-scale matrix (identical
    # order reproduces the artifact to 0.0). 1e-6 bounds float noise while
    # staying ~5 orders of magnitude below signal.
    assert np.allclose(mats["X"], art["X"], atol=1e-6)
    assert np.allclose(mats["n_swings"], art["n_swings"])

    # (c) re-run the SVD; compare rank-16 reconstructions (sign/rotation
    # invariant) and explained energy
    for M, U_s, V_s in ((mats["W"], art["UW"], art["VW"]),
                        (mats["X"], art["UX"], art["VX"])):
        svd = TruncatedSVD(n_components=SVD_RANK,
                           random_state=config.RANDOM_SEED)
        U2 = svd.fit_transform(M)
        V2 = svd.components_.T
        recon_stored = U_s @ V_s.T
        recon_refit = U2 @ V2.T
        denom = max(float(np.linalg.norm(M)), 1e-12)
        assert np.linalg.norm(recon_stored - recon_refit) / denom < 1e-6, (
            "stored SVD factors do not match refit factors")

    # (d) boundary on the raw data actually used
    assert a["game_date"].max() < _season_start(REFIT_SEASON).date()


# ---------------------------------------------------------------------------
# 3. Thin batters carry zero vectors + flag in the side-tables
# ---------------------------------------------------------------------------
def test_thin_batters_zeroed():
    from hrmodel.build.embed import SVD_RANK, embed_feats_path

    p = embed_feats_path(REFIT_SEASON)
    if not p.exists():
        pytest.skip("embed side-tables not built yet")
    df = pd.read_parquet(p)
    lat_cols = [f"emb_w_{j}" for j in range(SVD_RANK)] + \
               [f"emb_x_{j}" for j in range(SVD_RANK)]
    thin = df[df["emb_thin"] == 1]
    assert len(thin) > 0
    assert (thin[lat_cols].to_numpy() == 0).all(), (
        "thin batters must have zero latent vectors")
    fat = df[df["emb_thin"] == 0]
    assert (fat[lat_cols].abs().sum(axis=1) > 0).mean() > 0.99
