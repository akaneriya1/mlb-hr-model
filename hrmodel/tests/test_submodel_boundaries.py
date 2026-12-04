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
    from hrmodel.research.embed import EMBED_MODEL_DIR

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

    from hrmodel.research.park_xhr import FEATURES, MODEL_DIR, SCORES_PATH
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
    from hrmodel.research.embed import (
        CLUSTER_FEATURES,
        CLUSTERS_PATH,
        KMEANS_PATH,
        SVD_RANK,
        assign_clusters_array,
        embed_model_path,
        residual_matrices,
    )
    from hrmodel.research.stuff import PITCH_PATH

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
    from hrmodel.research.embed import SVD_RANK, embed_feats_path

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


# ---------------------------------------------------------------------------
# 4. Phase 4 side-tables: transactions/drag/wave-2/AAA temporal boundaries
# ---------------------------------------------------------------------------
def _slate_with_track(track: int, season: int) -> pd.DataFrame | None:
    from hrmodel.build.phase4_track1 import track1_path
    from hrmodel.build.phase4_track2 import track2_path
    from hrmodel.build.slate import slate_path

    p = (track1_path if track == 1 else track2_path)(season)
    if not (p.exists() and slate_path(season).exists()):
        return None
    sl = pd.read_parquet(slate_path(season),
                         columns=["batter", "game_pk", "ts",
                                  "official_date", "season"])
    return sl.merge(pd.read_parquet(p), on=["batter", "game_pk"],
                    validate="one_to_one")


def test_phase4_transactions_asof_brute_force():
    """t_days_since_callup must equal the capped day gap to the latest
    recall/select transaction with date <= official_date — recomputed
    independently per sampled row from the raw transactions parquet."""
    from hrmodel.build.phase4_track1 import CALLUP_CAP
    from hrmodel.ingest.transactions import TRANSACTIONS_DIR, load_all

    df = _slate_with_track(1, 2023)
    if df is None or not TRANSACTIONS_DIR.exists():
        pytest.skip("phase4 track1 side-tables not built yet")
    tx = load_all()
    tx = tx[tx["move"].isin(["recall", "select"])]
    tx["date"] = pd.to_datetime(tx["date"])
    rng = np.random.default_rng(42)
    sample = df.sample(250, random_state=42)
    n_val = 0
    for _, row in sample.iterrows():
        gdate = pd.Timestamp(row["official_date"])
        mine = tx[(tx["player_id"] == row["batter"]) & (tx["date"] <= gdate)]
        if len(mine) == 0:
            assert np.isnan(row["t_days_since_callup"]), (
                f"batter {row['batter']} {gdate.date()}: no transaction on "
                "record but feature is not NaN")
            continue
        expect = min((gdate - mine["date"].max()).days, CALLUP_CAP)
        assert row["t_days_since_callup"] == expect, (
            f"batter {row['batter']} {gdate.date()}: stored "
            f"{row['t_days_since_callup']} != recomputed {expect}")
        n_val += 1
    assert n_val > 100, "too few rows with call-up history verified"


def test_phase4_drag_asof_brute_force():
    """p2t_drag_cd must equal the mean of the league daily drag
    coefficient over THIS season's dates STRICTLY BEFORE the game date
    (previous season's full mean on opening days)."""
    from hrmodel.build.phase4_track1 import DRAG_PATH

    df = _slate_with_track(1, 2023)
    if df is None or not DRAG_PATH.exists():
        pytest.skip("phase4 track1 side-tables not built yet")
    d = pd.read_parquet(DRAG_PATH)
    d["_date"] = pd.to_datetime(d["game_date"])
    sample = df.sample(60, random_state=7)
    for _, row in sample.iterrows():
        gdate = pd.Timestamp(row["official_date"])
        prior = d[(d["year"] == row["season"]) & (d["_date"] < gdate)]
        if len(prior) == 0:
            expect = d[d["year"] == row["season"] - 1]["mean_cd"].mean()
        else:
            expect = prior["mean_cd"].mean()
        assert abs(row["p2t_drag_cd"] - expect) < 1e-9


def test_phase4_arm_angle_epoch():
    """Raw statcast has no arm_angle before 2020 — pre-2020 side-tables
    must be all-NaN for the arm-angle feature, and it must be well
    populated once the field exists."""
    for season, lo, hi in ((2016, 0.0, 0.0), (2019, 0.0, 0.0),
                           (2022, 0.9, 1.0), (2023, 0.9, 1.0)):
        df = _slate_with_track(1, season)
        if df is None:
            pytest.skip("phase4 track1 side-tables not built yet")
        cov = df["p2t_starter_arm_angle"].notna().mean()
        assert lo <= cov <= hi, (
            f"season {season}: arm-angle coverage {cov:.3f} outside "
            f"[{lo}, {hi}]")


def test_phase4_w2_wave2_boundary():
    """Wave-2 swing fields begin 2024-04-02: every W2 column must be
    all-NaN for slate seasons <= 2023 and NaN on 2024 rows dated before
    any tracked swing could exist."""
    from hrmodel.build.phase4_track2 import W2_COLS

    df23 = _slate_with_track(2, 2023)
    df24 = _slate_with_track(2, 2024)
    if df23 is None or df24 is None:
        pytest.skip("phase4 track2 side-tables not built yet")
    assert df23[list(W2_COLS)].isna().all().all(), (
        "W2 values exist in 2023 — before wave-2 tracking began")
    early = df24[df24["official_date"] <= "2024-04-02"]
    val_cols = [c for c in W2_COLS if not c.endswith("_n")]
    assert early[val_cols].isna().all().all(), (
        "W2 values exist on/before 2024-04-02")


def test_phase4_w2_asof_brute_force():
    """w2_attack_angle_100 recomputed independently (pandas, raw pitch
    files) for sampled rows: last 100 tracked swings strictly before the
    row's first pitch, shrunk with k=100 toward the trailing-365d league
    mean over (date-365, date-1]."""
    from hrmodel.build.phase4_track2 import _swing_stream

    df = _slate_with_track(2, 2025)
    if df is None:
        pytest.skip("phase4 track2 side-tables not built yet")
    sw = _swing_stream()
    sw = sw.sort_values(["ts", "seq"], kind="mergesort")
    sw["_date"] = sw["ts"].dt.normalize()
    daily = sw.groupby("_date")["aa_v"].agg(["sum", "count"])
    sample = df[df["w2_attack_angle_100"].notna()].sample(
        20, random_state=42)
    for _, row in sample.iterrows():
        ts = pd.Timestamp(row["ts"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        mine = sw[(sw["batter"] == row["batter"]) & (sw["ts"] < ts)]
        last = mine.tail(100)
        day = ts.normalize()
        win = daily[(daily.index >= day - pd.Timedelta(days=365))
                    & (daily.index <= day - pd.Timedelta(days=1))]
        lg = win["sum"].sum() / win["count"].sum()
        expect = (last["aa_v"].sum() + 100.0 * lg) / (len(last) + 100.0)
        assert abs(row["w2_attack_angle_100"] - expect) < 1e-9, (
            f"batter {row['batter']} {ts}: stored "
            f"{row['w2_attack_angle_100']:.6f} != brute {expect:.6f}")


def test_phase4_a3_gate_and_visibility():
    """A3 columns must be NaN wherever the thin-history gate is closed
    (a3_weight == 0), all-NaN for seasons before AAA data exists, and a
    sampled row's a3_hr_bbe_400 must reproduce from raw AAA files with
    each AAA game visible only from game_date + 36h."""
    from hrmodel.build.phase4_track2 import (
        A3_COLS,
        AAA_DIR,
        _aaa_bbe_stream,
    )

    df22 = _slate_with_track(2, 2022)
    df26 = _slate_with_track(2, 2026)
    if (df22 is None or df26 is None
            or df26["a3_hr_bbe_400"].notna().sum() == 0):
        pytest.skip("phase4 track2 A3 side-tables not built yet")
    assert df22[list(A3_COLS)].isna().all().all(), (
        "A3 values exist in 2022 — before AAA statcast begins")
    stat_cols = [c for c in A3_COLS
                 if c not in ("a3_weight", "a3_mlb_bbe_n", "a3_aaa_bbe_n")]
    closed = df26[df26["a3_weight"] == 0]
    assert len(closed) > 1000
    assert closed[stat_cols].isna().all().all(), (
        "A3 stat values leak outside the <200-MLB-BBE gate")

    aaa = _aaa_bbe_stream().sort_values(["ts", "seq"], kind="mergesort")
    aaa["_date"] = aaa["ts"].dt.normalize()
    daily = aaa.groupby("_date")["is_hr"].agg(["sum", "count"])
    sample = df26[df26["a3_hr_bbe_400"].notna()].sample(15, random_state=3)
    for _, row in sample.iterrows():
        ts = pd.Timestamp(row["ts"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        mine = aaa[(aaa["batter"] == row["batter"]) & (aaa["ts"] < ts)]
        last = mine.tail(400)
        day = ts.normalize()
        win = daily[(daily.index >= day - pd.Timedelta(days=365))
                    & (daily.index <= day - pd.Timedelta(days=1))]
        lg = win["sum"].sum() / win["count"].sum()
        expect = (last["is_hr"].sum() + 60.0 * lg) / (len(last) + 60.0)
        assert abs(row["a3_hr_bbe_400"] - expect) < 1e-9, (
            f"batter {row['batter']} {ts}: stored "
            f"{row['a3_hr_bbe_400']:.6f} != brute {expect:.6f}")


# ---------------------------------------------------------------------------
# Phase 5C sub-models: PA-count distribution + starter survival
# ---------------------------------------------------------------------------
def _check_5c_side_metas(side_dir, first_test_year, first_season):
    metas = sorted(side_dir.glob("season=*.json"))
    if not metas:
        pytest.skip(f"{side_dir.name} side tables not built yet")
    early = set(range(first_season, first_test_year))
    for mp in metas:
        meta = json.loads(mp.read_text())
        season = meta["season"]
        tmax = pd.Timestamp(meta["train_max_date"])
        if meta["mode"] == "forward":
            assert season >= first_test_year
            assert tmax < _season_start(season), (
                f"{side_dir.name} season {season}: forward train max "
                f"{tmax} not before season start")
            assert max(meta["train_seasons"]) < season
        else:
            assert meta["mode"] == "oof"
            assert season in early
            assert season not in meta["train_seasons"], (
                f"{side_dir.name} season {season}: OOF window contains "
                "the scored season")
            assert set(meta["train_seasons"]) <= early - {season}


def test_pa_count_side_table_boundaries():
    from hrmodel.research.pa_count import (FIRST_SEASON, FIRST_TEST_YEAR,
                                        SIDE_DIR)
    _check_5c_side_metas(SIDE_DIR, FIRST_TEST_YEAR, FIRST_SEASON)


def test_starter_bf_side_table_boundaries():
    from hrmodel.research.starter_bf import (FIRST_SEASON, FIRST_TEST_YEAR,
                                          SIDE_DIR)
    _check_5c_side_metas(SIDE_DIR, FIRST_TEST_YEAR, FIRST_SEASON)


def _check_5c_serving_meta(model_dir):
    meta_path = model_dir / "meta.json"
    if not meta_path.exists():
        pytest.skip(f"{model_dir.name} serving model not built yet")
    meta = json.loads(meta_path.read_text())
    tmax = pd.Timestamp(meta["train_max_date"])
    assert tmax < _season_start(meta["train_end_season"] + 1), (
        f"{model_dir.name}: serving train max {tmax} reaches into the "
        "season it scores")


def test_pa_count_serving_boundary():
    from hrmodel.research.pa_count import MODEL_DIR
    _check_5c_serving_meta(MODEL_DIR)


def test_starter_bf_serving_boundary():
    from hrmodel.research.starter_bf import MODEL_DIR
    _check_5c_serving_meta(MODEL_DIR)


def test_pa_count_refit_2019():
    """Refit-and-compare (deterministic training params): rebuild the
    season-2019 forward artifact from the recorded window and demand
    the stored class probabilities exactly."""
    from hrmodel.research import pa_count as pc

    side = pc.SIDE_DIR / "season=2019.parquet"
    meta_p = pc.SIDE_DIR / "season=2019.json"
    if not side.exists() or not meta_p.exists():
        pytest.skip("pa_count side tables not built yet")
    meta = json.loads(meta_p.read_text())
    assert meta["mode"] == "forward"
    df = pc.build_frame(list(range(pc.FIRST_SEASON, 2020)))
    tr = df[df["season"] < 2019]
    te = df[df["season"] == 2019]
    assert str(tr["official_date"].max()) == meta["train_max_date"]
    b = pc._fit(tr, meta["config"])
    p = b.predict(te[pc.FEATURES], num_iteration=meta["num_iteration"])
    stored = pd.read_parquet(side)
    j = te[["batter", "game_pk"]].reset_index(drop=True).join(
        pd.DataFrame(p, columns=[f"pa_p_{c}" for c in pc.CLASS_NAMES])
    ).merge(stored, on=["batter", "game_pk"],
            suffixes=("_refit", "_stored"))
    assert len(j) == len(te)
    for c in pc.CLASS_NAMES:
        d = (j[f"pa_p_{c}_refit"] - j[f"pa_p_{c}_stored"]).abs().max()
        assert d < 1e-9, f"pa_count refit mismatch class {c}: {d}"


def test_starter_bf_refit_2019():
    """Refit-and-compare for the survival model's season-2019 forward
    artifact: bucket probabilities on the starts table must reproduce
    exactly under the recorded config."""
    from hrmodel.research import starter_bf as sb

    side = sb.SIDE_DIR / "season=2019_starts.parquet"
    meta_p = sb.SIDE_DIR / "season=2019.json"
    if not side.exists() or not meta_p.exists():
        pytest.skip("starter_bf side tables not built yet")
    meta = json.loads(meta_p.read_text())
    assert meta["mode"] == "forward"
    full = json.loads((sb.MODEL_DIR / "meta.json").read_text())["tuning"]
    cfg = {**full, **meta["config"]}
    df = sb.build_frame(list(range(sb.FIRST_SEASON, 2020)))
    tr = df[df["season"] < 2019]
    te = df[df["season"] == 2019].reset_index(drop=True)
    assert str(tr["official_date"].max()) == meta["train_max_date"]
    p, _ = sb._predict_fold(tr, te, cfg)
    stored = pd.read_parquet(side)
    j = te[["game_pk", "pitcher_id"]].join(
        pd.DataFrame(p, columns=[f"r_{n}" for n in sb.BUCKET_NAMES])
    ).merge(stored, on=["game_pk", "pitcher_id"])
    assert len(j) == len(te)
    for n in sb.BUCKET_NAMES:
        d = (j[f"r_{n}"] - j[f"sx_bf_{n}"]).abs().max()
        assert d < 1e-9, f"starter_bf refit mismatch bucket {n}: {d}"
