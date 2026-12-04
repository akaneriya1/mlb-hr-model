"""Group B research features: batter x pitch-shape embeddings.

The leakage-critical group. Pipeline:

1. **Shape clusters**: k = 64 k-means over standardized pitch physics
   (the 8 hand-mirrored release features from ``build/stuff.py``; NaNs
   imputed with training means). Fit on a subsample of seasons
   <= TRAIN_END_SEASON (2022) ONLY; the scaler + centers are frozen and
   assignments for every season come from that frozen artifact.
2. **Per (batter, cluster) residuals**, per season S, from seasons < S
   ONLY (strict expanding window):
       r_whiff[b,c] = (whiffs[b,c] - swings[b,c] * lg_whiff[c])
                      / (swings[b,c] + K_WHIFF)
       r_xhr[b,c]   = (xhr_sum[b,c] - bbe[b,c] * lg_xhr[c])
                      / (bbe[b,c] + K_XHR)
   i.e. shrunk deviations from the league-cluster mean (league means
   from the same < S window).
3. **Truncated SVD** of each residual matrix at rank 16; ranks
   r in {4, 8, 16} are the leading r components of the same
   decomposition, so the rank choice is a column subset tuned on val.
4. **Features** per slate row of season S:
   - batter latent vectors ``emb_w_0..15`` (whiff) / ``emb_x_0..15``
     (xhr damage), zeroed + ``emb_thin`` = 1 for batters with
     < MIN_SWINGS prior swings (or absent from the artifact);
   - latent-fit scalars: the batter's predicted residual vs the
     opposing STARTER's trailing-365-day as-of cluster-usage profile
     and vs the opposing PEN's aggregate profile —
     ``fit = sum_c usage[c] * (U_r S_r V_r^T)[b, c]`` computed as
     ``(usage @ V)[:r] . u_b[:r]`` for r in {4, 8, 16}
     (``embfit_{w,x}_r{4,8,16}_{st,pen}``). Usage profiles are strictly
     as-of (existing day-window engine, < first pitch); missing
     profiles fall back to the frozen <=2022 league usage vector.

Artifacts (audited by tests/test_submodel_boundaries.py)
--------------------------------------------------------
- ``data/models/research/embed/kmeans.npz`` + ``kmeans_meta.json``
  (scaler means/stds, centers, train_max_date).
- ``data/interim/research/pitch_clusters.parquet``: frozen assignments.
- ``data/features/research/embed_model/season=S.npz`` + ``.json``: the
  residual matrices, SVD factors, league vectors, batter ids, thin
  flags, and metadata recording the training-data max date (must be
  < season S first date).
- ``data/features/research/embed/season=S.parquet``: slate-aligned
  side-table keyed (batter, game_pk).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from hrmodel import config
from hrmodel.build import player_day as pdy
from hrmodel.build.asof import asof_day_window
from hrmodel.build.slate import slate_path
from hrmodel.research.stuff import PITCH_PATH, build_pitch_table

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)

K_CLUSTERS = 64
SVD_RANK = 16
RANKS = (4, 8, 16)
K_WHIFF = 50.0     # swings of shrinkage
K_XHR = 25.0       # BBE of shrinkage
MIN_SWINGS = 200   # thin-batter threshold (prior swings)
USAGE_DAYS = 365
KMEANS_FIT_SAMPLE = 2_000_000

CLUSTER_FEATURES = [
    "release_speed", "release_spin_rate", "pfx_x_m", "pfx_z",
    "release_extension", "release_pos_x_m", "release_pos_z", "spin_axis_m",
]

KMEANS_PATH = config.MODELS_DIR / "research" / "embed" / "kmeans.npz"
KMEANS_META = config.MODELS_DIR / "research" / "embed" / "kmeans_meta.json"
CLUSTERS_PATH = config.INTERIM_DIR / "research" / "pitch_clusters.parquet"
EMBED_MODEL_DIR = config.FEATURES_DIR / "research" / "embed_model"
EMBED_FEATS_DIR = config.FEATURES_DIR / "research" / "embed"
KEY_COLS = ["batter", "game_pk"]


def embed_model_path(season: int) -> Path:
    return EMBED_MODEL_DIR / f"season={season}.npz"


def embed_meta_path(season: int) -> Path:
    return EMBED_MODEL_DIR / f"season={season}.json"


def embed_feats_path(season: int) -> Path:
    return EMBED_FEATS_DIR / f"season={season}.parquet"


# ---------------------------------------------------------------------------
# 1-2. Frozen k-means + assignments
# ---------------------------------------------------------------------------
def fit_kmeans(force: bool = False) -> dict:
    if KMEANS_PATH.exists() and not force:
        d = np.load(KMEANS_PATH)
        return {k: d[k] for k in d.files}
    from sklearn.cluster import MiniBatchKMeans

    df = build_pitch_table(columns=["season", "game_date"] + CLUSTER_FEATURES)
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    train_max_date = str(tr["game_date"].max())
    X = tr[CLUSTER_FEATURES].to_numpy(np.float64)
    del df, tr
    means = np.nanmean(X, axis=0)
    stds = np.nanstd(X, axis=0)
    stds[stds == 0] = 1.0
    rng = np.random.RandomState(config.RANDOM_SEED)
    idx = rng.choice(len(X), size=min(KMEANS_FIT_SAMPLE, len(X)), replace=False)
    Xs = X[idx]
    Xs = np.where(np.isnan(Xs), means[None, :], Xs)
    Xs = (Xs - means) / stds
    km = MiniBatchKMeans(n_clusters=K_CLUSTERS, random_state=config.RANDOM_SEED,
                         batch_size=100_000, n_init=5, max_iter=300)
    km.fit(Xs)
    log.info("kmeans fit on %d pitches: inertia %.1f", len(Xs), km.inertia_)
    KMEANS_PATH.parent.mkdir(parents=True, exist_ok=True)
    art = {"means": means, "stds": stds,
           "centers": km.cluster_centers_.astype(np.float64)}
    np.savez(KMEANS_PATH, **art)
    KMEANS_META.write_text(json.dumps({
        "k": K_CLUSTERS, "features": CLUSTER_FEATURES,
        "train_end_season": config.TRAIN_END_SEASON,
        "train_max_date": train_max_date, "n_fit_rows": int(len(Xs)),
        "inertia": float(km.inertia_)}, indent=1))
    return art


def assign_clusters_array(X: np.ndarray, art: dict,
                          chunk: int = 1_000_000) -> np.ndarray:
    """Nearest frozen center for raw physics rows (NaN -> train mean)."""
    means, stds, centers = art["means"], art["stds"], art["centers"]
    out = np.empty(len(X), dtype=np.int8)
    c_sq = (centers ** 2).sum(axis=1)
    for lo in range(0, len(X), chunk):
        xs = X[lo:lo + chunk]
        xs = np.where(np.isnan(xs), means[None, :], xs)
        xs = (xs - means) / stds
        d = xs @ centers.T
        d = (xs ** 2).sum(axis=1)[:, None] - 2 * d + c_sq[None, :]
        out[lo:lo + chunk] = d.argmin(axis=1)
    return out


def build_cluster_table(force: bool = False) -> pd.DataFrame:
    if CLUSTERS_PATH.exists() and not force:
        return pd.read_parquet(CLUSTERS_PATH)
    art = fit_kmeans()
    phys = build_pitch_table(columns=CLUSTER_FEATURES)
    assigned = assign_clusters_array(phys.to_numpy(np.float64), art)
    del phys
    df = build_pitch_table(columns=[
        "game_pk", "at_bat_number", "pitch_number", "pitcher", "batter",
        "season", "game_date", "is_swing", "is_whiff", "is_bbe", "xhr"])
    df["cluster"] = assigned
    # frozen <=2022 league usage vector (fallback profile)
    tr = df[df["season"] <= config.TRAIN_END_SEASON]
    lg_usage = np.bincount(tr["cluster"], minlength=K_CLUSTERS).astype(np.float64)
    lg_usage /= lg_usage.sum()
    art_all = dict(np.load(KMEANS_PATH))
    art_all["lg_usage"] = lg_usage
    np.savez(KMEANS_PATH, **art_all)
    CLUSTERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLUSTERS_PATH, index=False)
    log.info("cluster table: %d pitches, %d clusters used",
             len(df), df["cluster"].nunique())
    return df


# ---------------------------------------------------------------------------
# 3. Per-season embedding artifacts (expanding window)
# ---------------------------------------------------------------------------
def residual_matrices(prior: pd.DataFrame) -> dict:
    """Shrunk residual (batter x cluster) matrices + league vectors from a
    prior-seasons pitch-cluster frame. Pure function (reused by the
    boundary test for refit-and-compare)."""
    sw = prior[prior["is_swing"]]
    agg_w = (sw.groupby(["batter", "cluster"], sort=False)
             .agg(sw=("is_swing", "size"), wh=("is_whiff", "sum")).reset_index())
    bbe = prior[prior["is_bbe"] & prior["xhr"].notna()]
    agg_x = (bbe.groupby(["batter", "cluster"], sort=False)
             .agg(nb=("xhr", "size"), xs=("xhr", "sum")).reset_index())

    lg_w = np.zeros(K_CLUSTERS)
    lg_x = np.zeros(K_CLUSTERS)
    cw = agg_w.groupby("cluster").agg(sw=("sw", "sum"), wh=("wh", "sum"))
    lg_w[cw.index.to_numpy()] = cw["wh"] / cw["sw"].replace(0, np.nan)
    cx = agg_x.groupby("cluster").agg(nb=("nb", "sum"), xs=("xs", "sum"))
    lg_x[cx.index.to_numpy()] = cx["xs"] / cx["nb"].replace(0, np.nan)
    lg_w = np.nan_to_num(lg_w)
    lg_x = np.nan_to_num(lg_x)

    batters = np.sort(prior["batter"].unique())
    b_idx = {b: i for i, b in enumerate(batters)}
    W = np.zeros((len(batters), K_CLUSTERS))
    X = np.zeros((len(batters), K_CLUSTERS))
    rows = agg_w["batter"].map(b_idx).to_numpy(int)
    cols = agg_w["cluster"].to_numpy(int)
    W[rows, cols] = ((agg_w["wh"].to_numpy() - agg_w["sw"].to_numpy() * lg_w[cols])
                     / (agg_w["sw"].to_numpy() + K_WHIFF))
    rows = agg_x["batter"].map(b_idx).to_numpy(int)
    cols = agg_x["cluster"].to_numpy(int)
    X[rows, cols] = ((agg_x["xs"].to_numpy() - agg_x["nb"].to_numpy() * lg_x[cols])
                     / (agg_x["nb"].to_numpy() + K_XHR))

    swings_tot = np.zeros(len(batters))
    g = sw.groupby("batter").size()
    swings_tot[[b_idx[b] for b in g.index]] = g.to_numpy()
    return {"batters": batters, "W": W, "X": X, "lg_whiff": lg_w,
            "lg_xhr": lg_x, "n_swings": swings_tot}


def build_season_artifact(season: int, clusters: pd.DataFrame,
                          force: bool = False) -> Path:
    out = embed_model_path(season)
    if out.exists() and not force:
        return out
    from sklearn.decomposition import TruncatedSVD

    prior = clusters[clusters["season"] < season]
    if prior.empty:
        raise RuntimeError(f"no prior seasons for embedding season {season}")
    mats = residual_matrices(prior)
    W, X = mats["W"], mats["X"]

    svd_w = TruncatedSVD(n_components=SVD_RANK, random_state=config.RANDOM_SEED)
    UW = svd_w.fit_transform(W)          # n x 16 (= U * S)
    VW = svd_w.components_.T             # 64 x 16
    svd_x = TruncatedSVD(n_components=SVD_RANK, random_state=config.RANDOM_SEED)
    UX = svd_x.fit_transform(X)
    VX = svd_x.components_.T

    thin = mats["n_swings"] < MIN_SWINGS
    train_max_date = str(prior["game_date"].max())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, batters=mats["batters"], W=W, X=X, UW=UW, VW=VW, UX=UX,
             VX=VX, lg_whiff=mats["lg_whiff"], lg_xhr=mats["lg_xhr"],
             n_swings=mats["n_swings"], thin=thin)
    embed_meta_path(season).write_text(json.dumps({
        "season": int(season), "train_max_date": train_max_date,
        "train_seasons_max": int(prior["season"].max()),
        "n_batters": int(len(mats["batters"])),
        "n_thin": int(thin.sum()), "k": K_CLUSTERS, "svd_rank": SVD_RANK,
        "k_whiff": K_WHIFF, "k_xhr": K_XHR, "min_swings": MIN_SWINGS,
        "explained_var_w": [float(v) for v in svd_w.explained_variance_ratio_],
        "explained_var_x": [float(v) for v in svd_x.explained_variance_ratio_],
    }, indent=1))
    log.info("embed artifact season %d: %d batters (%d thin), train max %s",
             season, len(mats["batters"]), int(thin.sum()), train_max_date)
    return out


# ---------------------------------------------------------------------------
# 4. Usage profiles + slate side-tables
# ---------------------------------------------------------------------------
def _usage_streams(clusters: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pitcher-game, team-relief-game) wide cluster-count streams with
    leak-adjusted timestamps."""
    pg = (clusters.groupby(["pitcher", "game_pk", "cluster"], sort=False)
          .size().rename("n").reset_index())
    wide = pg.pivot_table(index=["pitcher", "game_pk"], columns="cluster",
                          values="n", fill_value=0.0, aggfunc="sum")
    wide.columns = [f"u{c}" for c in wide.columns]
    for c in range(K_CLUSTERS):
        if f"u{c}" not in wide.columns:
            wide[f"u{c}"] = 0.0
    wide = wide[[f"u{c}" for c in range(K_CLUSTERS)]].reset_index()

    games = pdy.game_index()[["game_pk", "ts"]]
    wide = wide.merge(games, on="game_pk", how="inner")
    amd = pdy.game_actual_max_date()
    wide = wide.merge(amd, on="game_pk", how="left")
    wide = pdy.adjust_event_ts(wide, wide["actual_date"].fillna(wide["ts"].dt.date))
    wide = wide.drop(columns=["actual_date"])

    apps = pd.concat(
        [pd.read_parquet(p) for p in
         sorted(config.SCHEDULE_DIR.glob("season=*/pitcher_appearances.parquet"))],
        ignore_index=True)[["game_pk", "pitcher_id", "team_id", "is_starter"]]
    wide = wide.merge(apps, left_on=["pitcher", "game_pk"],
                      right_on=["pitcher_id", "game_pk"], how="left")
    relief = wide[wide["is_starter"] == False].dropna(subset=["team_id"]).copy()  # noqa: E712
    relief["team_id"] = relief["team_id"].astype(int)
    return wide, relief


def _profile_from_day_window(queries: pd.DataFrame, stream: pd.DataFrame,
                             ent_col: str, lg_usage: np.ndarray) -> np.ndarray:
    """(len(queries) x 64) as-of trailing-usage fractions; league fallback."""
    ucols = [f"u{c}" for c in range(K_CLUSTERS)]
    q = queries.rename(columns={ent_col: "ent"})
    ev = stream.rename(columns={ent_col: "ent"})
    sums = asof_day_window(ev, q, "ent", ucols, USAGE_DAYS, "d_")
    arr = sums[[f"d_{c}_{USAGE_DAYS}d" for c in ucols]].to_numpy(np.float64)
    tot = arr.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = arr / tot
    frac[tot.ravel() <= 0] = lg_usage[None, :]
    return frac


def _latent_fits(u_lat: np.ndarray, proj: np.ndarray, tag: str,
                 prefix: str) -> dict[str, np.ndarray]:
    """fits at each rank r: sum_{j<r} u_lat[:, j] * proj[:, j]."""
    prod = u_lat * proj
    cum = np.cumsum(prod, axis=1)
    return {f"embfit_{prefix}_r{r}_{tag}": cum[:, r - 1] for r in RANKS}


def build_season_feats(season: int, clusters: pd.DataFrame,
                       force: bool = False) -> Path | None:
    out = embed_feats_path(season)
    if out.exists() and not force:
        return out
    sp = slate_path(season)
    if not sp.exists():
        return None
    build_season_artifact(season, clusters)
    art = np.load(embed_model_path(season))
    km = np.load(KMEANS_PATH)
    lg_usage = km["lg_usage"]

    slate = pd.read_parquet(sp)[["batter", "game_pk", "ts", "starter_id",
                                 "opp_team_id"]]
    slate["ts"] = pd.to_datetime(slate["ts"], utc=True)

    # batter latents (zeroed for thin/absent + flag)
    b_idx = {b: i for i, b in enumerate(art["batters"])}
    pos = slate["batter"].map(b_idx)
    known = pos.notna().to_numpy()
    pos_i = pos.fillna(0).to_numpy(int)
    thin = art["thin"][pos_i] | ~known
    UW = np.where(thin[:, None], 0.0, art["UW"][pos_i])
    UX = np.where(thin[:, None], 0.0, art["UX"][pos_i])

    # starter usage profile (as-of)
    stream, relief = _usage_streams(clusters)
    sq = (slate.dropna(subset=["starter_id"])
          [["starter_id", "game_pk", "ts"]]
          .drop_duplicates(["starter_id", "game_pk"]))
    sq["starter_id"] = sq["starter_id"].astype("int64")
    sprof = _profile_from_day_window(sq.rename(columns={"starter_id": "pitcher"}),
                                     stream, "pitcher", lg_usage)
    sproj_w = sprof @ art["VW"]           # n_sq x 16
    sproj_x = sprof @ art["VX"]
    sq_key = sq[["starter_id", "game_pk"]].reset_index(drop=True)
    proj_tbl = pd.concat([sq_key, pd.DataFrame(
        np.hstack([sproj_w, sproj_x]),
        columns=[f"pw{j}" for j in range(SVD_RANK)]
        + [f"px{j}" for j in range(SVD_RANK)])], axis=1)
    key = slate[["starter_id", "game_pk"]].merge(
        proj_tbl, on=["starter_id", "game_pk"], how="left")
    spw = np.array(key[[f"pw{j}" for j in range(SVD_RANK)]], dtype=np.float64)
    spx = np.array(key[[f"px{j}" for j in range(SVD_RANK)]], dtype=np.float64)
    # unknown starter: league profile
    lgw = lg_usage @ art["VW"]
    lgx = lg_usage @ art["VX"]
    miss = np.isnan(spw).any(axis=1)
    spw[miss] = lgw[None, :]
    spx[miss] = lgx[None, :]

    # pen profile (opposing team's relievers, as-of aggregate)
    tq = (slate[["opp_team_id", "game_pk", "ts"]]
          .drop_duplicates(["opp_team_id", "game_pk"]))
    tprof = _profile_from_day_window(tq.rename(columns={"opp_team_id": "team_id"}),
                                     relief, "team_id", lg_usage)
    tproj_w = tprof @ art["VW"]
    tproj_x = tprof @ art["VX"]
    t_key = tq[["opp_team_id", "game_pk"]].reset_index(drop=True)
    t_tbl = pd.concat([t_key, pd.DataFrame(
        np.hstack([tproj_w, tproj_x]),
        columns=[f"pw{j}" for j in range(SVD_RANK)]
        + [f"px{j}" for j in range(SVD_RANK)])], axis=1)
    tk = slate[["opp_team_id", "game_pk"]].merge(
        t_tbl, on=["opp_team_id", "game_pk"], how="left")
    tpw = np.array(tk[[f"pw{j}" for j in range(SVD_RANK)]], dtype=np.float64)
    tpx = np.array(tk[[f"px{j}" for j in range(SVD_RANK)]], dtype=np.float64)

    cols: dict[str, np.ndarray] = {}
    for j in range(SVD_RANK):
        cols[f"emb_w_{j}"] = UW[:, j]
        cols[f"emb_x_{j}"] = UX[:, j]
    cols.update(_latent_fits(UW, spw, "st", "w"))
    cols.update(_latent_fits(UX, spx, "st", "x"))
    cols.update(_latent_fits(UW, tpw, "pen", "w"))
    cols.update(_latent_fits(UX, tpx, "pen", "x"))
    cols["emb_thin"] = thin.astype(int)

    df = pd.concat([slate[KEY_COLS].reset_index(drop=True),
                    pd.DataFrame(cols)], axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("embed feats season %d: %d rows x %d cols (thin share %.3f)",
             season, len(df), len(df.columns) - 2, float(thin.mean()))
    return out


def build(seasons: list[int] | None = None, force: bool = False) -> None:
    seasons = seasons or [
        s for s in range(config.SLATE_FIRST_SEASON, config.current_season() + 1)
        if slate_path(s).exists()
    ]
    clusters = build_cluster_table()
    for season in seasons:
        build_season_feats(season, clusters, force=force)


@app.command()
def main(seasons: list[int] = typer.Option(None, "--season"),
         force: bool = typer.Option(False, "--force")) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    build(list(seasons) if seasons else None, force=force)


if __name__ == "__main__":
    app()
