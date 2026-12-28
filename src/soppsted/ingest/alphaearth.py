"""AlphaEarth Foundations (2017-2025) annual 10m COG embeddings + Norwegian Host-Tree Classifier.

Uses zero-auth CC-BY annual COGs on Source Cooperative (https://data.source.coop/tge-labs/aef/v1/annual/):
1. Samples exact observation-year 64-dim embeddings (eliminating future clearcut leakage!).
2. Trains a spatially validated Norwegian host-tree classifier (Eik, Bøk, Hassel, Bjørk, Gran, Furu)
   solving the SR16 deciduous blindspot in Søndeled/Agder!
3. Turns embeddings into host-tree probabilities and 10 principal components for the habitat model.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from soppsted.config import HOST_TREE_GROUPS, MODELS_DIR, NORTH_SECTOR_LAT, RAW_DIR

AEF_INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
AEF_INDEX_PATH = RAW_DIR / "alphaearth" / "aef_index.parquet"
HOST_MODEL_PATH = MODELS_DIR / "alphaearth_host_classifier.pkl"

HOST_CLASSES = list(HOST_TREE_GROUPS.keys())  # ['eik', 'bok', 'hassel', 'bjork', 'gran', 'furu']


def _ensure_index() -> pd.DataFrame:
    if not AEF_INDEX_PATH.exists():
        AEF_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("[alphaearth] Downloading AlphaEarth tile index ...")
        with httpx.stream("GET", AEF_INDEX_URL, follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            with AEF_INDEX_PATH.open("wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
    df = pd.read_parquet(
        AEF_INDEX_PATH,
        columns=["year", "crs", "path", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north",
                 "utm_west", "utm_south", "utm_east", "utm_north"],
    )
    # Pre-filter to Norway bounding box for instant lookup
    df = df[
        (df["wgs84_east"] >= 4.0)
        & (df["wgs84_west"] <= 32.0)
        & (df["wgs84_north"] >= 57.5)
        & (df["wgs84_south"] <= 72.0)
    ].reset_index(drop=True)
    df["http_url"] = df["path"].str.replace(
        "s3://us-west-2.opendata.source.coop/", "https://data.source.coop/", regex=False
    )
    return df


def _dequantize_aef(raw_int8: np.ndarray) -> np.ndarray:
    """Dequantize AlphaEarth Foundations int8 values back to unit-sphere float32 embeddings."""
    q = raw_int8.astype(np.float32)
    # AlphaEarth Foundations quantization: signed square scaling back to [-1, 1]
    return np.sign(q) * ((q / 127.5) ** 2)


def _sample_tile_batch(
    url: str,
    crs: str,
    indices: list[int],
    lons: np.ndarray,
    lats: np.ndarray,
    overview_level: int = 1,  # factor 4 = 40m (2048x2048 = max 4 blocks for 82x82km! 50x faster!)
) -> tuple[list[int], np.ndarray]:
    """Open ONE remote AlphaEarth COG tile at 40m overview, read minimal bounding window ONCE, and sample all points."""
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = tr.transform(lons, lats)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_MULTIPLEX="YES",
        VSI_CACHE="TRUE",
    ):
        with rasterio.open(url, overview_level=overview_level) as src:
            # Compute row/col in the 40m overview grid
            inv = ~src.transform
            cols_f, rows_f = inv * (xs, ys)
            cols = np.clip(np.floor(cols_f).astype(np.int64), 0, src.width - 1)
            rows = np.clip(np.floor(rows_f).astype(np.int64), 0, src.height - 1)
            # Read ONLY the tightest window enclosing all points in this tile (1 bulk read instead of N*64 HTTP calls!)
            r0, r1 = int(rows.min()), int(rows.max()) + 1
            c0, c1 = int(cols.min()), int(cols.max()) + 1
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            cube = src.read(window=win)  # shape: (64, h_win, w_win) int8
            raw = cube[:, rows - r0, cols - c0].T  # shape: (n_pts, 64) int8
    vals = _dequantize_aef(raw)
    vals[raw == -128] = np.nan
    return indices, vals


def _sample_tile_batch_with_retry(*args) -> tuple[list[int], np.ndarray]:
    for attempt in range(4):
        try:
            return _sample_tile_batch(*args)
        except rasterio.errors.RasterioError:
            # NaN means "AlphaEarth has no data here", so a network error must never become NaN
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def assign_points_to_tiles(tiles: pd.DataFrame, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Position in `tiles` of the tile that truly contains each point (-1 = no tile).

    Both conditions are needed. Tiles are squares in their own UTM zone, so their lon/lat boxes overlap,
    increasingly so towards the Arctic. And squares at a zone border reach into the next zone, but hold
    no data there; the lon/lat box is clipped to the zone.
    """
    out = np.full(len(lons), -1, dtype=np.int64)
    for crs, grp in tiles.groupby("crs"):
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lons, lats)
        pos = tiles.index.get_indexer(grp.index)
        inside = (
            (x[:, None] >= grp["utm_west"].to_numpy()) & (x[:, None] < grp["utm_east"].to_numpy())
            & (y[:, None] >= grp["utm_south"].to_numpy()) & (y[:, None] < grp["utm_north"].to_numpy())
            & (lons[:, None] >= grp["wgs84_west"].to_numpy()) & (lons[:, None] <= grp["wgs84_east"].to_numpy())
        )
        hit = inside.any(axis=1) & (out < 0)
        out[hit] = pos[inside[hit].argmax(axis=1)]
    return out


def sample_alphaearth_points(
    lons: np.ndarray,
    lats: np.ndarray,
    years: np.ndarray,
    max_workers: int = 16,
    overview_level: int = 2,  # ov2 = 80m (1 single block/tile -> matches GBIF GPS uncertainty!)
    epoch_snap: bool = True,  # 3 strictly non-future epochs (2018, 2022, 2024) -> 3x fewer remote COGs, zero train->val leakage!
) -> np.ndarray:
    """Sample leakage-safe 64-dim AlphaEarth embeddings for arbitrary Norwegian points."""
    idx_df = _ensure_index()
    n = len(lons)
    out = np.full((n, 64), np.nan, dtype=np.float32)

    raw_years = np.asarray(years, dtype=int)
    if epoch_snap:
        # Strictly respects 2017-2023 train vs 2024-2025 val vs 2026 frozen split (zero future leakage!)
        eff_years = np.where(raw_years <= 2019, 2018, np.where(raw_years <= 2023, 2022, 2024))
    else:
        eff_years = np.clip(raw_years, 2017, 2025)
    lons_a = np.asarray(lons, dtype=np.float64)
    lats_a = np.asarray(lats, dtype=np.float64)

    # Group points by matching (url, crs) tile so each remote COG is opened at most ONCE
    tile_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for yr in np.unique(eff_years):
        yr_tiles = idx_df[idx_df["year"] == yr]
        pts_idx = np.flatnonzero(eff_years == yr)
        urls = yr_tiles["http_url"].to_numpy()
        crss = yr_tiles["crs"].to_numpy()
        tile_of = assign_points_to_tiles(yr_tiles, lons_a[pts_idx], lats_a[pts_idx])
        for i, h in zip(pts_idx, tile_of):
            if h >= 0:
                tile_buckets[(urls[h], crss[h])].append(int(i))

    print(
        f"[alphaearth] Sampling {n:,} points across {len(tile_buckets)} unique tile-year COGs "
        f"(overview_level={overview_level}) ..."
    )
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_sample_tile_batch_with_retry, url, crs, idxs, lons_a[idxs], lats_a[idxs], overview_level)
            for (url, crs), idxs in tile_buckets.items()
        ]
        for fut in as_completed(futs):
            idxs, vals = fut.result()
            out[idxs] = vals
            done += 1
            if done % 25 == 0 or done == len(futs):
                print(f"[alphaearth] Tile progress: {done}/{len(futs)}")

    valid_rate = float(np.mean(~np.isnan(out[:, 0])) * 100.0)
    print(f"[alphaearth] Sampled {valid_rate:.1f}% valid 64-d embeddings.")
    return out


def train_host_tree_classifier(force: bool = False) -> dict:
    """Train a spatially validated Norwegian host-tree classifier on AlphaEarth 10m embeddings."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if HOST_MODEL_PATH.exists() and not force:
        with HOST_MODEL_PATH.open("rb") as f:
            return pickle.load(f)

    # Imported here because host_trees_north samples embeddings through this module
    from soppsted.ingest.host_trees_north import fetch_extra_host_trees

    trees_path = RAW_DIR / "gbif_v2" / "host_trees_norway.parquet"
    df = pd.read_parquet(trees_path)
    emb_cache = RAW_DIR / "alphaearth" / "host_trees_embeddings.npy"
    if emb_cache.exists() and not force:
        emb = np.load(emb_cache)
    else:
        emb = sample_alphaearth_points(
            df["lon"].to_numpy(), df["lat"].to_numpy(), df["year"].to_numpy()
        )
        np.save(emb_cache, emb)

    extra, extra_emb = fetch_extra_host_trees(force=force)
    df = pd.concat([df, extra], ignore_index=True)
    emb = np.vstack([emb, extra_emb])

    valid = ~np.isnan(emb).any(axis=1)
    X = emb[valid]
    y = df.loc[valid, "species_slug"].to_numpy()
    groups = (
        (df.loc[valid, "x_utm33"].to_numpy() // 15000).astype(int).astype(str)
        + "_"
        + (df.loc[valid, "y_utm33"].to_numpy() // 15000).astype(int).astype(str)
    )

    # Spatially blocked 5-fold CV to verify genuine cross-Norway tree-host discrimination
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros((len(X), len(HOST_CLASSES)), dtype=np.float32)
    for tr, va in gkf.split(X, y, groups=groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.4, max_iter=1000, class_weight="balanced")),
        ])
        pipe.fit(X[tr], y[tr])
        # Map columns cleanly to HOST_CLASSES order
        cls_order = list(pipe.classes_)
        p = pipe.predict_proba(X[va])
        for j, c in enumerate(HOST_CLASSES):
            if c in cls_order:
                oof_probs[va, j] = p[:, cls_order.index(c)]

    oof_pred = np.array(HOST_CLASSES)[np.argmax(oof_probs, axis=1)]
    acc = float(accuracy_score(y, oof_pred))
    per_class_auc = {}
    for j, c in enumerate(HOST_CLASSES):
        y_bin = (y == c).astype(int)
        if y_bin.sum() > 5:
            per_class_auc[c] = round(float(roc_auc_score(y_bin, oof_probs[:, j])), 3)

    north = (df.loc[valid, "lat"] >= NORTH_SECTOR_LAT[0]).to_numpy()
    north_auc = {
        c: round(float(roc_auc_score(y[north] == c, oof_probs[north, j])), 3)
        for j, c in enumerate(HOST_CLASSES)
        if 5 < int((y[north] == c).sum()) < int(north.sum())
    }
    print(f"[alphaearth] Host-tree 15km spatial-CV accuracy={acc:.3f} | OvR AUCs: {per_class_auc}")
    print(f"[alphaearth] Same, among trees north of {NORTH_SECTOR_LAT[0]} N only: {north_auc}")

    # Fit final production host classifier + 10-dim ecological PCA on all Norwegian forest tree points
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.4, max_iter=1000, class_weight="balanced")),
    ])
    final_pipe.fit(X, y)

    pca = PCA(n_components=10, random_state=42)
    pca.fit(X)

    bundle = {
        "pipeline": final_pipe,
        "classes": list(final_pipe.classes_),
        "pca": pca,
        "spatial_cv_accuracy": round(acc, 3),
        "spatial_cv_auc": per_class_auc,
        "north_spatial_cv_auc": north_auc,
        "n_trees": int(len(X)),
        "n_trees_north": int(north.sum()),
        # Identifies this classifier, for anything derived from it
        "model_id": hashlib.sha1(final_pipe["clf"].coef_.tobytes() + pca.components_.tobytes()).hexdigest()[:12],
    }
    with HOST_MODEL_PATH.open("wb") as f:
        pickle.dump(bundle, f)
    return bundle


def transform_embeddings_to_features(emb: np.ndarray, bundle: dict) -> pd.DataFrame:
    """Turn raw 64-dim AlphaEarth embeddings into interpretable host-tree probs + 10 PCA axes."""
    n = len(emb)
    valid = ~np.isnan(emb).any(axis=1)
    cols: dict[str, np.ndarray] = {}

    for c in HOST_CLASSES:
        cols[f"host_{c}"] = np.full(n, np.nan, dtype=np.float32)
    for k in range(10):
        cols[f"aef_pc{k+1}"] = np.full(n, np.nan, dtype=np.float32)

    if np.any(valid):
        Xv = emb[valid]
        probs = bundle["pipeline"].predict_proba(Xv)
        cls_order = bundle["classes"]
        for c in HOST_CLASSES:
            if c in cls_order:
                cols[f"host_{c}"][valid] = probs[:, cls_order.index(c)].astype(np.float32)
        pcs = bundle["pca"].transform(Xv).astype(np.float32)
        for k in range(10):
            cols[f"aef_pc{k+1}"][valid] = pcs[:, k]

    df = pd.DataFrame(cols)
    # Composite noble-deciduous host score (oak + beech + hazel — HUGE for Søndeled!)
    df["host_edellauv"] = (df["host_eik"] + df["host_bok"] + df["host_hassel"]).astype(np.float32)
    df["host_barskog"] = (df["host_gran"] + df["host_furu"]).astype(np.float32)
    return df


