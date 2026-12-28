"""The Soppsted model: where each species grows (habitat) and when it fruits (timing), trained and evaluated.

- Factorized log-intensity:  log lambda_k(s, t) = h_k(s) + g_k(weather(s,t), phenology(s,t), moisture_class(s))
- NO `class_weight="balanced"` -> log-odds preserve true relative log-intensity!
- Unbiased terrestrial soil-macrofungi TGB (Jun-Nov month-stratified, observer-capped, zero polypores!)
- Exact observation-year AlphaEarth 10m embeddings -> Deciduous Host-Tree Classifier (Eik/Bøk/Hassel/Bjørk/Gran/Furu)
- Official NIBIO 1m LiDAR Depth-to-Water (DTW) + NGU Løsmasser + NGU Kalk + Naturskog + Kartverket DTM/Solar
- Unified 2-layer physical soil-water bucket + climate-relative phenology (photoperiod, gdd_rel_normal, autumn onset)
- Pooled multi-species timing model trained via within-season Case-Crossover (same site other years & shifted weeks!)
- Trained on ALL of mainland Norway (57.9-71.3 N)
- Ironclad 6-part evaluation with 95% block-bootstrap CIs:
  1. 20 km Spatial-Block CV + Observer-Grouped CV + Top-Decile Lift
  2. Honest Within-Season Timing Skill & Case-Crossover Concordance (Year-quality + ±14/28d week shift)
  3. Zero-Shot Geographic Transfer Test: Train strictly WITHOUT Agder -> Test on East-Agder / Søndeled!
  4. Feature Ablation (Terrain/Geology vs +DTW/Løsmasser vs +AlphaEarth Deciduous Hosts)
  5. Northern Norway (>= 65.5 N): pooled CV on northern rows + zero-shot (trained without the north)
  6. STRICTLY FROZEN 2026 PROSPECTIVE EVALUATION (untouched until final model lock!)
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from soppsted.config import (
    AGDER_TRANSFER_BBOX,
    DATA_END_YEAR,
    DATA_START_YEAR,
    MODELS_DIR,
    NATIONAL_TRAIN_BBOX,
    NORTH_SECTOR_LAT,
    NORTH_VALIDATION_MIN_FINDS,
    NORTH_VALIDATION_MIN_LAT,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROSPECTIVE_YEAR,
    RAW_DIR,
    TARGET_SPECIES,
    TRAIN_END_YEAR,
    SpeciesConfig,
)
from soppsted.hydrology import classify_moisture_response
from soppsted.ingest.alphaearth import (
    sample_alphaearth_points,
    train_host_tree_classifier,
    transform_embeddings_to_features,
)
from soppsted.ingest.dtw_losmasser import (
    sample_dtw_points_national,
    sample_geology_and_losmasser_points,
)
from soppsted.ingest.gbif_v2 import drop_target_species
from soppsted.ingest.national_geo import sample_national_dtm_and_naturskog

SPECIES_TO_IDX = {s.slug: i for i, s in enumerate(TARGET_SPECIES)}

# Feature schemas — 100% available across ALL of Norway (no SR16-only gap outside mapped counties!)
HABITAT_BASE_FEATURES = [
    "dtm_elev", "dtm_slope", "dtm_northness", "dtm_eastness",
    "dtm_solar_autumn", "dtm_tpi_300m",
    "ngu_kalk",
    "naturskog_prob", "naturskog_pre1940",
    "had_clearcut_before_obs", "years_since_clearcut",
    # No rain normal: western finds outnumber background finds because fewer people log rare fungi there, and
    # the model read that as "more rain, better habitat" (+33 percentile points from 900 to 2500 mm for kantarell)
    "cell_gdd_normal",
]

HABITAT_DTW_SOIL_FEATURES = [
    "nibio_dtw_cm", "log1p_dtw",
    "soil_thin_rock", "soil_moraine", "soil_sand_gravel", "soil_marine_clay", "soil_peat_bog",
    "soil_infiltration",
    "moisture_class",
]

HABITAT_ALPHAEARTH_HOST_FEATURES = [
    "host_eik", "host_bok", "host_hassel", "host_bjork", "host_gran", "host_furu",
    "host_edellauv", "host_barskog",
    "aef_pc1", "aef_pc2", "aef_pc3", "aef_pc4", "aef_pc5",
    "aef_pc6", "aef_pc7", "aef_pc8", "aef_pc9", "aef_pc10",
]

HABITAT_V2_FEATURES = HABITAT_BASE_FEATURES + HABITAT_DTW_SOIL_FEATURES + HABITAT_ALPHAEARTH_HOST_FEATURES

# Pure climate-relative phenology + 2-layer soil-water bucket + moisture_class (NO raw DOY or lat/lon!)
TIMING_WEATHER_FEATURES = [
    "humus_3d", "humus_7d", "humus_14d", "humus_21d", "humus_28d",
    "humus_min_14d", "humus_change_14d", "humus_14d_z",
    "root_7d", "root_14d", "root_28d", "root_change_21d", "root_28d_z",
    "rr_3d", "rr_7d", "rr_14d", "rr_21d", "rr_28d", "rr_45d", "rr_lag14_28", "rr_21d_z",
    "wb_14d", "wb_28d", "pet_14d",
    "tm_lapse_7d", "tm_lapse_14d", "tm_lapse_21d",
    "tm_min_lapse_7d", "tm_min_lapse_14d", "tm_drop_7v21", "tm_14d_z",
    "frost_days_14d", "cold_days_14d", "warm_days_14d",
    "prev_yr_summer_wb", "prev_yr_summer_humus",
    "moisture_class",
]

TIMING_PHENO_FEATURES = [
    "photoperiod_hrs", "photoperiod_delta_min",
    "gdd_rel_normal",
    "days_autumn_below_14c", "days_autumn_below_10c",
]

TIMING_V2_FEATURES = ["species_idx"] + TIMING_PHENO_FEATURES + TIMING_WEATHER_FEATURES
TIMING_PHENO_ONLY_FEATURES = ["species_idx"] + TIMING_PHENO_FEATURES


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _block_bootstrap_auc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_auc, ci_low_95, ci_high_95) using cluster/block bootstrap."""
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    pt = float(roc_auc_score(y, scores))
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    if len(uniq) < 5:
        return pt, pt, pt
    # Index lookup per block for fast resampling
    blk_to_idx = {b: np.flatnonzero(blocks == b) for b in uniq}
    aucs = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idxs = np.concatenate([blk_to_idx[b] for b in chosen])
        yb = y[idxs]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, scores[idxs])))
    if not aucs:
        return pt, pt, pt
    return pt, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def _top_decile_lift(y: np.ndarray, scores: np.ndarray) -> float:
    """How many times more positives occur in the top 10% predicted sites vs overall average."""
    if len(y) == 0 or np.mean(y) <= 0:
        return float("nan")
    thresh = np.percentile(scores, 90.0)
    top_rate = float(np.mean(y[scores >= thresh]))
    base_rate = float(np.mean(y))
    return top_rate / max(base_rate, 1e-9)


CACHE_DIR = OUTPUT_DIR / "datasets_v2"
EMBEDDING_STORE = CACHE_DIR / "aef_embeddings_by_obs.npz"
DROPPED_IDS_PATH = CACHE_DIR / "dropped_obs_ids.json"
LAPSE_SOURCES = {
    "tm_lapse_7d": "tm_7d", "tm_lapse_14d": "tm_14d", "tm_lapse_21d": "tm_21d",
    "tm_min_lapse_7d": "tm_min_7d", "tm_min_lapse_14d": "tm_min_14d",
}
_WEATHER_ID_COLS = ("wx_x", "wx_y", "lat", "lon", "year", "doy")


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _embeddings_for(rows: pd.DataFrame) -> np.ndarray:
    """Raw 64-d AlphaEarth embeddings per observation. Only observations not in the store are sampled.

    Host probabilities and PCA axes are derived from these on every load, so retraining the host
    classifier never requires another download and can never leave stale host features behind.
    """
    ids, emb = np.array([], dtype=str), np.empty((0, 64), dtype=np.float32)
    if EMBEDDING_STORE.exists():
        with np.load(EMBEDDING_STORE) as z:
            ids, emb = z["obs_id"], z["embedding"]
    want = rows.drop_duplicates("obs_id")
    new = want[~want["obs_id"].isin(ids)]
    if len(new):
        sampled = sample_alphaearth_points(new["lon"].to_numpy(), new["lat"].to_numpy(), new["year"].to_numpy())
        ids = np.concatenate([ids, np.array(new["obs_id"].tolist(), dtype="U")])
        emb = np.vstack([emb, sampled])
        tmp = EMBEDDING_STORE.with_suffix(".part.npz")
        np.savez(tmp, obs_id=ids, embedding=emb)
        tmp.replace(EMBEDDING_STORE)
    return emb[pd.Index(ids).get_indexer(rows["obs_id"])]


def _nearest_cell_ids(frame: pd.DataFrame, weather_df: pd.DataFrame) -> np.ndarray:
    cells = weather_df[["cell_id", "wx_x", "wx_y"]].drop_duplicates()
    _, nearest = cKDTree(cells[["wx_x", "wx_y"]].to_numpy()).query(frame[["x_utm33", "y_utm33"]].to_numpy(), k=1)
    return cells["cell_id"].to_numpy()[nearest].astype(np.int32)


def _attach_weather(frame: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Join the nearest weather cell on the observation date + elevation-corrected temperatures."""
    out = frame.reset_index(drop=True).copy()
    out["cell_id"] = _nearest_cell_ids(out, weather_df)
    out["date"] = pd.to_datetime(out["event_date"]).astype(weather_df["date"].dtype)
    wx = weather_df[[c for c in weather_df.columns if c not in _WEATHER_ID_COLS]]
    out = out.merge(wx, on=["cell_id", "date"], how="left").drop(columns=["date"])
    elev_diff = (out["dtm_elev"] - out["wx_alt"]).fillna(0.0)
    for lapse, source in LAPSE_SOURCES.items():
        out[lapse] = (out[source] - 0.0065 * elev_diff).astype(np.float32)
    return out


def _enrich_new_rows(combo: pd.DataFrame, weather_df: pd.DataFrame, host_bundle: dict) -> pd.DataFrame:
    """All point-wise features for unseen observations (zero cross-row statistics)."""
    xs, ys = combo["x_utm33"].to_numpy(), combo["y_utm33"].to_numpy()
    aef_df = transform_embeddings_to_features(_embeddings_for(combo), host_bundle)
    dtw_cm = sample_dtw_points_national(xs, ys, strict=True)
    dtw_df = pd.DataFrame({
        "nibio_dtw_cm": dtw_cm,
        "log1p_dtw": np.log1p(np.maximum(dtw_cm, 0.0)).astype(np.float32),
    })
    geo_df = sample_geology_and_losmasser_points(xs, ys)
    nat_df = sample_national_dtm_and_naturskog(xs, ys)
    merged = pd.concat([combo, aef_df, dtw_df, geo_df, nat_df], axis=1)

    # Leakage-safe clearcut feature (ignore any clearcut AFTER obs year)
    hy = merged["naturskog_hogst_year"].to_numpy(dtype=np.float32)
    yr = merged["year"].to_numpy(dtype=np.float32)
    had_cut = (~np.isnan(hy)) & (hy <= yr)
    merged["had_clearcut_before_obs"] = had_cut.astype(np.float32)
    merged["years_since_clearcut"] = np.where(had_cut, np.maximum(yr - hy, 0.0), 80.0).astype(np.float32)
    merged.drop(columns=["naturskog_hogst_year"], inplace=True)
    merged["moisture_class"] = classify_moisture_response(
        merged["nibio_dtw_cm"].to_numpy(),
        merged["dtm_solar_autumn"].to_numpy(),
        merged["soil_infiltration"].to_numpy(),
    ).astype(np.int32)
    return _attach_weather(merged, weather_df)


def _refresh_cached_rows(df: pd.DataFrame, weather_df: pd.DataFrame, host_bundle: dict) -> pd.DataFrame:
    """Bring cached rows in line with the current host classifier and the current weather mesh."""
    aef = transform_embeddings_to_features(_embeddings_for(df), host_bundle)
    df = df.copy()
    df[aef.columns] = aef.to_numpy()

    moved = _nearest_cell_ids(df, weather_df) != df["cell_id"].to_numpy()
    if moved.any():
        wx_cols = [c for c in weather_df.columns if c not in _WEATHER_ID_COLS + ("date",)]
        rejoined = _attach_weather(df.loc[moved].drop(columns=wx_cols + list(LAPSE_SOURCES)), weather_df)
        cols = wx_cols + list(LAPSE_SOURCES)
        df.loc[moved, cols] = rejoined[cols].to_numpy()
        df["cell_id"] = df["cell_id"].astype(np.int32)
        print(f"[v2_data] {int(moved.sum())} cached rows now have a nearer weather cell")
    return df


def _enrich_all_frames_batched(
    frames_by_tag: dict[str, pd.DataFrame],
    weather_df: pd.DataFrame,
    host_bundle: dict,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Enrich the GBIF tables, computing remote features only for observations not enriched before.

    Strictly preserves temporal isolation: feature extraction is purely point-wise (zero cross-row stats!).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dropped: dict[str, list[str]] = {}
    if DROPPED_IDS_PATH.exists() and not force:
        dropped = json.loads(DROPPED_IDS_PATH.read_text())

    cached: dict[str, pd.DataFrame] = {}
    parts = []
    for tag, frame in frames_by_tag.items():
        p = CACHE_DIR / f"{tag}_enriched.parquet"
        seen = set(dropped.get(tag, []))
        if p.exists() and not force:
            cached[tag] = _refresh_cached_rows(pd.read_parquet(p), weather_df, host_bundle)
            # A background find of a species that is a target today shares its obs_id with the target row,
            # so "seen" is tracked per table
            seen |= set(cached[tag]["obs_id"])
        new_rows = frame[~frame["obs_id"].isin(seen)]
        print(f"[v2_data] {tag}: {len(cached.get(tag, [])):,} cached, {len(new_rows):,} new to enrich")
        if len(new_rows):
            parts.append(new_rows.assign(_batch_tag=tag))

    if parts:
        combo = pd.concat(parts, ignore_index=True)
        merged = _enrich_new_rows(combo, weather_df, host_bundle)
        # HistGBDT splits on missing values natively, so a gap in AlphaEarth is kept as NaN. A point with
        # neither an embedding nor any elevation is in the sea.
        at_sea = merged["aef_pc1"].isna() & (merged["dtm_elev"].fillna(0.0) <= 0.0)
        keep = merged["dtm_elev"].notna() & merged["humus_14d"].notna() & ~at_sea
        for tag in merged["_batch_tag"].unique():
            in_tag = merged["_batch_tag"] == tag
            dropped[tag] = sorted(set(dropped.get(tag, [])) | set(merged.loc[in_tag & ~keep, "obs_id"]))
            sub = merged[in_tag & keep].drop(columns=["_batch_tag"])
            # Append, so earlier rows keep their order (and the seeded control draws that follow it)
            if tag in cached:
                sub = pd.concat([cached[tag], sub[cached[tag].columns]], ignore_index=True)
            cached[tag] = sub.reset_index(drop=True)
        DROPPED_IDS_PATH.write_text(json.dumps(dropped))
        print(f"[v2_data] Dropped at sea / outside coverage: { {t: len(v) for t, v in dropped.items()} }")

    for tag, df in cached.items():
        _write_parquet_atomic(df, CACHE_DIR / f"{tag}_enriched.parquet")
    return cached


def _build_case_crossover_timing_dataset(
    pos_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    years_pool: list[int],
    n_year_controls: int = 4,
    week_shifts: tuple[int, ...] = (-42, -28, -14, 14, 28, 42),
    seed: int = 42,
) -> pd.DataFrame:
    """Build honest within-season Case-Crossover dataset for timing model training & evaluation!

    For EVERY observed mushroom find (site s, date d, species k):
    - Case (y=1): actual (s, d)
    - Year controls (y=0, ctrl_type='other_year'): EXACT SAME site s & same DOY in other years in `years_pool`
      -> habitat & observer location cancel mathematically; teaches weather year-quality!
    - Week-shift controls (y=0, ctrl_type='shift_week'): EXACT SAME site s & same year shifted by ±14/28/42 days
      (strictly kept inside species' active season window [season_start-14, season_end+14]!)
      -> teaches within-season moisture/temperature onset & peak without winter inflation!
    """
    rng = np.random.default_rng(seed)
    sp_bounds = {s.slug: (s.season_start_doy - 14, s.season_end_doy + 14) for s in TARGET_SPECIES}

    # Index weather table by (cell_id, date) for fast vectorized merge
    wx_cols = [
        c for c in weather_df.columns
        if c not in ("wx_x", "wx_y", "lat", "lon", "year", "doy")
    ]
    wx_lookup = weather_df[wx_cols].copy()

    # Keep only positive finds inside each species' extended active season
    pos_rows = []
    ctrl_rows = []

    for idx, row in pos_df.iterrows():
        slug = row["species_slug"]
        s_lo, s_hi = sp_bounds[slug]
        doy = int(row["doy"])
        yr = int(row["year"])
        if not (s_lo <= doy <= s_hi):
            continue

        base = {
            "case_id": int(idx),
            "species_slug": slug,
            "species_idx": SPECIES_TO_IDX[slug],
            "cell_id": int(row["cell_id"]),
            "dtm_elev": float(row["dtm_elev"]),
            "moisture_class": int(row["moisture_class"]),
            "lon": float(row["lon"]),
            "lat": float(row["lat"]),
            "x_utm33": float(row["x_utm33"]),
            "y_utm33": float(row["y_utm33"]),
            "recorded_by": str(row["recorded_by"]),
            "sample_weight": float(row["sample_weight"]),
        }
        dt0 = pd.Timestamp(row["event_date"])

        # Positive case
        pos_rows.append({**base, "date": dt0, "year": yr, "doy": doy, "label": 1, "ctrl_type": "case"})

        # 1. Other-year controls (same site, same DOY, different years in pool)
        other_yrs = [y for y in years_pool if y != yr]
        if other_yrs:
            chosen_yrs = rng.choice(other_yrs, size=min(n_year_controls, len(other_yrs)), replace=False)
            for oy in chosen_yrs:
                # Safe leap-day handling
                try:
                    dt_c = pd.Timestamp(year=int(oy), month=dt0.month, day=dt0.day)
                except ValueError:
                    dt_c = pd.Timestamp(year=int(oy), month=dt0.month, day=28)
                ctrl_rows.append({
                    **base, "date": dt_c, "year": int(oy), "doy": int(dt_c.dayofyear),
                    "label": 0, "ctrl_type": "other_year",
                })

        # 2. Within-season shifted-week controls (same site, same year, ±14/28/42 days inside active season!)
        for sh in week_shifts:
            dt_s = dt0 + pd.Timedelta(days=int(sh))
            sdoy = int(dt_s.dayofyear)
            if dt_s.year == yr and (s_lo <= sdoy <= s_hi):
                ctrl_rows.append({
                    **base, "date": dt_s, "year": yr, "doy": sdoy,
                    "label": 0, "ctrl_type": "shift_week",
                })

    full = pd.DataFrame(pos_rows + ctrl_rows)
    merged = full.merge(wx_lookup, on=["cell_id", "date"], how="left")
    elev_diff = (merged["dtm_elev"] - merged["wx_alt"]).fillna(0.0)
    merged["tm_lapse_7d"] = (merged["tm_7d"] - 0.0065 * elev_diff).astype(np.float32)
    merged["tm_lapse_14d"] = (merged["tm_14d"] - 0.0065 * elev_diff).astype(np.float32)
    merged["tm_lapse_21d"] = (merged["tm_21d"] - 0.0065 * elev_diff).astype(np.float32)
    merged["tm_min_lapse_7d"] = (merged["tm_min_7d"] - 0.0065 * elev_diff).astype(np.float32)
    merged["tm_min_lapse_14d"] = (merged["tm_min_14d"] - 0.0065 * elev_diff).astype(np.float32)
    merged = merged[merged["humus_14d"].notna()].reset_index(drop=True)
    return merged


def _case_crossover_concordance(cc_df: pd.DataFrame, scores: np.ndarray, ctrl_type: str) -> tuple[float, int]:
    """Fraction of positive finds ranked strictly higher than their matched site controls!

    Random / uninformative model = 0.500. Directly tests year-quality and week-shift skill
    with ZERO confounding from habitat or observer location!
    """
    df = cc_df[["case_id", "label", "ctrl_type"]].copy()
    df["score"] = scores
    pos_s = df[df["label"] == 1].set_index("case_id")["score"]
    ctrl = df[df["ctrl_type"] == ctrl_type]
    if ctrl.empty:
        return float("nan"), 0
    matched_pos = pos_s.reindex(ctrl["case_id"]).to_numpy()
    ctrl_scores = ctrl["score"].to_numpy()
    valid = ~np.isnan(matched_pos)
    if not np.any(valid):
        return float("nan"), 0
    wins = (matched_pos[valid] > ctrl_scores[valid]).astype(float) + 0.5 * (matched_pos[valid] == ctrl_scores[valid]).astype(float)
    return float(np.mean(wins)), int(np.sum(valid))


def _timing_concordances(cc_df: pd.DataFrame, scores: np.ndarray) -> dict:
    """Year and week concordance for a subset; None when it has too few finds to mean anything."""
    n_finds = int(cc_df["label"].sum())
    if n_finds < NORTH_VALIDATION_MIN_FINDS:
        return {"n_finds": n_finds, "year": None, "week": None}
    return {
        "n_finds": n_finds,
        "year": _nan_to_none(_case_crossover_concordance(cc_df, scores, "other_year")[0], 3),
        "week": _nan_to_none(_case_crossover_concordance(cc_df, scores, "shift_week")[0], 3),
    }


def _fit_unweighted_gbdt(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None = None,
    categorical_features: list[str] | None = None,
    monotonic_cst: list[int] | None = None,
    max_iter: int = 220,
    max_depth: int = 4,
    max_leaf_nodes: int = 15,
    min_samples_leaf: int = 25,
    learning_rate: float = 0.04,
    l2_regularization: float = 5.0,
    seed: int = 42,
) -> HistGradientBoostingClassifier:
    """Fit a PROPERLY UNWEIGHTED GBDT (no class_weight='balanced' -> log-odds = relative log-intensity!)."""
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_features=0.75,
        categorical_features=categorical_features,
        monotonic_cst=monotonic_cst,
        random_state=seed,
    )
    clf.fit(X, y, sample_weight=w)
    return clf


def _habitat_monotonic_constraints(cols: list[str]) -> list[int]:
    """Mild ecologically grounded monotonic constraints (clearcuts reduce mycorrhizal fungi!)."""
    cst = []
    for c in cols:
        if c == "had_clearcut_before_obs":
            cst.append(-1)
        else:
            cst.append(0)
    return cst


def _is_agder(d: pd.DataFrame) -> np.ndarray:
    west, south, east, north = AGDER_TRANSFER_BBOX
    return (d["lon"].between(west, east) & d["lat"].between(south, north)).to_numpy()


def _is_north(d: pd.DataFrame) -> np.ndarray:
    return (d["lat"] >= NORTH_VALIDATION_MIN_LAT).to_numpy()


def _block_ids(d: pd.DataFrame, size_m: int) -> np.ndarray:
    return ((d["x_utm33"] // size_m).astype(int).astype(str) + "_" + (d["y_utm33"] // size_m).astype(int).astype(str)).to_numpy()


def _nan_to_none(v: float, digits: int) -> float | None:
    return None if np.isnan(v) else round(float(v), digits)


def _json_safe(obj: object) -> object:
    """NaN is not valid JSON; undefined metrics become null."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return None if isinstance(obj, float) and np.isnan(obj) else obj


def _score_subset(y: np.ndarray, scores: np.ndarray, blocks: np.ndarray) -> dict:
    """AUC, 95% block-bootstrap CI and top-decile lift among the given rows only."""
    auc, lo, hi = _block_bootstrap_auc_ci(y, scores, blocks)
    return {
        "n_pos": int(y.sum()),
        "n_bg": int((y == 0).sum()),
        "auc": _nan_to_none(auc, 3),
        "ci95": [_nan_to_none(lo, 3), _nan_to_none(hi, 3)],
        "top_decile_lift": _nan_to_none(_top_decile_lift(y, scores), 2),
    }


def _northern_habitat_validation(
    hab_all: pd.DataFrame, y_all: np.ndarray, w_all: np.ndarray, oof: np.ndarray, blocks: np.ndarray
) -> dict:
    """Skill inside Northern Norway, against northern background only.

    `pooled_cv`: out-of-fold scores of the all-Norway model (20 km spatial blocks).
    `zero_shot`: a model that never saw anything north of 65.5 N. The difference is what the northern
    training data adds.
    """
    north = _is_north(hab_all)
    n_pos = int(y_all[north].sum())
    if n_pos < NORTH_VALIDATION_MIN_FINDS:
        return {"n_pos": n_pos, "skipped": f"fewer than {NORTH_VALIDATION_MIN_FINDS} northern finds"}
    clf = _fit_unweighted_gbdt(
        hab_all.loc[~north, HABITAT_V2_FEATURES], y_all[~north], w_all[~north],
        categorical_features=["moisture_class"],
        monotonic_cst=_habitat_monotonic_constraints(HABITAT_V2_FEATURES),
        max_iter=180, max_depth=4, max_leaf_nodes=14, min_samples_leaf=25,
    )
    zero_shot = _logit(clf.predict_proba(hab_all.loc[north, HABITAT_V2_FEATURES])[:, 1])
    return {
        "n_pos": n_pos,
        "pooled_cv": _score_subset(y_all[north], oof[north], blocks[north]),
        "zero_shot": _score_subset(y_all[north], zero_shot, blocks[north]),
    }


def _train_species_habitat(sp: SpeciesConfig, sp_pos: pd.DataFrame, bg_hab: pd.DataFrame) -> tuple[dict, dict, str]:
    """Validate and fit one habitat model. Returns (production entry, report entry, log text)."""
    log: list[str] = []
    log.append(f"\n{'='*70}\n[v2 Habitat] {sp.norwegian_name} ({sp.scientific_name})\n{'='*70}")
    sp_pos = sp_pos.copy()
    sp_pos["label"] = 1

    hab_all = pd.concat([sp_pos, bg_hab], ignore_index=True)
    # 20 km geographic blocks + observer groups for honest generalization CV!
    blocks_20km = _block_ids(hab_all, 20000)
    obs_groups = hab_all["recorded_by"].fillna("unknown").to_numpy()
    y_all = hab_all["label"].to_numpy()
    w_all = hab_all["sample_weight"].to_numpy()

    # Ablation across feature tiers using 20 km spatial-block CV
    ablation = {}
    for tier_name, cols in [
        ("terrain_geology_naturskog", HABITAT_BASE_FEATURES),
        ("plus_dtw_losmasser", HABITAT_BASE_FEATURES + HABITAT_DTW_SOIL_FEATURES),
        ("full_v2_with_alphaearth_hosts", HABITAT_V2_FEATURES),
    ]:
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(hab_all), dtype=np.float64)
        cat_cols = ["moisture_class"] if "moisture_class" in cols else None
        for tr, va in gkf.split(hab_all, y_all, groups=blocks_20km):
            clf = _fit_unweighted_gbdt(
                hab_all.iloc[tr][cols], y_all[tr], w_all[tr],
                categorical_features=cat_cols,
                monotonic_cst=_habitat_monotonic_constraints(cols),
                max_iter=180, max_depth=4, max_leaf_nodes=14, min_samples_leaf=25,
            )
            oof[va] = _logit(clf.predict_proba(hab_all.iloc[va][cols])[:, 1])
        auc, lo, hi = _block_bootstrap_auc_ci(y_all, oof, blocks_20km)
        lift = _top_decile_lift(y_all, oof)
        ablation[tier_name] = {
            "spatial_20km_cv_auc": round(auc, 3),
            "ci95": [round(lo, 3), round(hi, 3)],
            "top_decile_lift": round(lift, 2),
        }
        log.append(
            f"  [20km Spatial CV] {tier_name:30s} | AUC={auc:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"Top-10% lift={lift:.2f}x"
        )

    # `oof` now holds the out-of-fold scores of the last tier (full v2)
    south = (hab_all["lat"] < NORTH_VALIDATION_MIN_LAT).to_numpy()
    south_cv = _score_subset(y_all[south], oof[south], blocks_20km[south])
    north_report = _northern_habitat_validation(hab_all, y_all, w_all, oof, blocks_20km)
    if "skipped" in north_report:
        log.append(f"  [NORTHERN NORWAY (n={north_report['n_pos']:3d})] skipped: {north_report['skipped']}")
    else:
        for kind in ("pooled_cv", "zero_shot"):
            r = north_report[kind]
            log.append(
                f"  [NORTHERN NORWAY {kind:9s} (n={r['n_pos']:3d})]   | AUC={r['auc']} {r['ci95']} | "
                f"Top-10% lift={r['top_decile_lift']}x"
            )

    # Observer-grouped CV on full v2 features (guarantees zero shared collectors between train & val!)
    gkf_obs = GroupKFold(n_splits=5)
    oof_obs = np.zeros(len(hab_all), dtype=np.float64)
    for tr, va in gkf_obs.split(hab_all, y_all, groups=obs_groups):
        clf = _fit_unweighted_gbdt(
            hab_all.iloc[tr][HABITAT_V2_FEATURES], y_all[tr], w_all[tr],
            categorical_features=["moisture_class"],
            monotonic_cst=_habitat_monotonic_constraints(HABITAT_V2_FEATURES),
            max_iter=180, max_depth=4, max_leaf_nodes=14, min_samples_leaf=25,
        )
        oof_obs[va] = _logit(clf.predict_proba(hab_all.iloc[va][HABITAT_V2_FEATURES])[:, 1])
    obs_auc, obs_lo, obs_hi = _block_bootstrap_auc_ci(y_all, oof_obs, obs_groups)
    log.append(f"  [Observer-Grouped CV] full_v2                  | AUC={obs_auc:.3f} [{obs_lo:.3f}, {obs_hi:.3f}]")

    # ZERO-SHOT TRANSFER TO EAST-AGDER / SØNDELED (Train strictly EXCLUDING Agder -> Test on Agder!)
    ag_mask = _is_agder(hab_all)
    tr_no_ag = ~ag_mask
    n_ag_pos = int(y_all[ag_mask].sum())
    if n_ag_pos >= 15 and int((y_all[ag_mask] == 0).sum()) >= 30:
        clf_no_ag = _fit_unweighted_gbdt(
            hab_all.iloc[tr_no_ag][HABITAT_V2_FEATURES], y_all[tr_no_ag], w_all[tr_no_ag],
            categorical_features=["moisture_class"],
            monotonic_cst=_habitat_monotonic_constraints(HABITAT_V2_FEATURES),
            max_iter=180, max_depth=4, max_leaf_nodes=14, min_samples_leaf=25,
        )
        ag_scores = _logit(clf_no_ag.predict_proba(hab_all.iloc[ag_mask][HABITAT_V2_FEATURES])[:, 1])
        ag_blocks = _block_ids(hab_all.iloc[ag_mask], 5000)
        ag_auc, ag_lo, ag_hi = _block_bootstrap_auc_ci(y_all[ag_mask], ag_scores, ag_blocks)
        ag_lift = _top_decile_lift(y_all[ag_mask], ag_scores)
        log.append(
            f"  [ZERO-SHOT SØNDELED/AGDER (n={n_ag_pos:3d})]         | AUC={ag_auc:.3f} [{ag_lo:.3f}, {ag_hi:.3f}] | "
            f"Top-10% lift={ag_lift:.2f}x"
        )
    else:
        ag_auc, ag_lo, ag_hi, ag_lift = float("nan"), float("nan"), float("nan"), float("nan")

    # Fit frozen v2 production habitat model on ALL 2017-2025 data (2026 strictly untouched!)
    prod_clf = _fit_unweighted_gbdt(
        hab_all[HABITAT_V2_FEATURES], y_all, w_all,
        categorical_features=["moisture_class"],
        monotonic_cst=_habitat_monotonic_constraints(HABITAT_V2_FEATURES),
        max_iter=200, max_depth=4, max_leaf_nodes=15, min_samples_leaf=25,
    )
    # Center log-odds at median background forest so h(s)=0 represents typical Norwegian forest!
    bg_logits = _logit(prod_clf.predict_proba(bg_hab[HABITAT_V2_FEATURES])[:, 1])
    bg_median = float(np.median(bg_logits))
    bg_percentiles = np.percentile(bg_logits, np.linspace(0, 100, 101)).astype(np.float32)

    # Out-of-sample permutation importance on 2024-2025 temporal split
    tr_t = hab_all["year"] <= TRAIN_END_YEAR
    va_t = hab_all["year"] > TRAIN_END_YEAR
    clf_t = _fit_unweighted_gbdt(
        hab_all.loc[tr_t, HABITAT_V2_FEATURES], y_all[tr_t], w_all[tr_t],
        categorical_features=["moisture_class"],
        monotonic_cst=_habitat_monotonic_constraints(HABITAT_V2_FEATURES),
        max_iter=180, max_depth=4, max_leaf_nodes=14, min_samples_leaf=25,
    )
    perm = permutation_importance(
        clf_t, hab_all.loc[va_t, HABITAT_V2_FEATURES], y_all[va_t],
        scoring="roc_auc", n_repeats=5, random_state=42,
    )
    top_feats = [
        {"feature": c, "auc_drop": round(float(m), 4)}
        for c, m in sorted(zip(HABITAT_V2_FEATURES, perm.importances_mean), key=lambda x: x[1], reverse=True)[:8]
        if m > 0.0005
    ]
    log.append("  [Top drivers (2024-25 perm)]: " + ", ".join(f"{x['feature']} (+{x['auc_drop']:.3f})" for x in top_feats[:6]))

    production = {
        "model": prod_clf,
        "features": HABITAT_V2_FEATURES,
        "bg_logit_median": bg_median,
        "bg_logit_percentiles": bg_percentiles,  # Maps raw log-odds -> exact 0..100 Norwegian forest percentile!
        "n_train_pos": int(len(sp_pos)),
    }
    report_entry = {
        "norwegian_name": sp.norwegian_name,
        "scientific_name": sp.scientific_name,
        "n_pos_2017_2025": int(len(sp_pos)),
        "ablation": ablation,
        "observer_grouped_cv_auc": round(obs_auc, 3),
        "observer_grouped_ci95": [round(obs_lo, 3), round(obs_hi, 3)],
        "zero_shot_agder_transfer": {
            "n_pos": n_ag_pos,
            "auc": _nan_to_none(ag_auc, 3),
            "ci95": [_nan_to_none(ag_lo, 3), _nan_to_none(ag_hi, 3)],
            "top_decile_lift": _nan_to_none(ag_lift, 2),
        },
        "south_of_65_5_cv": south_cv,
        "northern_norway": north_report,
        "top_habitat_drivers": top_feats,
    }
    return production, report_entry, "\n".join(log)


def train_and_evaluate_v2(force_enrich: bool = False) -> dict:
    """Run the full Soppsted v2 national training, zero-shot Agder transfer, and frozen 2026 evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train/load AlphaEarth Norwegian Host-Tree Classifier (Eik/Bøk/Hassel/Bjørk/Gran/Furu)
    host_bundle = train_host_tree_classifier()

    # 2. Load national weather (2016-2026 unified 2-layer soil bucket + climate-relative phenology)
    wx_path = PROCESSED_DIR / "national" / "weather" / f"nve_national_features_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"
    weather_df = pd.read_parquet(wx_path)

    # 3. Single-pass point-wise enrichment for all 4 tables (2026 rows stay strictly quarantined from training!)
    gbif_dir = RAW_DIR / "gbif_v2"
    enriched = _enrich_all_frames_batched(
        {
            "targets_2017_2025": pd.read_parquet(gbif_dir / "targets_2017_2025.parquet"),
            "terrestrial_bg_2017_2025": pd.read_parquet(gbif_dir / "terrestrial_bg_2017_2025.parquet"),
            "prospective_2026_FROZEN": pd.read_parquet(gbif_dir / "targets_2026_FROZEN.parquet"),
            "bg_2026_FROZEN": pd.read_parquet(gbif_dir / "terrestrial_bg_2026_FROZEN.parquet"),
        },
        weather_df,
        host_bundle,
        force=force_enrich,
    )
    targets_df = enriched["targets_2017_2025"]
    bg_df = drop_target_species(enriched["terrestrial_bg_2017_2025"])
    p26_df = enriched["prospective_2026_FROZEN"]
    bg26_df = drop_target_species(enriched["bg_2026_FROZEN"])

    # Verify our fixed terrestrial background quality (no polypores, full Sep-Nov coverage!)
    bg_month_dist = bg_df["month"].value_counts().sort_index().to_dict()
    bg_kalk_dist = (bg_df["ngu_kalk"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
    print(f"[v2] Clean terrestrial BG (n={len(bg_df):,}) | month dist={bg_month_dist}")
    print(f"[v2] Clean terrestrial BG kalk dist (%)={bg_kalk_dist}")

    # =================== PART A: HABITAT MODELS (h_k(s)) ===================
    hab_report: dict = {}
    prod_habitat_models: dict[str, dict] = {}

    # Deduplicate background spatially to 128m cells for habitat modeling (prevents hotspot repetition)
    bg_hab = bg_df.copy()
    bg_hab["cell_128m"] = (
        (bg_hab["x_utm33"] // 128).astype(int).astype(str) + "_" + (bg_hab["y_utm33"] // 128).astype(int).astype(str)
    )
    bg_hab = bg_hab.drop_duplicates(subset=["cell_128m", "recorded_by"]).copy()
    bg_hab["label"] = 0

    results = Parallel(n_jobs=min(4, len(TARGET_SPECIES)))(
        delayed(_train_species_habitat)(sp, targets_df[targets_df["species_slug"] == sp.slug], bg_hab)
        for sp in TARGET_SPECIES
    )
    for sp, (production, report_entry, log) in zip(TARGET_SPECIES, results):
        print(log)
        prod_habitat_models[sp.slug] = production
        hab_report[sp.slug] = report_entry

    # =================== PART B: POOLED MULTI-SPECIES TIMING MODEL (g_k) ===================
    print(f"\n{'='*70}\n[v2 Timing] Pooled Multi-Species Case-Crossover Timing Model ({len(TARGET_SPECIES)} species)\n{'='*70}")
    train_years = list(range(DATA_START_YEAR, TRAIN_END_YEAR + 1))
    all_dev_years = list(range(DATA_START_YEAR, DATA_END_YEAR + 1))

    cc_train = _build_case_crossover_timing_dataset(
        targets_df[targets_df["year"] <= TRAIN_END_YEAR], weather_df, train_years
    )
    cc_val = _build_case_crossover_timing_dataset(
        targets_df[targets_df["year"] > TRAIN_END_YEAR], weather_df, all_dev_years
    )
    cc_all_dev = _build_case_crossover_timing_dataset(targets_df, weather_df, all_dev_years)

    # Compare Phenology-only baseline vs Full Weather+Phenology+MoistureClass pooled model!
    clf_pheno_val = _fit_unweighted_gbdt(
        cc_train[TIMING_PHENO_ONLY_FEATURES], cc_train["label"].to_numpy(), cc_train["sample_weight"].to_numpy(),
        categorical_features=["species_idx"],
        max_iter=150, max_depth=4, max_leaf_nodes=12, min_samples_leaf=30,
    )
    clf_timing_val = _fit_unweighted_gbdt(
        cc_train[TIMING_V2_FEATURES], cc_train["label"].to_numpy(), cc_train["sample_weight"].to_numpy(),
        categorical_features=["species_idx", "moisture_class"],
        max_iter=260, max_depth=5, max_leaf_nodes=20, min_samples_leaf=35,
    )

    # Zero-shot timing transfer to East-Agder / Søndeled (train strictly without Agder!)
    tr_cc_no_ag = cc_all_dev[~_is_agder(cc_all_dev)]
    va_cc_ag = cc_all_dev[_is_agder(cc_all_dev)]
    clf_timing_no_ag = _fit_unweighted_gbdt(
        tr_cc_no_ag[TIMING_V2_FEATURES], tr_cc_no_ag["label"].to_numpy(), tr_cc_no_ag["sample_weight"].to_numpy(),
        categorical_features=["species_idx", "moisture_class"],
        max_iter=240, max_depth=5, max_leaf_nodes=20, min_samples_leaf=35,
    )

    val_scores_pheno = _logit(clf_pheno_val.predict_proba(cc_val[TIMING_PHENO_ONLY_FEATURES])[:, 1])
    val_scores_full = _logit(clf_timing_val.predict_proba(cc_val[TIMING_V2_FEATURES])[:, 1])
    ag_scores_timing = _logit(clf_timing_no_ag.predict_proba(va_cc_ag[TIMING_V2_FEATURES])[:, 1])

    # Zero-shot timing for Northern Norway (train strictly south of 65.5 N, test on all northern finds)
    north_cc = _is_north(cc_all_dev)
    clf_timing_no_north = _fit_unweighted_gbdt(
        cc_all_dev.loc[~north_cc, TIMING_V2_FEATURES], cc_all_dev.loc[~north_cc, "label"].to_numpy(),
        cc_all_dev.loc[~north_cc, "sample_weight"].to_numpy(),
        categorical_features=["species_idx", "moisture_class"],
        max_iter=240, max_depth=5, max_leaf_nodes=20, min_samples_leaf=35,
    )
    va_cc_north = cc_all_dev[north_cc].reset_index(drop=True)
    north_scores_zero_shot = _logit(clf_timing_no_north.predict_proba(va_cc_north[TIMING_V2_FEATURES])[:, 1])
    val_north = _is_north(cc_val)
    north_timing: dict = {
        "all_species": {
            "zero_shot_2017_2025": _timing_concordances(va_cc_north, north_scores_zero_shot),
            "pooled_model_2024_2025": _timing_concordances(cc_val[val_north], val_scores_full[val_north]),
        }
    }
    for sp in TARGET_SPECIES:
        zs = (va_cc_north["species_slug"] == sp.slug).to_numpy()
        pm = val_north & (cc_val["species_slug"] == sp.slug).to_numpy()
        north_timing[sp.slug] = {
            "zero_shot_2017_2025": _timing_concordances(va_cc_north[zs], north_scores_zero_shot[zs]),
            "pooled_model_2024_2025": _timing_concordances(cc_val[pm], val_scores_full[pm]),
        }
    for name, r in north_timing.items():
        print(f"  [NORTH TIMING] {name:18s} zero-shot={r['zero_shot_2017_2025']} | 2024-25={r['pooled_model_2024_2025']}")

    timing_report: dict = {}
    for sp in TARGET_SPECIES:
        m = (cc_val["species_slug"] == sp.slug).to_numpy()
        sub = cc_val[m].reset_index(drop=True)
        sc_p = val_scores_pheno[m]
        sc_f = val_scores_full[m]

        # Honest within-season AUC (only in-season shifted controls + other years!)
        auc_p = float(roc_auc_score(sub["label"], sc_p)) if sub["label"].nunique() == 2 else float("nan")
        auc_f = float(roc_auc_score(sub["label"], sc_f)) if sub["label"].nunique() == 2 else float("nan")

        # Case-crossover concordances (random = 0.500!)
        yr_conc_p, n_yr = _case_crossover_concordance(sub, sc_p, "other_year")
        yr_conc_f, _ = _case_crossover_concordance(sub, sc_f, "other_year")
        wk_conc_p, n_wk = _case_crossover_concordance(sub, sc_p, "shift_week")
        wk_conc_f, _ = _case_crossover_concordance(sub, sc_f, "shift_week")

        # Zero-shot Agder timing transfer
        m_ag = (va_cc_ag["species_slug"] == sp.slug).to_numpy()
        if m_ag.sum() > 20:
            sub_ag = va_cc_ag[m_ag].reset_index(drop=True)
            ag_yr_c, _ = _case_crossover_concordance(sub_ag, ag_scores_timing[m_ag], "other_year")
            ag_wk_c, _ = _case_crossover_concordance(sub_ag, ag_scores_timing[m_ag], "shift_week")
        else:
            ag_yr_c, ag_wk_c = float("nan"), float("nan")

        timing_report[sp.slug] = {
            "in_season_auc_pheno_only": round(auc_p, 3),
            "in_season_auc_full_v2": round(auc_f, 3),
            "year_quality_concordance_pheno": round(yr_conc_p, 3),
            "year_quality_concordance_full": round(yr_conc_f, 3),
            "week_shift_concordance_pheno": round(wk_conc_p, 3),
            "week_shift_concordance_full": round(wk_conc_f, 3),
            "zero_shot_agder_year_concordance": round(ag_yr_c, 3),
            "zero_shot_agder_week_concordance": round(ag_wk_c, 3),
        }
        print(
            f"  {sp.norwegian_name:18s} | In-Season AUC: {auc_p:.3f}->{auc_f:.3f} | "
            f"Year-Quality: {yr_conc_f:.3f} (rand=0.50) | "
            f"Week-Shift: {wk_conc_p:.3f}->{wk_conc_f:.3f} | "
            f"Agder Transfer (yr/wk): {ag_yr_c:.2f}/{ag_wk_c:.2f}"
        )

    # Fit FINAL FROZEN v2 pooled timing model on ALL 2017-2025 development data!
    prod_timing_clf = _fit_unweighted_gbdt(
        cc_all_dev[TIMING_V2_FEATURES], cc_all_dev["label"].to_numpy(), cc_all_dev["sample_weight"].to_numpy(),
        categorical_features=["species_idx", "moisture_class"],
        max_iter=280, max_depth=5, max_leaf_nodes=20, min_samples_leaf=35,
    )
    # Calibrate per-species median in-season log-intensity so exp(g - baseline) = "x normal for season"!
    in_season_baselines: dict[str, float] = {}
    all_ctrl = cc_all_dev[cc_all_dev["label"] == 0]
    ctrl_logits = _logit(prod_timing_clf.predict_proba(all_ctrl[TIMING_V2_FEATURES])[:, 1])
    for sp in TARGET_SPECIES:
        m = (all_ctrl["species_slug"] == sp.slug).to_numpy()
        in_season_baselines[sp.slug] = float(np.median(ctrl_logits[m])) if np.any(m) else 0.0

    # Permutation importance on pooled timing model
    t_perm = permutation_importance(
        clf_timing_val, cc_val[TIMING_V2_FEATURES], cc_val["label"].to_numpy(),
        scoring="roc_auc", n_repeats=4, random_state=42, n_jobs=-1,
    )
    top_timing_drivers = [
        {"feature": c, "auc_drop": round(float(m), 4)}
        for c, m in sorted(zip(TIMING_V2_FEATURES, t_perm.importances_mean), key=lambda x: x[1], reverse=True)[:12]
        if m > 0.0005
    ]
    print("\n  [Top timing drivers (2024-25 perm)]:", ", ".join(f"{x['feature']} (+{x['auc_drop']:.3f})" for x in top_timing_drivers[:8]))

    # Save FROZEN v2 production bundle BEFORE evaluating 2026!
    v2_bundle = {
        "version": "2.0",
        "train_years": [DATA_START_YEAR, DATA_END_YEAR],
        "train_bbox_wgs84": list(NATIONAL_TRAIN_BBOX),
        "species": [asdict(s) for s in TARGET_SPECIES],
        "habitat_models": prod_habitat_models,
        "timing_model": prod_timing_clf,
        "timing_features": TIMING_V2_FEATURES,
        "in_season_baselines": in_season_baselines,
        "host_classifier_metrics": {
            "spatial_cv_accuracy": host_bundle["spatial_cv_accuracy"],
            "spatial_cv_auc": host_bundle["spatial_cv_auc"],
            "north_spatial_cv_auc": host_bundle["north_spatial_cv_auc"],
            "n_trees": host_bundle["n_trees"],
            "n_trees_north": host_bundle["n_trees_north"],
            "model_id": host_bundle["model_id"],
        },
    }
    bundle_path = MODELS_DIR / "soppsted_v2_frozen.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(v2_bundle, f)
    print(f"\n[v2] FROZEN production model bundle saved -> {bundle_path}")

    # =================== PART C: UNTOUCHED 2026 PROSPECTIVE EVALUATION ===================
    print(f"\n{'='*70}\n[v2 FROZEN 2026 PROSPECTIVE TEST] Evaluating untouched 2026 season ONCE!\n{'='*70}")
    cc_2026 = _build_case_crossover_timing_dataset(p26_df, weather_df, all_dev_years + [PROSPECTIVE_YEAR])
    p26_timing_scores = _logit(prod_timing_clf.predict_proba(cc_2026[TIMING_V2_FEATURES])[:, 1])

    prospective_2026: dict = {}
    for sp in TARGET_SPECIES:
        sp26 = p26_df[p26_df["species_slug"] == sp.slug].copy()
        sp26["label"] = 1
        b26 = bg26_df.copy()
        b26["label"] = 0
        eval26 = pd.concat([sp26, b26], ignore_index=True)

        hm = prod_habitat_models[sp.slug]
        h_scores = _logit(hm["model"].predict_proba(eval26[hm["features"]])[:, 1])
        blk26 = _block_ids(eval26, 15000)
        h_auc, h_lo, h_hi = _block_bootstrap_auc_ci(eval26["label"].to_numpy(), h_scores, blk26)
        h_lift = _top_decile_lift(eval26["label"].to_numpy(), h_scores)

        m26 = (cc_2026["species_slug"] == sp.slug).to_numpy()
        sub26 = cc_2026[m26].reset_index(drop=True)
        yr26, _ = _case_crossover_concordance(sub26, p26_timing_scores[m26], "other_year")
        wk26, _ = _case_crossover_concordance(sub26, p26_timing_scores[m26], "shift_week")

        n26 = _is_north(eval26)
        y26 = eval26["label"].to_numpy()
        n_north26 = int(y26[n26].sum())
        north26: dict = {"n_pos": n_north26}
        if n_north26 >= NORTH_VALIDATION_MIN_FINDS:
            tm_n = m26 & _is_north(cc_2026)
            north26 = {
                "habitat": _score_subset(y26[n26], h_scores[n26], blk26[n26]),
                "timing": _timing_concordances(cc_2026[tm_n], p26_timing_scores[tm_n]),
            }

        prospective_2026[sp.slug] = {
            "northern_norway": north26,
            "n_2026_finds": int(len(sp26)),
            "habitat_auc": round(h_auc, 3),
            "habitat_ci95": [round(h_lo, 3), round(h_hi, 3)],
            "habitat_top_decile_lift": round(h_lift, 2),
            "timing_year_concordance": round(yr26, 3),
            "timing_week_concordance": round(wk26, 3),
        }
        print(
            f"  [2026 FROZEN] {sp.norwegian_name:18s} (n={len(sp26):3d}) | "
            f"Habitat AUC={h_auc:.3f} [{h_lo:.3f}, {h_hi:.3f}] (Top-10%={h_lift:.2f}x) | "
            f"Timing yr={yr26:.3f}, wk={wk26:.3f}"
        )

    def _region_counts(d: pd.DataFrame) -> dict[str, int]:
        return {
            "total": int(len(d)),
            "north_sector_lat_ge_64_2": int((d["lat"] >= NORTH_SECTOR_LAT[0]).sum()),
            "northern_norway_lat_ge_65_5": int(_is_north(d).sum()),
            "alphaearth_missing": int(d["aef_pc1"].isna().sum()),
        }

    report = {
        "version": "2.0",
        "extent_wgs84": list(NATIONAL_TRAIN_BBOX),
        "record_counts": {
            "targets_2017_2025": _region_counts(targets_df),
            "background_2017_2025": _region_counts(bg_df),
            "targets_2026": _region_counts(p26_df),
            "background_2026": _region_counts(bg26_df),
            "weather_cells": int(weather_df["cell_id"].nunique()),
        },
        "n_targets_2017_2025": int(len(targets_df)),
        "n_terrestrial_bg_2017_2025": int(len(bg_df)),
        "bg_month_distribution": {str(k): int(v) for k, v in bg_month_dist.items()},
        "bg_kalk_distribution_pct": {str(k): float(v) for k, v in bg_kalk_dist.items()},
        "host_classifier": v2_bundle["host_classifier_metrics"],
        "habitat": hab_report,
        "timing_2024_2025": timing_report,
        "timing_northern_norway": north_timing,
        "top_timing_drivers": top_timing_drivers,
        "prospective_2026_frozen": prospective_2026,
    }
    rep_path = OUTPUT_DIR / "backtest_report_v2.json"
    with rep_path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\n[v2] Full v2 evaluation report saved -> {rep_path}")
    return report


def load_v2_bundle() -> dict:
    path = MODELS_DIR / "soppsted_v2_frozen.pkl"
    if not path.exists():
        raise FileNotFoundError(f"v2 model not found at {path}. Run `soppsted train` first.")
    with path.open("rb") as f:
        return pickle.load(f)
