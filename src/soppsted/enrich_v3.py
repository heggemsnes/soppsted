"""Enriched v3 datasets: weather with frozen normals, terrain, soil, AlphaEarth and SR16 for every v3 observation.

    uv run python -m soppsted.enrich_v3

Reads the raw tables from `soppsted.ingest.gbif_v3` and writes everything to `outputs/datasets_v3/`. Nothing in
`outputs/datasets_v2/` or `outputs/models/` is written to, and the host tree classifier is loaded, never trained.

- Weather: normals are fitted once on 2016-2025 and frozen. The same normals go to the pickle that training and the live
  forecast use, to the daily table, and to `weather_cell_normals.json`.
- Point-wise columns are copied from the v2 datasets where the observation has the same id, coordinates and year there.
  The rest are sampled as in `model_v2._enrich_new_rows`. Host tree and PCA columns are derived for every row.
- v2 sampled its southern rows before `assign_points_to_tiles` existed, and took the first AlphaEarth tile whose lon/lat
  box held the point. Embeddings from rows where that is another tile than the right one are sampled again.
- Rows that v2's rule puts at sea or outside coverage are dropped. Rows without usable SR16 are kept with `sr16_dropped`
  set, since the arms without SR16 can still use them.

What was downloaded is kept in `_ckpt_aef.npz` and `_ckpt_dtw.npy`, so a run that stops continues where it was, and a
second run downloads nothing.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from soppsted.config import NORTH_VALIDATION_MIN_LAT, OUTPUT_DIR, PROCESSED_DIR, PROSPECTIVE_YEAR
from soppsted.hydrology import (
    NORMAL_REF_YEARS,
    CellNormals,
    classify_moisture_response,
    compute_hydrology_features,
    fit_cell_weather_normals,
)
from soppsted.ingest.alphaearth import (
    HOST_MODEL_PATH,
    _ensure_index,
    assign_points_to_tiles,
    sample_alphaearth_points,
    transform_embeddings_to_features,
)
from soppsted.ingest.dtw_losmasser import sample_dtw_points_national, sample_geology_and_losmasser_points
from soppsted.ingest.national_geo import sample_national_dtm_and_naturskog
from soppsted.model_v2 import (
    HABITAT_ALPHAEARTH_HOST_FEATURES,
    HABITAT_BASE_FEATURES,
    HABITAT_DTW_SOIL_FEATURES,
    SPECIES_TO_IDX,
    _attach_weather,
    _write_parquet_atomic,
)
from soppsted.sr16_stats import HABITAT_SR16_FEATURES, sr16_window_stats_points
from soppsted.timing_export import export_weather_cell_normals
from soppsted.timing_v3 import TIMING_SEASON_FEATURES, TIMING_WEATHER_V3_FEATURES

V2_DIR = OUTPUT_DIR / "datasets_v2"
V3_DIR = OUTPUT_DIR / "datasets_v3"
WEATHER_RAW = PROCESSED_DIR / "national" / "weather" / "nve_national_raw_2016_2026.parquet"

WEATHER_PATH = V3_DIR / "weather_national_v3.parquet"
NORMALS_PATH = V3_DIR / "weather_normals_v3.pkl"
NORMALS_JSON_PATH = V3_DIR / "weather_cell_normals.json"
EMBEDDING_STORE = V3_DIR / "aef_embeddings_by_obs.npz"
AEF_CHECKPOINT = V3_DIR / "_ckpt_aef.npz"
DTW_CHECKPOINT = V3_DIR / "_ckpt_dtw.npy"
AUDIT_PATH = V3_DIR / "enrich_v3_audit.json"
WRONG_TILE_PATH = V3_DIR / "aef_v2_wrong_tile_obs.parquet"  # found by comparing v2 embeddings with new samples

TABLES = ("targets_2017_2025", "terrestrial_bg_2017_2025", "prospective_2026", "bg_2026")
V2_TABLES = ("targets_2017_2025", "terrestrial_bg_2017_2025", "prospective_2026_FROZEN", "bg_2026_FROZEN")
V2_SR16_SIDECARS = {"targets_2017_2025": "v2_targets_sr16", "terrestrial_bg_2017_2025": "v2_bg_sr16"}

N_WEATHER_CELLS = 626
SAMPLE_BATCH = 2000
AEF_WORKERS = 32
# `sample_alphaearth_points` uses the file of one year for each of the periods before, between and after these years
AEF_EPOCH_STARTS = (2020, 2024)
AEF_EPOCH_YEARS = (2018, 2022, 2024)
MATCH_TOLERANCE_M = 1e-3

# Columns that depend on the place and year of the observation alone, in v2's order
SPATIAL_COLUMNS = (
    "nibio_dtw_cm", "log1p_dtw",
    "ngu_kalk", "soil_group", "soil_thin_rock", "soil_moraine", "soil_sand_gravel", "soil_marine_clay", "soil_peat_bog",
    "soil_infiltration",
    "dtm_eastness", "dtm_elev", "dtm_northness", "dtm_slope", "dtm_solar_autumn", "dtm_tpi_300m",
    "naturskog_pre1940", "naturskog_prob",
    "had_clearcut_before_obs", "years_since_clearcut",
    "moisture_class",
)
SR16_FLAG_COLUMNS = ("sr16_fallback_80m", "sr16_no_forest_336m", "sr16_harvest_masked_336m", "sr16_dropped")

# SR16 measures spruce and pine directly, so the AlphaEarth estimates of them are left out
HABITAT_AEF_V3_FEATURES = [
    f for f in HABITAT_ALPHAEARTH_HOST_FEATURES if f not in ("host_gran", "host_furu", "host_barskog")
]
HABITAT_V3_FEATURES = (
    HABITAT_BASE_FEATURES + HABITAT_DTW_SOIL_FEATURES + HABITAT_AEF_V3_FEATURES + HABITAT_SR16_FEATURES
)

# The timing columns that come from the weather table; `species_idx` and `moisture_class` belong to the find
TIMING_WEATHER_TABLE_COLUMNS = [
    c for c in dict.fromkeys(TIMING_SEASON_FEATURES + TIMING_WEATHER_V3_FEATURES)
    if c not in ("species_idx", "moisture_class")
]
# v2 fitted these normals on the whole series, 2026 included, so these columns are meant to differ from v2
NORMAL_DEPENDENT_COLUMNS = (
    "cell_gdd_normal", "gdd_rel_normal", "humus_14d_z", "root_28d_z", "rr_21d_z", "tm_14d_z", "cell_annual_rr_normal",
)


# --- Weather --------------------------------------------------------------------------------------


def _weather_chunk(raw: pd.DataFrame) -> tuple[dict[int, CellNormals], pd.DataFrame]:
    """Every feature uses one cell only, so cells can be computed in any grouping."""
    normals = fit_cell_weather_normals(raw)
    features = compute_hydrology_features(raw, normals=normals)
    rain = {cell_id: n["cell_annual_rr_normal"] for cell_id, n in normals.items()}
    features["cell_annual_rr_normal"] = features["cell_id"].map(rain).astype(np.float32)
    return normals, features


def compute_national_weather(raw: pd.DataFrame, n_jobs: int = -1) -> tuple[dict[int, CellNormals], pd.DataFrame]:
    """Normals frozen over 2016-2025, and the daily table of v2 and v3 columns that is measured against them."""
    ids = np.sort(raw["cell_id"].unique())
    chunks = [raw[raw["cell_id"].isin(i)] for i in np.array_split(ids, min(18, len(ids)))]
    parts = Parallel(n_jobs=n_jobs)(delayed(_weather_chunk)(c) for c in chunks)
    normals = {cell_id: n for part, _ in parts for cell_id, n in part.items()}
    return normals, pd.concat([f for _, f in parts], ignore_index=True)


def season_nan_counts(weather: pd.DataFrame) -> dict[str, int]:
    """Missing values per timing column in May-December, 2016 and later."""
    season = (weather["date"].dt.year >= NORMAL_REF_YEARS[0]) & (weather["date"].dt.month >= 5)
    values = weather.loc[season, TIMING_WEATHER_TABLE_COLUMNS]
    return {c: int((~np.isfinite(values[c].to_numpy(dtype=np.float64))).sum()) for c in values}


def write_cell_normals_json(weather: pd.DataFrame, normals: dict[int, CellNormals], path: Path) -> None:
    """`weather_cell_normals.json` in the published schema, from the reference years alone."""
    ref = weather[weather["year"].between(*NORMAL_REF_YEARS)].copy()
    # There is no summer 2015 in the series, so 2016 holds a fill value that includes later years
    previous_summer = ["prev_yr_summer_wb", "prev_yr_summer_humus"]
    ref.loc[ref["year"] == NORMAL_REF_YEARS[0], previous_summer] = np.nan
    tmp = path.with_name(path.name + ".part")
    export_weather_cell_normals(ref, tmp)
    for cell in json.loads(tmp.read_text(encoding="utf-8"))["cells"]:
        frozen = normals[cell["cell_id"]]
        for name in cell.keys() & frozen.keys():
            # The table holds two of the normals as float32
            if not np.isclose(cell[name], frozen[name], rtol=1e-6, atol=1e-5):
                raise AssertionError(f"cell {cell['cell_id']}: {name} is {cell[name]}, frozen {frozen[name]}")
    tmp.replace(path)


def build_weather() -> tuple[pd.DataFrame, dict]:
    """Write the three weather artefacts. Returns the daily table and its part of the audit."""
    raw = pd.read_parquet(WEATHER_RAW)
    normals, weather = compute_national_weather(raw)
    n_cells = weather["cell_id"].nunique()
    if n_cells != N_WEATHER_CELLS or len(normals) != N_WEATHER_CELLS:
        raise AssertionError(f"{n_cells} weather cells, expected {N_WEATHER_CELLS}")
    gaps = {c: n for c, n in season_nan_counts(weather).items() if n}
    if gaps:
        raise AssertionError(f"missing timing features in May-December: {gaps}")

    tmp = NORMALS_PATH.with_suffix(".part")
    with tmp.open("wb") as f:
        pickle.dump(normals, f)
    tmp.replace(NORMALS_PATH)
    _write_parquet_atomic(weather, WEATHER_PATH)
    write_cell_normals_json(weather, normals, NORMALS_JSON_PATH)
    print(f"[enrich_v3] Weather: {len(weather):,} days in {n_cells} cells, no gaps in the season")
    return weather, {
        "n_cells": n_cells,
        "n_rows": len(weather),
        "period": [str(weather["date"].min().date()), str(weather["date"].max().date())],
        "normals_ref_years": list(NORMAL_REF_YEARS),
        "timing_columns_checked": TIMING_WEATHER_TABLE_COLUMNS,
        "season_nan_total": 0,
    }


# --- Reuse and checkpoints ------------------------------------------------------------------------


def load_v2_rows() -> pd.DataFrame:
    """Every observation in the v2 datasets, indexed by `obs_id`.

    A few are both target and background there, with the same point-wise values in both.
    """
    rows = pd.concat([pd.read_parquet(V2_DIR / f"{t}_enriched.parquet") for t in V2_TABLES], ignore_index=True)
    return rows.drop_duplicates("obs_id").set_index("obs_id")


def reusable_from_v2(rows: pd.DataFrame, v2: pd.DataFrame) -> np.ndarray:
    """Whether v2 has the observation at the same coordinates and in the same year."""
    old = v2[["x_utm33", "y_utm33", "year"]].reindex(rows["obs_id"])
    return (
        (np.abs(old["x_utm33"].to_numpy() - rows["x_utm33"].to_numpy()) < MATCH_TOLERANCE_M)
        & (np.abs(old["y_utm33"].to_numpy() - rows["y_utm33"].to_numpy()) < MATCH_TOLERANCE_M)
        & (old["year"].to_numpy() == rows["year"].to_numpy())
    )


def _save_array_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(f"{path.stem}.part{path.suffix}")
    if path.suffix == ".npz":
        np.savez(tmp, rows=array)
    else:
        np.save(tmp, array)
    tmp.replace(path)


def _load_array(path: Path) -> np.ndarray:
    loaded = np.load(path)
    if isinstance(loaded, np.ndarray):
        return loaded
    with loaded:
        return loaded["rows"]


def sample_with_checkpoint(
    rows: pd.DataFrame, path: Path, width: int, sample: Callable[[pd.DataFrame], np.ndarray], batch: int = SAMPLE_BATCH
) -> np.ndarray:
    """`sample(rows)` as a (len(rows), width) array, saved after every batch.

    Values in the checkpoint are used only for the same observation at the same coordinates and in the same year.
    `rows` should be sorted so that neighbours come together, because a batch opens every remote file it touches.
    """
    key = ["obs_id", "x_utm33", "y_utm33", "year"]
    dtype = np.dtype([("obs_id", "U20"), ("x_utm33", "f8"), ("y_utm33", "f8"), ("year", "i8"), ("value", "f4", (width,))])
    if rows["obs_id"].str.len().max() > 20:
        raise ValueError("obs_id does not fit in the checkpoint")
    done = _load_array(path) if path.exists() else np.zeros(0, dtype=dtype)
    known = {tuple(k): i for i, k in enumerate(done[key].tolist())}
    keys = list(rows[key].itertuples(index=False, name=None))
    todo = np.flatnonzero([k not in known for k in keys])
    print(f"[enrich_v3] {path.name}: {len(rows) - len(todo):,} of {len(rows):,} points already sampled")
    for start in range(0, len(todo), batch):
        part = rows.iloc[todo[start : start + batch]]
        new = np.zeros(len(part), dtype=dtype)
        for name in key:
            new[name] = part[name].to_numpy()
        new["value"] = np.asarray(sample(part), dtype=np.float32).reshape(len(part), width)
        known |= {tuple(k): len(done) + i for i, k in enumerate(new[key].tolist())}
        done = np.concatenate([done, new])
        _save_array_atomic(path, done)
        print(f"[enrich_v3] {path.name}: {min(start + batch, len(todo)):,} of {len(todo):,} new points")
    return done["value"][[known[k] for k in keys]]


def _by_place(rows: pd.DataFrame) -> np.ndarray:
    """Positions sorted by 100 km box."""
    return np.lexsort([rows["x_utm33"] // 100_000, rows["y_utm33"] // 100_000])


def _by_embedding_tile(rows: pd.DataFrame) -> np.ndarray:
    """Positions sorted by AlphaEarth file. Each file is a download of about 45 MB, so none should be opened twice."""
    index = _ensure_index()
    tiles = index[index["year"] == index["year"].max()].reset_index(drop=True)  # the same squares every year
    tile = assign_points_to_tiles(tiles, rows["lon"].to_numpy(), rows["lat"].to_numpy())
    return np.lexsort([tile, np.digitize(rows["year"], AEF_EPOCH_STARTS)])


def wrong_tile_in_v2(rows: pd.DataFrame) -> np.ndarray:
    """Whether v2 may have read the AlphaEarth embedding from a tile that does not contain the point.

    v2 first took the first tile in the index whose lon/lat box held the point. The boxes overlap, so that can be a
    neighbour, where the point was moved to the nearest edge. v2 sampled its northern rows again later, so some of the
    rows found here are right in v2. Rows listed in `WRONG_TILE_PATH` are always included.
    """
    index = _ensure_index()
    lon, lat = rows["lon"].to_numpy(dtype=np.float64), rows["lat"].to_numpy(dtype=np.float64)
    epoch = np.digitize(rows["year"], AEF_EPOCH_STARTS)
    wrong = np.zeros(len(rows), dtype=bool)
    for i, year in enumerate(AEF_EPOCH_YEARS):
        at = np.flatnonzero(epoch == i)
        if not len(at):
            continue
        tiles = index[index["year"] == year].reset_index(drop=True)  # the order of the tiles differs between years
        in_box = (
            (lon[at, None] >= tiles["wgs84_west"].to_numpy()) & (lon[at, None] <= tiles["wgs84_east"].to_numpy())
            & (lat[at, None] >= tiles["wgs84_south"].to_numpy()) & (lat[at, None] <= tiles["wgs84_north"].to_numpy())
        )
        first = np.where(in_box.any(axis=1), in_box.argmax(axis=1), -1)
        wrong[at] = first != assign_points_to_tiles(tiles, lon[at], lat[at])
    if WRONG_TILE_PATH.exists():
        wrong |= rows["obs_id"].isin(pd.read_parquet(WRONG_TILE_PATH, columns=["obs_id"])["obs_id"]).to_numpy()
    return wrong


# --- Point-wise features --------------------------------------------------------------------------


def _sample_sorted(rows: pd.DataFrame, order_by: Callable, path: Path, width: int, sample: Callable) -> np.ndarray:
    if rows.empty:
        return np.empty((0, width), dtype=np.float32)
    order = order_by(rows)
    out = np.empty((len(rows), width), dtype=np.float32)
    out[order] = sample_with_checkpoint(rows.iloc[order], path, width, sample)
    return out


def embeddings_for(
    rows: pd.DataFrame, reused: np.ndarray, wrong_tile: np.ndarray, v2: pd.DataFrame
) -> tuple[np.ndarray, dict]:
    """64-d AlphaEarth embeddings per row, and an audit of the v2 embeddings that were sampled again.

    v2's embedding is used where the row is `reused` and not `wrong_tile`. All others are sampled.
    Also writes the v3 store, which has the format of v2's: the same observations, with the wrong tiles corrected, and
    the new observations added.
    """
    with np.load(V2_DIR / "aef_embeddings_by_obs.npz") as z:
        ids, stored = z["obs_id"], z["embedding"]
    position = pd.Index(ids).get_indexer(rows["obs_id"])
    if (position[reused] < 0).any():
        raise AssertionError("an observation in the v2 datasets has no embedding in the v2 store")
    from_v2 = reused & ~wrong_tile
    # Observations that are not in v3 stay in the store, so a wrong tile must be corrected there too
    others = v2[~v2.index.isin(rows["obs_id"])].reset_index()
    others = others[wrong_tile_in_v2(others)]
    columns = ["obs_id", "x_utm33", "y_utm33", "lon", "lat", "year"]
    sampled = _sample_sorted(
        pd.concat([rows.loc[~from_v2, columns], others[columns]], ignore_index=True),
        _by_embedding_tile, AEF_CHECKPOINT, 64,
        lambda r: sample_alphaearth_points(
            r["lon"].to_numpy(), r["lat"].to_numpy(), r["year"].to_numpy(), max_workers=AEF_WORKERS
        ),
    )
    out = np.empty((len(rows), 64), dtype=np.float32)
    out[from_v2] = stored[position[from_v2]]
    n_rows = int((~from_v2).sum())
    out[~from_v2] = sampled[:n_rows]

    again = reused & wrong_tile
    others_at = pd.Index(ids).get_indexer(others["obs_id"])
    audit = {
        "by_table": {
            t: embedding_changes(stored[position[again & at]], out[again & at])
            for t in TABLES if (at := (rows["_table"] == t).to_numpy()).any()
        },
        "all_tables": embedding_changes(stored[position[again]], out[again]),
        "v2_rows_outside_v3": embedding_changes(stored[others_at], sampled[n_rows:]),
        # These have no coordinates, so their tile cannot be checked
        "v2_store_rows_unchecked": int((~pd.Index(ids).isin(v2.index) & ~pd.Index(ids).isin(rows["obs_id"])).sum()),
    }

    # An observation v2 dropped is in its store, but not in its datasets, so its coordinates cannot be checked
    known = position >= 0
    stored[position[known]] = out[known]
    stored[others_at] = sampled[n_rows:]
    tmp = EMBEDDING_STORE.with_suffix(".part.npz")
    np.savez(
        tmp,
        obs_id=np.concatenate([ids, np.array(rows.loc[~known, "obs_id"].tolist(), dtype="U")]),
        embedding=np.vstack([stored, out[~known]]),
    )
    tmp.replace(EMBEDDING_STORE)
    return out, audit


def embedding_changes(old: np.ndarray, new: np.ndarray) -> dict:
    """How many embeddings changed when they were sampled again, and the cosine similarity of those that did."""
    changed = ~((old == new) | (np.isnan(old) & np.isnan(new))).all(axis=1)
    a, b = old[changed].astype(np.float64), new[changed].astype(np.float64)
    cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    finite = cosine[np.isfinite(cosine)]
    quantiles = {"min": 0.0, "p10": 0.1, "median": 0.5, "p90": 0.9, "max": 1.0}
    return {
        "sampled_again": len(old),
        "changed": int(changed.sum()),
        "same_as_v2": int((~changed).sum()),
        "missing": int(np.isnan(new).any(axis=1).sum()),
        "cosine_of_changed": {
            "mean": round(float(finite.mean()), 4), **{k: round(float(np.quantile(finite, q)), 4) for k, q in quantiles.items()}
        } if len(finite) else None,
    }


def derive_spatial_columns(points: pd.DataFrame, dtw_cm: np.ndarray) -> pd.DataFrame:
    """`SPATIAL_COLUMNS` for observations that v2 does not have, by the rules of `model_v2._enrich_new_rows`."""
    xs, ys = points["x_utm33"].to_numpy(), points["y_utm33"].to_numpy()
    dtw_cm = np.asarray(dtw_cm, dtype=np.float32)
    dtw = pd.DataFrame({
        "nibio_dtw_cm": dtw_cm,
        "log1p_dtw": np.log1p(np.maximum(dtw_cm, 0.0)).astype(np.float32),
    })
    out = pd.concat(
        [dtw, sample_geology_and_losmasser_points(xs, ys), sample_national_dtm_and_naturskog(xs, ys)], axis=1
    )
    # A clear-cut after the find must not be visible
    harvested = out.pop("naturskog_hogst_year").to_numpy(dtype=np.float32)
    year = points["year"].to_numpy(dtype=np.float32)
    had_cut = ~np.isnan(harvested) & (harvested <= year)
    out["had_clearcut_before_obs"] = had_cut.astype(np.float32)
    out["years_since_clearcut"] = np.where(had_cut, np.maximum(year - harvested, 0.0), 80.0).astype(np.float32)
    out["moisture_class"] = classify_moisture_response(
        out["nibio_dtw_cm"].to_numpy(), out["dtm_solar_autumn"].to_numpy(), out["soil_infiltration"].to_numpy()
    ).astype(np.int32)
    return out[list(SPATIAL_COLUMNS)]


def spatial_columns_for(rows: pd.DataFrame, reused: np.ndarray, v2: pd.DataFrame) -> pd.DataFrame:
    """`SPATIAL_COLUMNS` per row, copied from v2 where the row is `reused`."""
    columns = list(SPATIAL_COLUMNS)
    old = v2.loc[rows.loc[reused, "obs_id"], columns].set_axis(np.flatnonzero(reused), axis=0)
    if reused.all():
        return old
    new_rows = rows[~reused]
    dtw = _sample_sorted(
        new_rows, _by_place, DTW_CHECKPOINT, 1,
        lambda r: sample_dtw_points_national(r["x_utm33"].to_numpy(), r["y_utm33"].to_numpy(), strict=True),
    )[:, 0]
    new = derive_spatial_columns(new_rows, dtw).set_axis(np.flatnonzero(~reused), axis=0)
    return pd.concat([old, new]).sort_index().astype(v2[columns].dtypes.to_dict())


def inside_coverage(rows: pd.DataFrame) -> np.ndarray:
    """v2's rule for which rows to keep.

    Missing AlphaEarth alone is no reason to drop a row. A point with neither an embedding nor any elevation is at sea.
    """
    at_sea = rows["aef_pc1"].isna() & (rows["dtm_elev"].fillna(0.0) <= 0.0)
    return (rows["dtm_elev"].notna() & rows["humus_14d"].notna() & ~at_sea).to_numpy()


def sr16_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """The 16 SR16 features and `SR16_FLAG_COLUMNS`, with the index of `rows`."""
    out, flags = sr16_window_stats_points(
        rows["x_utm33"].to_numpy(), rows["y_utm33"].to_numpy(), rows["year"].to_numpy()
    )
    out["sr16_fallback_80m"] = flags.sr16_fallback_80m_to_336m
    out["sr16_no_forest_336m"] = flags.sr16_no_forest_336m
    out["sr16_harvest_masked_336m"] = flags.sr16_harvest_masked_336m
    out["sr16_dropped"] = flags.dropped
    if out.loc[~out["sr16_dropped"], HABITAT_SR16_FEATURES].isna().any(axis=None):
        raise AssertionError("missing SR16 features in rows that are not dropped")
    return out.set_axis(rows.index, axis=0)


# --- Audit ----------------------------------------------------------------------------------------


def _sr16_audit(rows: pd.DataFrame) -> dict:
    def counts(part: pd.DataFrame) -> dict:
        return {
            "n_rows": len(part),
            **{flag: int(part[flag].sum()) for flag in SR16_FLAG_COLUMNS},
            "drop_rate": round(float(part["sr16_dropped"].mean()), 5) if len(part) else None,
        }

    return {"overall": counts(rows), "north_of_65_5": counts(rows[rows["lat"] >= NORTH_VALIDATION_MIN_LAT])}


def _nan_audit(rows: pd.DataFrame) -> dict:
    """Missing values per model column. Timing columns may have none; habitat columns outside SR16 may."""
    kept = rows[~rows["sr16_dropped"]]
    timing = [f for f in dict.fromkeys(TIMING_SEASON_FEATURES + TIMING_WEATHER_V3_FEATURES) if f != "species_idx"]
    habitat = kept[HABITAT_V3_FEATURES].isna().sum()
    return {
        "n_rows": len(rows),
        "n_rows_with_sr16": len(kept),
        "habitat_v3_nan_with_sr16": {f: int(n) for f, n in habitat.items()},
        "timing_v3_nan": {f: int(n) for f, n in rows[timing].isna().sum().items()},
        "alphaearth_all_nan_rows": int(rows["aef_pc1"].isna().sum()),
        "dtw_valid_share": round(float(rows["nibio_dtw_cm"].notna().mean()), 5),
    }


def max_abs_diff(new: pd.DataFrame, old: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Largest difference per column between rows in the same order. Missing in only one of them is an error."""
    out = {}
    for c in columns:
        a, b = new[c].to_numpy(dtype=np.float64), old[c].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"{c} is missing in different rows than in v2")
        out[c] = float(np.nanmax(np.abs(a - b), initial=0.0))
    return out


def _reuse_audit(rows: pd.DataFrame, v2: pd.DataFrame) -> dict:
    """How far the reused rows are from v2, for everything that should be the same and everything that should not."""
    reused = rows[rows["_reused"]]
    old = v2.loc[reused["obs_id"]]
    right_tile = ~reused["_wrong_tile"].to_numpy()
    weather = [
        c for c in v2.columns[v2.columns.get_loc("cell_id"):]
        if c not in NORMAL_DEPENDENT_COLUMNS and pd.api.types.is_numeric_dtype(v2[c])
    ]
    groups = {
        "spatial": list(SPATIAL_COLUMNS),
        "weather_without_normals": weather,
        "weather_with_frozen_normals": list(NORMAL_DEPENDENT_COLUMNS),
    }
    diffs = {name: max_abs_diff(reused, old, columns) for name, columns in groups.items()}
    diffs["host_and_pca"] = max_abs_diff(reused[right_tile], old[right_tile], HABITAT_ALPHAEARTH_HOST_FEATURES)
    if any(diffs["spatial"].values()):
        raise AssertionError("reused spatial columns differ from v2")
    n_rows = {"n_rows": len(reused), "n_rows_with_v2_embedding": int(right_tile.sum())}
    return {**n_rows, **{n: {"max": max(d.values()), "by_column": d} for n, d in diffs.items()}}


def _v2_hashes() -> dict[str, str]:
    files = [*sorted(p for p in V2_DIR.iterdir() if p.is_file()), HOST_MODEL_PATH]
    return {str(p.relative_to(OUTPUT_DIR)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


# --- Pipeline -------------------------------------------------------------------------------------


def enrich_tables(weather: pd.DataFrame, host_bundle: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """The four enriched tables and their part of the audit."""
    raw = pd.concat(
        [pd.read_parquet(V3_DIR / f"{t}_raw.parquet").assign(_table=t) for t in TABLES], ignore_index=True
    )
    if raw["obs_id"].duplicated().any():
        raise AssertionError("an observation is in more than one v3 table")
    v2 = load_v2_rows()
    reused = reusable_from_v2(raw, v2)
    wrong_tile = wrong_tile_in_v2(raw)
    print(
        f"[enrich_v3] {int(reused.sum()):,} of {len(raw):,} observations reused from v2, "
        f"{int((reused & wrong_tile).sum()):,} of them with a new embedding"
    )

    # Two different servers and the local disk, so they do not hold each other up
    with ThreadPoolExecutor(3) as pool:
        embeddings = pool.submit(embeddings_for, raw, reused, wrong_tile, v2)
        spatial_job = pool.submit(spatial_columns_for, raw, reused, v2)
        sr16_job = pool.submit(sr16_columns, raw)
        sr16, spatial = sr16_job.result(), spatial_job.result()
        embedding, wrong_tile_audit = embeddings.result()
        aef = transform_embeddings_to_features(embedding, host_bundle)
    helpers = {"_reused": reused, "_wrong_tile": wrong_tile}
    rows = _attach_weather(pd.concat([raw.assign(**helpers), aef, spatial], axis=1), weather)
    if len(rows) != len(raw):
        raise AssertionError("the weather table has several rows for one cell and day")

    if not rows["obs_id"].equals(raw["obs_id"]):
        raise AssertionError("the rows changed order")
    rows = pd.concat([rows, sr16], axis=1)
    keep = inside_coverage(rows)
    dropped = rows[~keep]
    rows = rows[keep].reset_index(drop=True)

    timing = [c for c in TIMING_WEATHER_TABLE_COLUMNS + ["moisture_class"] if rows[c].isna().any()]
    if timing:
        raise AssertionError(f"missing timing features in {timing}")
    if not rows.loc[rows["_table"].isin(["targets_2017_2025", "prospective_2026"]), "species_slug"].isin(SPECIES_TO_IDX).all():
        raise AssertionError("unknown target species")

    audit: dict = {"tables": {}, "reused_vs_v2": _reuse_audit(rows, v2), "v2_wrong_tile_resampled": wrong_tile_audit}
    for t in TABLES:
        in_raw, part = (raw["_table"] == t).to_numpy(), rows[rows["_table"] == t]
        lost = dropped[dropped["_table"] == t]
        audit["tables"][t] = {
            "raw_rows": int(in_raw.sum()),
            "enriched_rows": len(part),
            "dropped_outside_coverage": sorted(lost["obs_id"]),
            "dropped_without_alphaearth": int(lost["aef_pc1"].isna().sum()),
            "reused_from_v2": int(reused[in_raw].sum()),
            "sampled_for_v3": int((~reused[in_raw]).sum()),
            "cache_hit_rate": round(float(reused[in_raw].mean()), 5),
            "sr16": _sr16_audit(part),
            "nan": _nan_audit(part),
        }
    audit["all_tables"] = {
        "raw_rows": len(raw),
        "enriched_rows": len(rows),
        "cache_hit_rate": round(float(reused.mean()), 5),
        "alphaearth_all_nan_before_dropping": int(aef["aef_pc1"].isna().sum()),
        "sr16": _sr16_audit(rows),
    }
    return {t: rows[rows["_table"] == t].drop(columns=["_table", *helpers]).reset_index(drop=True) for t in TABLES}, audit


def write_v2_sr16_sidecars() -> dict:
    """SR16 for v2's own rows, so the arms can be compared on them."""
    audit = {}
    for table, name in V2_SR16_SIDECARS.items():
        rows = pd.read_parquet(V2_DIR / f"{table}_enriched.parquet", columns=["obs_id", "year", "lat", "x_utm33", "y_utm33"])
        rows = pd.concat([rows, sr16_columns(rows)], axis=1)
        _write_parquet_atomic(rows[["obs_id", "year", *HABITAT_SR16_FEATURES, *SR16_FLAG_COLUMNS]], V3_DIR / f"{name}.parquet")
        audit[name] = _sr16_audit(rows)
    return audit


def main() -> None:
    started = time.time()
    seconds: dict[str, float] = {}

    def lap(name: str) -> None:
        seconds[name] = round(time.time() - started - sum(seconds.values()), 1)
        print(f"[enrich_v3] {name}: {seconds[name]} s")

    before = _v2_hashes()
    with HOST_MODEL_PATH.open("rb") as f:
        host_bundle = pickle.load(f)

    weather, weather_audit = build_weather()
    lap("weather")
    tables, audit = enrich_tables(weather, host_bundle)
    lap("enrichment")
    sidecars = write_v2_sr16_sidecars()
    lap("v2_sr16_sidecars")
    for name, table in tables.items():
        _write_parquet_atomic(table, V3_DIR / f"{name}_enriched.parquet")
    if _v2_hashes() != before:
        raise AssertionError("a v2 file or the host tree classifier changed during the run")
    lap("write_and_verify")

    report = {
        "host_model_id": host_bundle["model_id"],
        "prospective_year": PROSPECTIVE_YEAR,
        "weather": weather_audit,
        **audit,
        "v2_sr16_sidecars": sidecars,
        "v2_sha256": before,
        "seconds": {**seconds, "total": round(time.time() - started, 1)},
    }
    tmp = AUDIT_PATH.with_suffix(".part")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(AUDIT_PATH)
    print(f"[enrich_v3] {report['all_tables']['enriched_rows']:,} rows in {report['seconds']['total']} s -> {AUDIT_PATH}")


if __name__ == "__main__":
    main()
