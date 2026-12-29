"""All-Norway habitat tiles (z5-11) as four raster PMTiles archives of lossless RGBA PNGs.

The forest is the one that is already published: every pixel with alpha > 0 in `site_meta.pmtiles` is scored, and no
other. The site archives are therefore inputs here, and never change when the habitat model does. `site_meta`,
`site_extra` and `site_terrain` were made by this module as it was in commit 7c2b9fd.

Norway is scored in blocks of one z8 tile (2048 x 2048 pixels at z11). Features are sampled at the centre of every
forest pixel and scored there, so there are no block seams, and no scored value is ever resampled. Terrain, soil,
wetness and AlphaEarth come from the 40 m mosaics of `ingest/national_grid40.py`, NIBIO SR16 straight from its own 16 m
rasters through `sr16_stats.py`, by the same rules as for the training points.

Two passes, since a habitat percentile is a rank among all of Norway's forest:

1. `score` saves the raw logits of every forest pixel. Pixels with SR16 are scored by the primary model (A3). The few
   without any SR16 forest within 336 m are scored by the fallback model (A1), which does not use SR16.
2. `quantiles` turns them into 1001 forest quantiles per model and species. Pixels count by their true area, cos2 of
   the latitude, because a z11 pixel covers 2.4 times more ground at 58 N than at 70 N. A1 gets quantiles of its own,
   from every 50th forest pixel.
3. `blocks` maps logits to percentiles, applies the clear-cut penalty and cuts tiles.
4. `pack` writes the archives to `outputs/norway_v3/`, from where they are released.

Finished blocks are files in `tile_cache/`, and a later run only makes those that are missing. Their directories are
named by a hash of all they depend on, so blocks from an older model are never mixed in.

All archives, 0 outside Norwegian forest unless noted:
- `hab_group{0..3}.pmtiles`  RGBA = species 4k..4k+3, habitat percentile x 2.55 as 1..255. 230 and up is the best 10 %
- `site_meta.pmtiles`        R moisture class 0-3, G broadleaved hosts, B spruce, A 255 forest / 128 clearcut
- `site_extra.pmtiles`       R depth to water in 2 cm steps, G lime content x 50, B elevation in 4 m steps, A as above.
                             Depth and moisture class are terrain estimates where NIBIO has no map (40 % of the forest)
- `site_terrain.pmtiles`     R metres to nearest trail / 10 (all Norwegian land), G autumn sun, B naturskog, A forest
- `site_trees_sr16.pmtiles`  NIBIO's own tree species, see `national_trees.py`

The broadleaved hosts and spruce in `site_meta` come from a classifier that is often wrong about the common trees, so
do not show them as facts.

Below z11 every pixel summarises its z11 forest pixels directly, never an already summarised level: the mode for
moisture class and the mean for the rest. Habitat used to be the 80th percentile, which lifted whole regions
into the top classes when zoomed out.

    python -m soppsted.national_tiles calibrate       # fit depth-to-water for ground deeper than 1 m
    python -m soppsted.national_tiles score [--only 8/135/74 ...] [--workers 10]
    python -m soppsted.national_tiles quantiles
    python -m soppsted.national_tiles blocks [--only 8/135/74 ...] [--workers 10]
    python -m soppsted.national_tiles pack
"""

from __future__ import annotations

import os

# Blocks run in parallel processes, so each one uses a single thread. Must be set before numpy loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import io
import json
import pickle
import time
import zipfile
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mercantile
import numpy as np
import pandas as pd
from PIL import Image
from pmtiles.reader import MmapSource, Reader, all_tiles
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer
from pyproj import Proj, Transformer
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.spatial import cKDTree

from soppsted.config import MODELS_DIR, OUTPUT_DIR, TARGET_SPECIES
from soppsted.hydrology import classify_moisture_response
from soppsted.ingest import national_grid40 as grid
from soppsted.ingest.alphaearth import (
    HOST_MODEL_PATH,
    _dequantize_aef,
    transform_embeddings_to_features,
)
from soppsted.ingest.national_geo import autumn_solar_ratio
from soppsted.model_v2 import HABITAT_V2_FEATURES, _logit
from soppsted.sr16_stats import HABITAT_SR16_FEATURES, MAP_YEAR, sr16_window_stats_grid

OUT_DIR = OUTPUT_DIR / "norway"
STAGING_DIR = OUTPUT_DIR / "norway_v3"  # new archives are checked here before they replace those in `OUT_DIR`
META_PATH = OUT_DIR / "site_meta.pmtiles"
VERTICES = OUT_DIR / "trail_vertices_utm33.npy"
QUANTILES_PATH = MODELS_DIR / "habitat_v3_forest_quantiles.json"


@dataclass(frozen=True)
class Recipe:
    """A habitat model, and the two things its features depend on besides the source mosaics."""

    model: Path
    normals: Path  # climate normals per weather cell
    datasets: Path  # the finds that calibrate depth to water
    calibration: Path


V3 = Recipe(
    MODELS_DIR / "soppsted_v3_frozen.pkl", OUTPUT_DIR / "datasets_v3" / "weather_cell_normals.json",
    OUTPUT_DIR / "datasets_v3", grid.CACHE_DIR / "dtw_calibration.json",
)

MIN_ZOOM, MAX_ZOOM, BLOCK_ZOOM = 5, 11, 8
BOUNDS = (4.5, 57.9, 31.3, 71.25)
TILE = 256
SIDE = TILE << (MAX_ZOOM - BLOCK_ZOOM)  # pixels along one block
MERC_HALF = 20037508.342789244
MARGIN_M = 2_000
CLIMATE_KERNEL_M = 16_000
DISTANCE_STEP_M = 10.0
# Fixed scale, so one decoder works for every region. The index peaks at about 1.8 on steep south slopes.
SOLAR_AUTUMN_MAX = 2.0
NATURSKOG_PROB_MAX = 100.0

HABITAT_ARCHIVES = tuple(f"hab_group{k}" for k in range(-(-len(TARGET_SPECIES) // 4)))
TREE_ARCHIVE = "site_trees_sr16"
TREE_CHANNELS = ("sr16_furu", "sr16_lauv", "sr16_gran", "sr16_covered")  # RGBA
ARCHIVES = (*HABITAT_ARCHIVES, "site_meta", "site_extra", "site_terrain", TREE_ARCHIVE)
BLOCK_VERSION = 7  # raise when a change below alters the content of a block
RECENT_CUT_YEARS = 10
RECENT_CUT_FACTOR = 0.25
ALPHA_FOREST, ALPHA_RECENT_CUT = 255, 128
# Raw logits are counted in bins of 0.0024 before the quantiles are read off
LOGIT_RANGE = (-12.0, 8.0)
N_LOGIT_BINS = 8192
QUANTILE_PCT = np.linspace(0.0, 100.0, 1001)
FALLBACK_SAMPLE_STEP = 50
PREDICT_ROWS = 400_000
ATTRIBUTION = (
    "Soppsted; NIBIO SR16 og markfuktighet; Miljødirektoratet Naturskog; Kartverket; NGU; NVE; "
    "AlphaEarth Foundations (Google, CC-BY 4.0); OpenStreetMap contributors (ODbL)"
)

_FROM_MERC = Transformer.from_crs("EPSG:3857", "EPSG:25833", always_xy=True)
_MERC_TO_LONLAT = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


def pack_habitat_groups(grids: list[np.ndarray]) -> list[np.ndarray]:
    """Stack species grids four at a time into RGBA images; unused channels in the last one are 0."""
    padding = [np.zeros_like(grids[0])] * (-len(grids) % 4)
    padded = grids + padding
    return [np.stack(padded[i:i + 4], axis=-1) for i in range(0, len(padded), 4)]


# value = byte * max / 255
SITE_TERRAIN_META: dict = {
    "channels": {
        "r": {"name": "trail_dist_m", "max": 255.0 * DISTANCE_STEP_M},
        "g": {"name": "dtm_solar_autumn", "max": SOLAR_AUTUMN_MAX},
        "b": {"name": "naturskog_prob", "max": NATURSKOG_PROB_MAX},
        "a": {"name": "forest_mask", "max": 1.0},
    },
}


class SourceMissing(RuntimeError):
    """A block needs source data that `national_grid40` has not fetched yet."""


# --- Depth to water -----------------------------------------------------------------------------


def calibrate_dtw(recipe: Recipe = V3) -> dict:
    """Map wetness index to depth to water, by rank, from the training finds.

    `deep`: only ground deeper than 1 m. NIBIO's map service does not say how deep, but the model was trained on
    the depth itself. `all`: any ground, for forest outside NIBIO's map. Equal ranks (wettest index = shallowest
    water) give the scored forest the same distribution of depths as the training data.
    """
    finds = pd.concat([
        pd.read_parquet(recipe.datasets / f"{name}_2017_2025_enriched.parquet",
                        columns=["x_utm33", "y_utm33", "nibio_dtw_cm"])
        for name in ("targets", "terrestrial_bg")
    ])
    finds = finds[finds["nibio_dtw_cm"].notna()]
    rows = ((grid.YMAX - finds["y_utm33"].to_numpy()) // grid.RES).astype(int)
    cols = ((finds["x_utm33"].to_numpy() - grid.XMIN) // grid.RES).astype(int)
    twi = np.asarray(grid.layer("twi"))[rows, cols]
    depth = finds["nibio_dtw_cm"].to_numpy()
    q = np.linspace(0, 100, 201)
    knots = {}
    for name, use in (("deep", (twi != 0) & (depth > 100)), ("all", twi != 0)):
        knots[name] = {
            "n_points": int(use.sum()),
            "spearman": round(float(pd.Series(twi[use]).corr(pd.Series(depth[use]), method="spearman")), 3),
            "twi": np.percentile(twi[use], q).round(4).tolist(),
            "dtw_cm": np.percentile(depth[use], 100 - q).round(1).tolist(),
        }
        print(f"[tiles] depth to water, {name}: {knots[name]['n_points']} finds, Spearman {knots[name]['spearman']}")
    recipe.calibration.write_text(json.dumps(knots))
    return knots


def depth_to_water(
    dtw_class: np.ndarray, covered: np.ndarray, twi: np.ndarray, knots: dict
) -> tuple[np.ndarray, np.ndarray]:
    """(mapped, best) depth in cm.

    `mapped` is NaN where NIBIO has no map, as in the training data, and is what the habitat model sees. `best`
    has a terrain estimate there. On held-out finds that gives the right moisture class for 58 % instead of 32 %.
    """
    mapped = np.interp(twi, knots["deep"]["twi"], knots["deep"]["dtw_cm"]).astype(np.float32)
    shallow = (dtw_class > 0) & (dtw_class < grid.DTW_DEEP)
    mapped[shallow] = np.array(grid.DTW_CLASS_CM, dtype=np.float32)[dtw_class[shallow] - 1]
    estimate = np.interp(twi, knots["all"]["twi"], knots["all"]["dtw_cm"]).astype(np.float32)
    best = np.where(covered == 1, mapped, estimate)
    mapped[covered != 1] = np.nan
    return mapped, best


# --- Features of one block ----------------------------------------------------------------------


@lru_cache(maxsize=1)
def _shared(recipe: Recipe) -> dict:
    """Everything a worker process needs once."""
    with recipe.model.open("rb") as f:
        bundle = pickle.load(f)
    with HOST_MODEL_PATH.open("rb") as f:
        hosts = pickle.load(f)
    if hosts["model_id"] != bundle["host_classifier_metrics"]["model_id"]:
        raise RuntimeError("the habitat models were trained with another host tree classifier")
    cells = pd.DataFrame(json.loads(recipe.normals.read_text())["cells"])
    return {
        "models": bundle["habitat_models"],
        "fallback_models": bundle.get("habitat_fallback_models"),
        "hosts": hosts,
        "cells": cells,
        "cell_tree": cKDTree(cells[["x_utm33", "y_utm33"]].to_numpy()),
        "dtw": json.loads(recipe.calibration.read_text()),
        "aef_tiles": grid.aef_tiles(),
    }


# --- The published forest -----------------------------------------------------------------------


def tile_ids(path: Path) -> set[tuple[int, int, int]]:
    with path.open("rb") as f:
        return {zxy for zxy, _ in all_tiles(MmapSource(f))}


def published_blocks() -> list[mercantile.Tile]:
    """The z8 blocks with forest."""
    shift = MAX_ZOOM - BLOCK_ZOOM
    keys = {(x >> shift, y >> shift) for z, x, y in tile_ids(META_PATH) if z == MAX_ZOOM}
    return [mercantile.Tile(x, y, BLOCK_ZOOM) for x, y in sorted(keys)]


def archive_block(path: Path, tile: mercantile.Tile) -> np.ndarray:
    """The z11 pixels of an archive in one block."""
    per_side = SIDE // TILE
    out = np.zeros((SIDE, SIDE, 4), dtype=np.uint8)
    with path.open("rb") as f:
        reader = Reader(MmapSource(f))
        for ty in range(per_side):
            for tx in range(per_side):
                data = reader.get(MAX_ZOOM, tile.x * per_side + tx, tile.y * per_side + ty)
                if data is not None:
                    at = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
                    out[at] = np.array(Image.open(io.BytesIO(data)))
    return out


def mark_forest_cells(tile_x: int, tile_y: int) -> None:
    """Set the 40 m cells that the block's forest pixels read from in `grid`'s forest layer."""
    tile = mercantile.Tile(tile_x, tile_y, BLOCK_ZOOM)
    mx, my = block_pixel_centres(tile)
    r, c = np.nonzero(archive_block(META_PATH, tile)[..., 3])
    x, y = _FROM_MERC.transform(mx[c], my[r])
    row = np.round((grid.YMAX - y) / grid.RES - 0.5).astype(int)
    col = np.round((x - grid.XMIN) / grid.RES - 0.5).astype(int)
    grid.layer("forest", writable=True)[row, col] = 1


def block_pixel_centres(tile: mercantile.Tile) -> tuple[np.ndarray, np.ndarray]:
    """Web Mercator x per column and y per row of the z11 pixels in a block."""
    size = 2 * MERC_HALF / (SIDE << BLOCK_ZOOM)
    steps = (np.arange(SIDE) + 0.5) * size
    span = 2 * MERC_HALF / (1 << BLOCK_ZOOM)
    return -MERC_HALF + tile.x * span + steps, MERC_HALF - tile.y * span - steps


def interpolate_normals(cells: pd.DataFrame, tree: cKDTree, xy: np.ndarray) -> dict[str, np.ndarray]:
    """Climate normals between weather cells, with a Gaussian kernel that widens where cells are far apart.

    Inverse distance weighting is no more accurate on left-out cells, and draws a ring around every cell on the map.
    """
    dist, idx = tree.query(xy, k=24)
    sigma = np.maximum(CLIMATE_KERNEL_M, 0.75 * dist[:, 2:3])
    weight = np.exp(-0.5 * (dist / sigma) ** 2)
    weight /= weight.sum(axis=1, keepdims=True)
    return {
        name: (cells[name].to_numpy()[idx] * weight).sum(axis=1).astype(np.float32)
        for name in ("cell_gdd_normal",)
    }


def _terrain(win: tuple[slice, slice]) -> dict[str, np.ndarray]:
    """Slope, aspect, autumn sun and TPI on the 40 m grid. Formulas as in the training rasters."""
    elev = np.array(grid.layer("elev")[win])
    dz_dy_s, dz_dx_e = np.gradient(elev, float(grid.RES))
    slope = np.arctan(np.hypot(dz_dx_e, dz_dy_s)).astype(np.float32)

    # Latitude and the angle between grid north and true north vary slowly, so 3 km steps are plenty
    step = 75
    rows, cols = np.arange(0, elev.shape[0] + step, step), np.arange(0, elev.shape[1] + step, step)
    gx, gy = np.meshgrid(grid.XMIN + (win[1].start + cols + 0.5) * grid.RES, grid.YMAX - (win[0].start + rows + 0.5) * grid.RES)
    lon, lat = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True).transform(gx, gy)
    conv = Proj("EPSG:25833").get_factors(lon, lat).meridian_convergence
    at = np.meshgrid(np.arange(elev.shape[0]) / step, np.arange(elev.shape[1]) / step, indexing="ij")
    lat_rad, conv_rad = (
        map_coordinates(np.radians(a), at, order=1, output=np.float32) for a in (lat, conv)
    )
    aspect = np.arctan2(-dz_dx_e, dz_dy_s) + conv_rad
    return {
        "dtm_elev": elev,
        "dtm_slope": np.degrees(slope),
        "dtm_northness": np.cos(aspect),
        "dtm_eastness": np.sin(aspect),
        "dtm_solar_autumn": autumn_solar_ratio(slope, aspect, lat_rad),
        "dtm_tpi_300m": elev - uniform_filter(elev, size=15),
    }


def _embeddings(tiles: pd.DataFrame, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Raw int8 embeddings at each point, -128 where AlphaEarth has none.

    Tiles overlap across UTM zones but hold no data outside their own, so every tile covering a point is tried.
    Row 0 of a tile is its southern edge.
    """
    out = np.full((len(lon), 64), -128, dtype=np.int8)
    near = tiles[
        (tiles["wgs84_east"] >= lon.min()) & (tiles["wgs84_west"] <= lon.max())
        & (tiles["wgs84_north"] >= lat.min()) & (tiles["wgs84_south"] <= lat.max())
    ]
    for crs, group in near.groupby("crs"):
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        for t in group.itertuples():
            col, row = np.floor((x - t.utm_west) / 40).astype(int), np.floor((y - t.utm_south) / 40).astype(int)
            inside = (col >= 0) & (row >= 0) & (col < 2 * grid.AEF_BLOCK) & (row < 2 * grid.AEF_BLOCK)
            for br in range(2):
                for bc in range(2):
                    hit = np.flatnonzero(
                        inside & (row // grid.AEF_BLOCK == br) & (col // grid.AEF_BLOCK == bc) & (out[:, 0] == -128)
                    )
                    path = grid.aef_block_path(t.zone, t.stem, br, bc)
                    if not len(hit):
                        continue
                    if not path.exists():
                        # Outside its own UTM zone a tile holds no data, and those blocks are never fetched
                        if ((lon[hit] >= t.wgs84_west) & (lon[hit] <= t.wgs84_east)).any():
                            raise SourceMissing(path.name)
                        continue
                    cube = np.load(path, mmap_mode="r")
                    out[hit] = cube[row[hit] - br * grid.AEF_BLOCK, col[hit] - bc * grid.AEF_BLOCK]
    return out


@dataclass(frozen=True)
class BlockFeatures:
    """The published forest pixels of a block, and what the habitat models need to know about each, in row order."""

    forest: np.ndarray  # (SIDE, SIDE) mask
    recent_cut: np.ndarray  # as published
    x: np.ndarray  # UTM33
    y: np.ndarray
    table: pd.DataFrame  # HABITAT_V2_FEATURES. Those of v3 that are not SR16 are among them
    site: dict[str, np.ndarray]  # values for the site archives alone


def block_features(tile: mercantile.Tile, recipe: Recipe) -> BlockFeatures:
    shared = _shared(recipe)
    alpha = archive_block(META_PATH, tile)[..., 3]
    forest = alpha > 0
    mx, my = block_pixel_centres(tile)
    fr, fc = np.nonzero(forest)
    x, y = _FROM_MERC.transform(mx[fc], my[fr])  # float64, UTM33 northings need more than float32
    win = grid.window(x.min() - MARGIN_M, y.min() - MARGIN_M, x.max() + MARGIN_M, y.max() + MARGIN_M)
    row_f = (grid.YMAX - y) / grid.RES - 0.5 - win[0].start
    col_f = (x - grid.XMIN) / grid.RES - 0.5 - win[1].start
    row, col = np.round(row_f).astype(np.int32), np.round(col_f).astype(np.int32)

    raw = _embeddings(shared["aef_tiles"], *_MERC_TO_LONLAT.transform(mx[fc], my[fr]))
    if (raw[:, 0] == -128).any():
        raise RuntimeError(f"{tile}: AlphaEarth has no data for {(raw[:, 0] == -128).sum()} published forest pixels")

    def nearest(name: str) -> np.ndarray:
        return np.asarray(grid.layer(name)[win])[row, col]

    feat: dict[str, np.ndarray] = {}
    at = np.stack([row_f, col_f])
    for name, arr in _terrain(win).items():
        feat[name] = map_coordinates(arr, at, order=1, mode="nearest", output=np.float32)

    def optional(name: str, offset: int) -> np.ndarray:
        stored = nearest(name)
        return np.where(stored > 0, stored.astype(np.float32) - offset, np.nan).astype(np.float32)

    feat["ngu_kalk"] = optional("kalk", 0)
    feat["naturskog_prob"] = optional("ns_prob", 1)
    feat["naturskog_pre1940"] = optional("ns_pre1940", 1)
    feat["soil_infiltration"] = optional("infiltration", 1)

    cut_year = optional("ns_hogst", -1979)
    years_since = np.maximum(MAP_YEAR - cut_year, 0.0)
    had_cut = ~np.isnan(cut_year)
    feat["had_clearcut_before_obs"] = had_cut.astype(np.float32)
    feat["years_since_clearcut"] = np.where(had_cut, years_since, 80.0).astype(np.float32)

    soil = nearest("soil_group")
    for code, name in enumerate(("thin_rock", "moraine", "sand_gravel", "marine_clay", "peat_bog"), 1):
        feat[f"soil_{name}"] = (soil == code).astype(np.float32)

    dtw_class = nearest("dtw_class")
    if (dtw_class == 0).any():
        raise SourceMissing("dtw_class")
    mapped_dtw, best_dtw = depth_to_water(dtw_class, nearest("dtw_covered"), nearest("twi"), shared["dtw"])
    feat["nibio_dtw_cm"] = mapped_dtw
    feat["log1p_dtw"] = np.log1p(mapped_dtw)
    trained_class, best_class = (
        classify_moisture_response(d, feat["dtm_solar_autumn"], feat["soil_infiltration"]) for d in (mapped_dtw, best_dtw)
    )
    feat["moisture_class"] = trained_class.astype(np.int32)

    xy = np.column_stack([x, y])
    normals = [interpolate_normals(shared["cells"], shared["cell_tree"], part) for part in np.array_split(xy, len(xy) // 200_000 + 1)]
    feat.update({name: np.concatenate([n[name] for n in normals]) for name in normals[0]})
    # In parts: 64 float bands for a whole block would take over 1 GB
    hosts = pd.concat([
        transform_embeddings_to_features(_dequantize_aef(part), shared["hosts"]).astype(np.float32)
        for part in np.array_split(raw, len(raw) // 200_000 + 1)
    ], ignore_index=True)
    feat.update({name: hosts[name].to_numpy() for name in hosts.columns})

    site = {
        "dtw_cm": best_dtw, "moisture_class": best_class,
        "recent_cut": had_cut & (years_since <= RECENT_CUT_YEARS),
    }
    table = pd.DataFrame({c: feat[c] for c in HABITAT_V2_FEATURES})
    return BlockFeatures(forest, alpha[forest] == ALPHA_RECENT_CUT, x, y, table, site)


def sr16_features(x: np.ndarray, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """SR16 around each pixel as it is in `MAP_YEAR`, and which pixels have none and need the fallback model."""
    values, flags = sr16_window_stats_grid(x[None], y[None], year=MAP_YEAR)
    table, missing = pd.DataFrame({name: v[0] for name, v in values.items()}), flags.dropped[0]
    if table.loc[~missing, HABITAT_SR16_FEATURES].isna().any(axis=None):
        raise AssertionError("missing SR16 features for pixels that are not flagged")
    return table, missing


def spread(forest: np.ndarray, values: np.ndarray) -> np.ndarray:
    """uint8 image with one value per forest pixel, 0 elsewhere."""
    image = np.zeros(forest.shape, dtype=np.uint8)
    image[forest] = np.clip(np.nan_to_num(values, nan=0.0), 0, 255).astype(np.uint8)
    return image


def site_values(block: BlockFeatures) -> dict[str, np.ndarray]:
    """RGBA images of `site_meta` and `site_extra` from the same features. Used to check the source mosaics."""
    def image(*channels: np.ndarray) -> np.ndarray:
        return np.stack([spread(block.forest, c) for c in channels], axis=-1)

    alpha = np.where(block.site["recent_cut"], ALPHA_RECENT_CUT, ALPHA_FOREST)
    t = block.table
    return {
        "site_meta": image(block.site["moisture_class"], t["host_edellauv"] * 255.0, t["host_gran"] * 255.0, alpha),
        "site_extra": image(block.site["dtw_cm"] / 2.0, t["ngu_kalk"] * 50.0, t["dtm_elev"] / 4.0, alpha),
    }


# --- Pass 1: raw logits -------------------------------------------------------------------------


def predict_logits(models: dict, features: pd.DataFrame) -> np.ndarray:
    """(species, row) float32"""
    out = np.empty((len(TARGET_SPECIES), len(features)), dtype=np.float32)
    for start in range(0, len(features), PREDICT_ROWS):
        part = features.iloc[start:start + PREDICT_ROWS]
        for k, sp in enumerate(TARGET_SPECIES):
            entry = models[sp.slug]
            out[k, start:start + len(part)] = _logit(entry["model"].predict_proba(part[entry["features"]])[:, 1])
    return out


def area_weights(tile: mercantile.Tile, forest: np.ndarray) -> np.ndarray:
    """cos2(latitude) per forest pixel, which is proportional to its true area."""
    _, my = block_pixel_centres(tile)
    return (np.cosh(my * np.pi / MERC_HALF) ** -2.0)[np.nonzero(forest)[0]]


def logit_histogram(logits: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(species, bin) summed weights. A logit outside `LOGIT_RANGE` is an error, not an outlier to hide."""
    low, high = LOGIT_RANGE
    if logits.size and not (logits.min() >= low and logits.max() < high):
        raise ValueError(f"logits from {logits.min()} to {logits.max()} are outside {LOGIT_RANGE}, or missing")
    bins = ((logits.astype(np.float64) - low) * (N_LOGIT_BINS / (high - low))).astype(np.int64)
    return np.stack([np.bincount(b, weights=weights, minlength=N_LOGIT_BINS) for b in bins])


def block_logits(tile: mercantile.Tile, recipe: Recipe = V3) -> dict[str, np.ndarray]:
    """Raw logits of a block's forest pixels, and the area-weighted histograms of both models."""
    shared, block = _shared(recipe), block_features(tile, recipe)
    sr16, missing = sr16_features(block.x, block.y)
    features = pd.concat([block.table, sr16], axis=1)
    logits = np.empty((len(TARGET_SPECIES), len(features)), dtype=np.float16)
    logits[:, ~missing] = predict_logits(shared["models"], features[~missing])
    if missing.any():
        logits[:, missing] = predict_logits(shared["fallback_models"], block.table[missing])
    # The sample starts at another pixel in every block, so it follows no pattern in the grid
    sample = slice(zlib.crc32(f"{tile.x}/{tile.y}".encode()) % FALLBACK_SAMPLE_STEP, None, FALLBACK_SAMPLE_STEP)
    fallback = predict_logits(shared["fallback_models"], block.table.iloc[sample]).astype(np.float16)
    weights = area_weights(tile, block.forest)
    return {
        "logits": logits,
        "fallback": missing,
        "histogram": logit_histogram(logits[:, ~missing], weights[~missing]),
        "fallback_histogram": logit_histogram(fallback, weights[sample]),
        "fallback_sample": np.array(fallback.shape[1]),
        "fallback_area": np.array([weights[missing].sum(), weights.sum()]),
    }


@lru_cache(maxsize=1)
def logits_dir() -> Path:
    files = (V3.model, V3.calibration, V3.normals)
    digest = hashlib.sha1(b"".join([f"{BLOCK_VERSION}".encode(), *(p.read_bytes() for p in files)])).hexdigest()
    return grid.CACHE_DIR / f"logits_{digest[:10]}"


def logits_path(tile: mercantile.Tile) -> Path:
    return logits_dir() / f"{tile.z}_{tile.x}_{tile.y}.npz"


def score_block(tile: mercantile.Tile) -> str:
    found = block_logits(tile)
    path = logits_path(tile)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **found)
    tmp.rename(path)
    return f"{found['logits'].shape[1]:,} forest px, {int(found['fallback'].sum()):,} by the fallback model"


# --- Forest quantiles ---------------------------------------------------------------------------


def histogram_quantiles(histogram: np.ndarray) -> np.ndarray:
    """The logits at `QUANTILE_PCT` of one species, never decreasing."""
    edges = np.linspace(*LOGIT_RANGE, N_LOGIT_BINS + 1)
    share = np.r_[0.0, np.cumsum(histogram)] / histogram.sum()
    share[-1] = 1.0
    wanted = QUANTILE_PCT / 100.0
    # The first bin whose end reaches each share. It is never empty, so the logit can be read off inside it
    end = np.maximum(np.searchsorted(share, wanted, side="left"), np.flatnonzero(histogram)[0] + 1)
    end = np.minimum(end, np.flatnonzero(histogram)[-1] + 1)
    inside = np.clip((wanted - share[end - 1]) / (share[end] - share[end - 1]), 0.0, 1.0)
    return edges[end - 1] + inside * (edges[end] - edges[end - 1])


def write_quantiles() -> dict:
    blocks = published_blocks()
    shape = (len(TARGET_SPECIES), N_LOGIT_BINS)
    primary, fallback = np.zeros(shape), np.zeros(shape)
    area, n_pixels, n_fallback, n_sample = np.zeros(2), 0, 0, 0
    for tile in blocks:
        with np.load(logits_path(tile)) as z:
            primary += z["histogram"]
            fallback += z["fallback_histogram"]
            area += z["fallback_area"]
            n_sample += int(z["fallback_sample"])
            n_pixels, n_fallback = n_pixels + len(z["fallback"]), n_fallback + int(z["fallback"].sum())

    def table(histograms: np.ndarray) -> dict[str, list[float]]:
        return {
            sp.slug: histogram_quantiles(h).round(6).tolist() for sp, h in zip(TARGET_SPECIES, histograms, strict=True)
        }

    out = {
        "model_version": "v3.0",
        "map_year": MAP_YEAR,
        "logits": logits_dir().name,
        "weight": "cos2(latitude) per z11 forest pixel",
        "n_forest_pixels": n_pixels,
        "n_fallback_pixels": n_fallback,
        "fallback_share_of_pixels": n_fallback / n_pixels,
        "fallback_share_of_area": float(area[0] / area[1]),
        "n_fallback_sample_pixels": n_sample,
        "pct": QUANTILE_PCT.round(1).tolist(),
        "A3": table(primary),
        "A1": table(fallback),
    }
    tmp = QUANTILES_PATH.with_suffix(".part")
    tmp.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    tmp.replace(QUANTILES_PATH)
    print(f"[tiles] {n_pixels:,} forest pixels, {n_fallback:,} by the fallback model ({n_fallback / n_pixels:.3%} of the "
          f"pixels, {area[0] / area[1]:.3%} of the area). A1 quantiles from {n_sample:,} pixels")
    return out


# --- Pass 2: habitat bytes ----------------------------------------------------------------------


def habitat_bytes(
    logits: np.ndarray, fallback: np.ndarray, recent_cut: np.ndarray, primary_q: np.ndarray, fallback_q: np.ndarray
) -> np.ndarray:
    """Habitat byte 1..255 of one species: the pixel's percentile among Norway's forest x 2.55, 0 is no forest."""
    pct = np.interp(logits.astype(np.float64), primary_q, QUANTILE_PCT)
    pct[fallback] = np.interp(logits[fallback].astype(np.float64), fallback_q, QUANTILE_PCT)
    pct = np.where(recent_cut, pct * RECENT_CUT_FACTOR, pct)
    return np.clip(np.round(pct * 2.55), 1, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def _quantiles() -> dict:
    found = json.loads(QUANTILES_PATH.read_text())
    if found["logits"] != logits_dir().name:
        raise RuntimeError("the forest quantiles belong to other logits, run `quantiles` again")
    return found


def habitat_rasters(tile: mercantile.Tile) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """RGBA image per habitat archive at z11, and the forest mask."""
    alpha, quantiles = archive_block(META_PATH, tile)[..., 3], _quantiles()
    forest = alpha > 0
    recent_cut = alpha[forest] == ALPHA_RECENT_CUT
    with np.load(logits_path(tile)) as z:
        logits, fallback = z["logits"], z["fallback"]
    images = []
    for k, sp in enumerate(TARGET_SPECIES):
        q = (np.array(quantiles[arm][sp.slug]) for arm in ("A3", "A1"))
        images.append(spread(forest, habitat_bytes(logits[k], fallback, recent_cut, *q)))
    return dict(zip(HABITAT_ARCHIVES, pack_habitat_groups(images), strict=True)), forest


# --- Overviews ----------------------------------------------------------------------------------


def _children(a: np.ndarray, factor: int) -> np.ndarray:
    """(n, n, factor^2): the z11 pixels below each overview pixel."""
    n = a.shape[0] // factor
    return a.reshape(n, factor, n, factor).transpose(0, 2, 1, 3).reshape(n, n, factor * factor)


def masked_mean(a: np.ndarray, mask: np.ndarray, factor: int) -> np.ndarray:
    total = (_children(a, factor).astype(np.float32) * _children(mask, factor)).sum(axis=-1)
    count = _children(mask, factor).sum(axis=-1)
    return np.round(total / np.maximum(count, 1)).astype(np.uint8)


def pack_shares(amounts: np.ndarray) -> np.ndarray:
    """`TREE_CHANNELS` from (..., 3) amounts of pine, broadleaves and spruce. All 0 where there is none of them.

    Largest remainder rounding, so the three bytes always add up to 255 and a pure stand is exactly 255.
    """
    total = amounts.sum(axis=-1, keepdims=True)
    scaled, divisor = amounts.astype(np.int64) * 255, np.maximum(total, 1)
    shares, remainder = scaled // divisor, scaled % divisor
    missing = np.where(total > 0, 255 - shares.sum(axis=-1, keepdims=True), 0)
    rank = np.argsort(np.argsort(-remainder, axis=-1, kind="stable"), axis=-1)
    return np.concatenate([shares + (rank < missing), np.where(total > 0, 255, 0)], axis=-1).astype(np.uint8)


def overview(name: str, rgba: np.ndarray, forest: np.ndarray, land: np.ndarray, factor: int) -> np.ndarray:
    """Summarise a z11 raster by `factor` in each direction."""
    channels = [rgba[..., i] for i in range(4)]
    any_forest = _children(forest, factor).any(axis=-1)
    if name == TREE_ARCHIVE:
        # The mean over forest with known species. Uncovered pixels are 0, so the sums are over covered ones only
        return pack_shares(np.stack([_children(c, factor).sum(axis=-1, dtype=np.int64) for c in channels[:3]], axis=-1))
    if name in HABITAT_ARCHIVES:
        return np.stack([masked_mean(c, forest, factor) for c in channels], axis=-1)
    if name == "site_terrain":
        on_land = masked_mean(channels[0], land, factor)
        in_forest = masked_mean(channels[0], forest, factor)
        first = np.where(any_forest, in_forest, on_land)
        alpha = np.where(any_forest, 255, 0)
    else:
        cut = (_children(channels[3] == 128, factor)).sum(axis=-1)
        majority_cut = 2 * cut > _children(forest, factor).sum(axis=-1)
        alpha = np.where(any_forest, np.where(majority_cut, 128, 255), 0)
        if name == "site_meta":
            votes = np.stack([(_children((channels[0] == k) & forest, factor)).sum(axis=-1) for k in range(4)], axis=-1)
            first = votes.argmax(axis=-1)
        else:
            first = masked_mean(channels[0], forest, factor)
    rest = [masked_mean(c, forest, factor) for c in channels[1:3]]
    return np.stack([first, *rest, alpha], axis=-1).astype(np.uint8)


# --- PNG ----------------------------------------------------------------------------------------


def encode_png(rgba: np.ndarray) -> bytes:
    """Lossless RGBA PNG with one row filter for the whole image: none, left or up.

    These bytes are data, not photographs, so the adaptive filter of common encoders makes them about 6 % larger.
    Run-length matching ranks the filters at a fraction of the cost of full compression, and is often the
    smallest result as well.
    """
    h, w, _ = rgba.shape
    rows = rgba.reshape(h, w * 4)
    left = np.zeros_like(rows)
    left[:, 4:] = rows[:, :-4]
    up = np.zeros_like(rows)
    up[1:] = rows[:-1]

    def deflate(raw: bytes, strategy: int) -> bytes:
        packer = zlib.compressobj(6, zlib.DEFLATED, 15, 9, strategy)
        return packer.compress(raw) + packer.flush()

    filtered = [
        np.concatenate([np.full((h, 1), code, np.uint8), data], axis=1).tobytes()
        for code, data in ((0, rows), (1, rows - left), (2, rows - up))
    ]
    runs = [deflate(raw, zlib.Z_RLE) for raw in filtered]
    code = min(range(3), key=lambda i: len(runs[i]))
    full = deflate(filtered[code], zlib.Z_FILTERED if code else zlib.Z_DEFAULT_STRATEGY)
    best = min(runs[code], full, key=len)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")

    head = w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes((8, 6, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", best) + chunk(b"IEND", b"")


# --- Blocks -------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def block_dir() -> Path:
    digest = hashlib.sha1(logits_dir().name.encode() + QUANTILES_PATH.read_bytes()).hexdigest()
    return grid.CACHE_DIR / f"blocks_{digest[:10]}"


def block_path(tile: mercantile.Tile) -> Path:
    return block_dir() / f"{tile.z}_{tile.x}_{tile.y}.zip"


def build_block(tile: mercantile.Tile) -> str:
    rasters, forest = habitat_rasters(tile)
    n_tiles = write_block(block_path(tile), tile, (rasters, forest, forest))
    return f"{n_tiles} tiles, {block_path(tile).stat().st_size / 1e6:.1f} MB"


def write_block(
    path: Path, tile: mercantile.Tile, found: tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None
) -> int:
    """Save the z8-11 tiles of a block, and its part of the z5-7 tiles. Returns the number of tiles per archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    n_tiles = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:
        if found is not None:
            rasters, forest, land = found
            counted = next(iter(rasters))
            for zoom in range(MIN_ZOOM, MAX_ZOOM + 1):
                factor = 1 << (MAX_ZOOM - zoom)
                mask = _children(forest, factor).any(axis=-1)
                for name, rgba in rasters.items():
                    image = rgba if factor == 1 else overview(name, rgba, forest, land, factor)
                    if zoom < BLOCK_ZOOM:
                        buf = io.BytesIO()
                        np.save(buf, image)
                        out.writestr(f"part/{zoom}/{name}.npy", buf.getvalue(), zipfile.ZIP_DEFLATED)
                        continue
                    per_side = 1 << (zoom - BLOCK_ZOOM)
                    for ty in range(per_side):
                        for tx in range(per_side):
                            at = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
                            if not mask[at].any():
                                continue
                            n_tiles += name == counted
                            out.writestr(f"{name}/{zoom}/{tile.x * per_side + tx}/{tile.y * per_side + ty}", encode_png(image[at]))
    tmp.rename(path)
    return n_tiles


def for_every_block(
    what: str, work: Callable[[mercantile.Tile], str], path: Callable[[mercantile.Tile], Path],
    only: list[str] | None, workers: int,
) -> None:
    """Run `work` on the blocks in `only`, or else on all whose `path` does not exist yet."""
    if only:
        tiles = [mercantile.Tile(int(x), int(y), int(z)) for z, x, y in (s.split("/") for s in only)]
    else:
        tiles = [t for t in published_blocks() if not path(t).exists()]
    print(f"[tiles] {what}: {len(tiles)} blocks", flush=True)
    started = time.time()
    with ProcessPoolExecutor(min(workers, max(len(tiles), 1))) as pool:
        futures = {pool.submit(work, t): t for t in tiles}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            print(f"[tiles] {what} {i}/{len(tiles)} {t.z}/{t.x}/{t.y}: {fut.result()}, {time.time() - started:.0f} s", flush=True)


# --- Archives -----------------------------------------------------------------------------------


def _pack_archive(name: str, paths: list[Path], out_dir: Path | None = None) -> tuple[str, dict[int, int], int]:
    where: dict[tuple[int, int, int], Path] = {}
    merged: dict[tuple[int, int, int], np.ndarray] = {}
    for path in paths:
        _, bx, by = map(int, path.stem.split("_"))
        with zipfile.ZipFile(path) as z:
            for entry in z.namelist():
                parts = entry.split("/")
                if parts[0] == name:
                    where[tuple(map(int, parts[1:]))] = path
                elif parts[0] == "part" and parts[2] == f"{name}.npy":
                    zoom = int(parts[1])
                    image = np.load(io.BytesIO(z.read(entry)))
                    per_tile = 1 << (BLOCK_ZOOM - zoom)
                    canvas = merged.setdefault((zoom, bx // per_tile, by // per_tile), np.zeros((TILE, TILE, 4), np.uint8))
                    n = image.shape[0]
                    r, c = by % per_tile * n, bx % per_tile * n
                    canvas[r:r + n, c:c + n] = image

    out = (out_dir or OUT_DIR) / f"{name}.pmtiles"
    tmp = out.with_suffix(".part")
    counts: dict[int, int] = {}
    with tmp.open("wb") as f:
        writer = Writer(f)  # stores identical tiles once
        archive: tuple[Path, zipfile.ZipFile] | None = None
        for z, x, y in sorted([*where, *merged], key=lambda k: zxy_to_tileid(*k)):
            if (z, x, y) in merged:
                data = encode_png(merged[(z, x, y)])
            else:
                path = where[(z, x, y)]
                if archive is None or archive[0] != path:
                    if archive:
                        archive[1].close()
                    archive = (path, zipfile.ZipFile(path))
                data = archive[1].read(f"{name}/{z}/{x}/{y}")
            writer.write_tile(zxy_to_tileid(z, x, y), data)
            counts[z] = counts.get(z, 0) + 1
        if archive:
            archive[1].close()
        w, s, e, n = BOUNDS
        writer.finalize(
            {
                "tile_type": TileType.PNG, "tile_compression": Compression.NONE,
                "internal_compression": Compression.GZIP,
                "min_zoom": MIN_ZOOM, "max_zoom": MAX_ZOOM,
                "min_lon_e7": int(w * 1e7), "min_lat_e7": int(s * 1e7),
                "max_lon_e7": int(e * 1e7), "max_lat_e7": int(n * 1e7),
                "center_zoom": MIN_ZOOM, "center_lon_e7": int(15.0 * 1e7), "center_lat_e7": int(64.8 * 1e7),
            },
            {"name": f"Soppsted {name}", "format": "png", "type": "overlay", "attribution": ATTRIBUTION,
             "channels": archive_channels(name)},
        )
    tmp.rename(out)
    return name, counts, out.stat().st_size


def archive_channels(name: str) -> dict[str, str]:
    if name in HABITAT_ARCHIVES:
        first = 4 * HABITAT_ARCHIVES.index(name)
        return dict(zip("rgba", (s.slug for s in TARGET_SPECIES[first:first + 4])))
    return {
        "site_meta": {"r": "moisture_class", "g": "host_edellauv*255", "b": "host_gran*255", "a": "forest 255, clearcut 128"},
        "site_extra": {"r": "dtw_cm/2", "g": "kalk*50", "b": "elev_m/4", "a": "forest 255, clearcut 128"},
        TREE_ARCHIVE: dict(zip("rgba", (f"{c}*255" for c in TREE_CHANNELS))),
        "site_terrain": {"r": "trail_dist_m/10", "g": "solar_autumn*255/2", "b": "naturskog_prob*255/100", "a": "forest 255"},
    }[name]


def pack(out_dir: Path = STAGING_DIR) -> dict:
    """The habitat archives. They must hold exactly the tiles of the published `site_meta`."""
    paths = [block_path(t) for t in published_blocks()]
    missing = [p.stem for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} blocks are not built yet, for example {missing[0]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    n = len(HABITAT_ARCHIVES)
    with ProcessPoolExecutor(n) as pool:
        for name, counts, size in pool.map(_pack_archive, HABITAT_ARCHIVES, [paths] * n, [out_dir] * n):
            stats[name] = {"bytes": size, "tiles": {str(z): counts[z] for z in sorted(counts)}}
            print(f"[tiles] {name}.pmtiles {size / 1e6:.1f} MB, tiles per zoom {stats[name]['tiles']}", flush=True)
    wanted = tile_ids(META_PATH)
    for name in HABITAT_ARCHIVES:
        if tile_ids(out_dir / f"{name}.pmtiles") != wanted:
            raise RuntimeError(f"{name} and site_meta do not hold the same tiles")
    print(f"[tiles] total {sum(s['bytes'] for s in stats.values()) / 1e9:.2f} GB")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate", help="depth to water for ground deeper than 1 m")
    for name, text in (("score", "pass 1: raw logits"), ("blocks", "pass 2: percentiles and tiles")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--only", nargs="+", help="z/x/y of z8 blocks to do again")
        p.add_argument("--workers", type=int, default=10, help="each needs up to 4 GB")
    sub.add_parser("quantiles", help="area-weighted forest quantiles from pass 1")
    sub.add_parser("pack", help="write the archives")
    args = parser.parse_args()
    if args.cmd == "calibrate":
        calibrate_dtw()
    elif args.cmd == "score":
        for_every_block("score", score_block, logits_path, args.only, args.workers)
    elif args.cmd == "quantiles":
        write_quantiles()
    elif args.cmd == "blocks":
        for_every_block("blocks", build_block, block_path, args.only, args.workers)
    else:
        pack()


if __name__ == "__main__":
    main()
