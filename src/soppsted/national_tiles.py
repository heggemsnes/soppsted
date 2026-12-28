"""All-Norway habitat and site tiles (z5-11) as seven raster PMTiles archives of lossless RGBA PNGs.

Input is the 40 m source mosaics from `ingest/national_grid40.py`. Norway is scored in blocks of one z8 tile
(2048 x 2048 pixels at z11). Features are sampled at the centre of every forested z11 pixel and scored there,
so there are no block seams, and no scored value is ever resampled. A finished block is one zip file in
`tile_cache/blocks_<id>/`, and a later run only builds blocks that are missing. The id follows the model, the
calibration and `BLOCK_VERSION`, so blocks from an older model are never mixed in.

Archives in `outputs/norway/` (all bytes are 0 outside Norwegian forest unless noted):
- `hab_group{0..3}.pmtiles`  RGBA = species 4k..4k+3, habitat percentile 1..255
- `site_meta.pmtiles`        R moisture class 0-3, G broadleaved hosts, B spruce, A 255 forest / 128 clearcut
- `site_extra.pmtiles`       R depth to water in 2 cm steps, G lime content x 50, B elevation in 4 m steps, A as above.
                             Depth and moisture class are terrain estimates where NIBIO has no map (40 % of the forest)
- `site_terrain.pmtiles`     R metres to nearest trail / 10 (all Norwegian land), G autumn sun, B naturskog, A forest

An eighth archive, `site_trees_sr16.pmtiles`, has NIBIO's own tree species for the same pixels. `national_trees.py`
builds it from the finished `site_meta.pmtiles`. The broadleaved hosts and spruce in `site_meta` are what the habitat
model was trained on. They come from a classifier that is often wrong about the common trees, so do not show them as facts.

Below z11 every pixel summarises its z11 forest pixels directly, never an already summarised level: the mode for
moisture class and the mean for the rest. Habitat used to be the 80th percentile, which lifted whole regions
into the top classes when zoomed out.

    python -m soppsted.national_tiles calibrate       # fit depth-to-water for ground deeper than 1 m
    python -m soppsted.national_tiles blocks [--only 8/135/74 ...] [--workers 12]
    python -m soppsted.national_tiles pack [--habitat-only]   # the site archives do not depend on the habitat models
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from functools import lru_cache
from pathlib import Path

import mercantile
import numpy as np
import pandas as pd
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

OUT_DIR = OUTPUT_DIR / "norway"
CALIBRATION = grid.CACHE_DIR / "dtw_calibration.json"
VERTICES = OUT_DIR / "trail_vertices_utm33.npy"
NORMALS = OUT_DIR / "weather_cell_normals.json"
MODEL_PATH = MODELS_DIR / "soppsted_v2_frozen.pkl"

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
BLOCK_ARCHIVES = HABITAT_ARCHIVES + ("site_meta", "site_extra", "site_terrain")
TREE_ARCHIVE = "site_trees_sr16"
TREE_CHANNELS = ("sr16_furu", "sr16_lauv", "sr16_gran", "sr16_covered")  # RGBA
ARCHIVES = (*BLOCK_ARCHIVES, TREE_ARCHIVE)
BLOCK_VERSION = 6  # raise when a change below alters the content of a block
RECENT_CUT_YEARS = 10
RECENT_CUT_FACTOR = 0.25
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


def pack_site_terrain(
    trail_distance_m: np.ndarray,
    solar_autumn: np.ndarray,
    naturskog_prob: np.ndarray,
    forest_mask: np.ndarray,
) -> np.ndarray:
    """RGBA uint8 with missing values as 0. Decode a byte `v` with the scales in `SITE_TERRAIN_META`.

    R covers every cell; 255 means 2545 m or more. G and B are 0 outside forest.
    """
    def u8(values: np.ndarray, unit: float) -> np.ndarray:
        return np.clip(np.round(np.nan_to_num(values, nan=0.0) / unit), 0, 255).astype(np.uint8)

    far = np.minimum(trail_distance_m, 255.0 * DISTANCE_STEP_M)  # also turns inf into 255
    return np.stack([
        u8(far, DISTANCE_STEP_M),
        np.where(forest_mask, u8(solar_autumn, SOLAR_AUTUMN_MAX / 255.0), 0).astype(np.uint8),
        np.where(forest_mask, u8(naturskog_prob, NATURSKOG_PROB_MAX / 255.0), 0).astype(np.uint8),
        np.where(forest_mask, 255, 0).astype(np.uint8),
    ], axis=-1)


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


def calibrate_dtw() -> dict:
    """Map wetness index to depth to water, by rank, from the training finds.

    `deep`: only ground deeper than 1 m. NIBIO's map service does not say how deep, but the model was trained on
    the depth itself. `all`: any ground, for forest outside NIBIO's map. Equal ranks (wettest index = shallowest
    water) give the scored forest the same distribution of depths as the training data.
    """
    finds = pd.concat([
        pd.read_parquet(OUTPUT_DIR / "datasets_v2" / f"{name}_2017_2025_enriched.parquet",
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
    CALIBRATION.write_text(json.dumps(knots))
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
def _shared() -> dict:
    """Everything a worker process needs once."""
    with MODEL_PATH.open("rb") as f:
        bundle = pickle.load(f)
    with HOST_MODEL_PATH.open("rb") as f:
        hosts = pickle.load(f)
    if hosts["model_id"] != bundle["host_classifier_metrics"]["model_id"]:
        raise RuntimeError("the habitat models were trained with another host tree classifier")
    cells = pd.DataFrame(json.loads(NORMALS.read_text())["cells"])
    vertices = np.load(VERTICES)
    x, y = vertices[:, 0], vertices[:, 1]
    vertices = vertices[(x >= -100_000) & (x <= 1_150_000) & (y >= 6_420_000) & (y <= 7_980_000)]
    return {
        "models": bundle["habitat_models"],
        "hosts": hosts,
        "cells": cells,
        "cell_tree": cKDTree(cells[["x_utm33", "y_utm33"]].to_numpy()),
        "vertices": vertices,
        "dtw": json.loads(CALIBRATION.read_text()),
        "aef_tiles": grid.aef_tiles(),
    }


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


def block_features(tile: mercantile.Tile) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, np.ndarray]] | None:
    """(forest mask, trail distance, model features, site values) of a block. None without Norwegian forest."""
    shared = _shared()
    mx, my = block_pixel_centres(tile)
    x, y = _FROM_MERC.transform(*np.meshgrid(mx, my))  # float64, UTM33 northings need more than float32
    win = grid.window(x.min() - MARGIN_M, y.min() - MARGIN_M, x.max() + MARGIN_M, y.max() + MARGIN_M)
    row_f = (grid.YMAX - y) / grid.RES - 0.5 - win[0].start
    col_f = (x - grid.XMIN) / grid.RES - 0.5 - win[1].start
    height, width = win[0].stop - win[0].start, win[1].stop - win[1].start
    row, col = np.round(row_f).astype(np.int32), np.round(col_f).astype(np.int32)
    on_grid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    row, col = np.clip(row, 0, height - 1), np.clip(col, 0, width - 1)

    # The bedrock map runs out into the sea, where the elevation is 0
    land = on_grid & ((np.asarray(grid.layer("land")[win]) == 1) & (np.asarray(grid.layer("elev")[win]) > 0))[row, col]
    forest = on_grid & grid.forest_mask(win)[row, col]
    if not forest.any():
        return None
    fr, fc = np.nonzero(forest)
    lon, lat = _MERC_TO_LONLAT.transform(mx[fc], my[fr])
    raw = _embeddings(shared["aef_tiles"], lon, lat)
    has_aef = raw[:, 0] != -128
    forest[fr[~has_aef], fc[~has_aef]] = False
    if not forest.any():
        return None
    raw = raw[has_aef]

    def nearest(name: str) -> np.ndarray:
        return np.asarray(grid.layer(name)[win])[row[forest], col[forest]]

    feat: dict[str, np.ndarray] = {}
    at = np.stack([row_f[forest], col_f[forest]])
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
    years_since = np.maximum(date.today().year - cut_year, 0.0)
    had_cut = ~np.isnan(cut_year)
    feat["had_clearcut_before_obs"] = had_cut.astype(np.float32)
    feat["years_since_clearcut"] = np.where(had_cut, years_since, 80.0).astype(np.float32)
    recent_cut = had_cut & (years_since <= RECENT_CUT_YEARS)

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

    xy = np.column_stack([x[forest], y[forest]])
    normals = [interpolate_normals(shared["cells"], shared["cell_tree"], part) for part in np.array_split(xy, len(xy) // 200_000 + 1)]
    feat.update({name: np.concatenate([n[name] for n in normals]) for name in normals[0]})
    # In parts: 64 float bands for a whole block would take over 1 GB
    hosts = pd.concat([
        transform_embeddings_to_features(_dequantize_aef(part), shared["hosts"]).astype(np.float32)
        for part in np.array_split(raw, len(raw) // 200_000 + 1)
    ], ignore_index=True)
    feat.update({name: hosts[name].to_numpy() for name in hosts.columns})

    land |= forest  # forest at sea level
    reach = 255.0 * DISTANCE_STEP_M
    v = shared["vertices"]
    close = v[(v[:, 0] > x.min() - reach) & (v[:, 0] < x.max() + reach) & (v[:, 1] > y.min() - reach) & (v[:, 1] < y.max() + reach)]
    trail = np.full(land.shape, np.inf, dtype=np.float32)
    if len(close):
        trail[land] = cKDTree(close).query(np.column_stack([x[land], y[land]]), distance_upper_bound=reach)[0]

    site = {"recent_cut": recent_cut, "land": land, "dtw_cm": best_dtw, "moisture_class": best_class}
    return forest, trail, pd.DataFrame({c: feat[c] for c in HABITAT_V2_FEATURES}), site


def score_habitat(models: dict, features: pd.DataFrame, recent_cut: np.ndarray) -> list[np.ndarray]:
    """Habitat byte 1..255 per species, identical to the regional maps."""
    out = []
    for sp in TARGET_SPECIES:
        hm = models[sp.slug]
        logits = _logit(hm["model"].predict_proba(features[hm["features"]])[:, 1])
        pct = np.searchsorted(hm["bg_logit_percentiles"], logits, side="right").astype(np.float32)
        pct = np.where(recent_cut, pct * RECENT_CUT_FACTOR, pct)
        out.append(np.clip(np.round(pct * 2.55), 1, 255).astype(np.uint8))
    return out


def block_rasters(tile: mercantile.Tile) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
    """RGBA array per archive at z11, the forest mask and the land mask."""
    found = block_features(tile)
    if found is None:
        return None
    forest, trail, feat, site = found

    def spread(values: np.ndarray) -> np.ndarray:
        image = np.zeros(forest.shape, dtype=np.uint8)
        image[forest] = np.clip(np.nan_to_num(values, nan=0.0), 0, 255).astype(np.uint8)
        return image

    alpha = spread(np.where(site["recent_cut"], 128, 255))
    habitat = [spread(v) for v in score_habitat(_shared()["models"], feat, site["recent_cut"])]
    rasters = dict(zip(HABITAT_ARCHIVES, pack_habitat_groups(habitat)))
    rasters["site_meta"] = np.stack([
        spread(site["moisture_class"]),
        spread(feat["host_edellauv"].to_numpy() * 255.0),
        spread(feat["host_gran"].to_numpy() * 255.0),
        alpha,
    ], axis=-1)
    rasters["site_extra"] = np.stack([
        spread(site["dtw_cm"] / 2.0),
        spread(feat["ngu_kalk"].to_numpy() * 50.0),
        spread(feat["dtm_elev"].to_numpy() / 4.0),
        alpha,
    ], axis=-1)
    solar, naturskog = np.zeros(forest.shape, np.float32), np.zeros(forest.shape, np.float32)
    solar[forest], naturskog[forest] = feat["dtm_solar_autumn"], feat["naturskog_prob"]
    terrain = pack_site_terrain(trail, solar, naturskog, forest)
    terrain[~site["land"]] = 0
    rasters["site_terrain"] = terrain
    return rasters, forest, site["land"]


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
    digest = hashlib.sha1(f"{BLOCK_VERSION}".encode() + MODEL_PATH.read_bytes() + CALIBRATION.read_bytes()).hexdigest()
    return grid.CACHE_DIR / f"blocks_{digest[:10]}"


def block_path(tile: mercantile.Tile) -> Path:
    return block_dir() / f"{tile.z}_{tile.x}_{tile.y}.zip"


def build_block(tile: mercantile.Tile) -> tuple[int, int]:
    """Score one block and save it. Returns (forest px, tiles)."""
    found = block_rasters(tile)
    n_tiles = write_block(block_path(tile), tile, found)
    return (0 if found is None else int(found[1].sum())), n_tiles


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


def national_blocks() -> list[mercantile.Tile]:
    """All z8 tiles with Norwegian land, by the 100 m land mask."""
    pts = grid._land_points()[::5]
    x, y = Transformer.from_crs("EPSG:25833", "EPSG:3857", always_xy=True).transform(pts[:, 0], pts[:, 1])
    span = 2 * MERC_HALF / (1 << BLOCK_ZOOM)
    keys = np.unique(np.column_stack([(x + MERC_HALF) // span, (MERC_HALF - y) // span]).astype(int), axis=0)
    return [mercantile.Tile(int(a), int(b), BLOCK_ZOOM) for a, b in keys]


def build_blocks(only: list[str] | None = None, workers: int = 8) -> None:
    if only:
        tiles = [mercantile.Tile(int(x), int(y), int(z)) for z, x, y in (s.split("/") for s in only)]
    else:
        tiles = [t for t in national_blocks() if not block_path(t).exists()]
    print(f"[tiles] building {len(tiles)} blocks", flush=True)
    started, waiting = time.time(), []
    with ProcessPoolExecutor(min(workers, max(len(tiles), 1))) as pool:
        futures = {pool.submit(build_block, t): t for t in tiles}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            if isinstance(fut.exception(), SourceMissing):
                waiting.append(t)
                continue
            pixels, count = fut.result()
            size = block_path(t).stat().st_size / 1e6
            print(f"[tiles] {i}/{len(tiles)} {t.z}/{t.x}/{t.y}: {pixels:,} forest px, {count} tiles, {size:.1f} MB, "
                  f"{time.time() - started:.0f} s", flush=True)
    print(f"[tiles] {len(tiles) - len(waiting)} blocks built, {len(waiting)} still lack source data", flush=True)


# --- Archives -----------------------------------------------------------------------------------


def _pack_archive(name: str, paths: list[Path]) -> tuple[str, dict[int, int], int]:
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

    out = OUT_DIR / f"{name}.pmtiles"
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


def pack(names: tuple[str, ...] = BLOCK_ARCHIVES) -> dict:
    missing = [t for t in national_blocks() if not block_path(t).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} blocks are not built yet, for example {missing[0]}")
    paths = [block_path(t) for t in national_blocks()]
    stats: dict = {}
    with ProcessPoolExecutor(len(names)) as pool:
        for name, counts, size in pool.map(_pack_archive, names, [paths] * len(names)):
            stats[name] = {"bytes": size, "tiles": {str(z): counts[z] for z in sorted(counts)}}
            print(f"[tiles] {name}.pmtiles {size / 1e6:.1f} MB, tiles per zoom {stats[name]['tiles']}", flush=True)
    print(f"[tiles] total {sum(s['bytes'] for s in stats.values()) / 1e9:.2f} GB")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate")
    p = sub.add_parser("blocks")
    p.add_argument("--only", nargs="+", help="z/x/y of z8 blocks to rebuild")
    p.add_argument("--workers", type=int, default=8, help="each needs about 2 GB")
    p = sub.add_parser("pack")
    p.add_argument("--habitat-only", action="store_true", help="leave the site archives as they are")
    args = parser.parse_args()
    if args.cmd == "calibrate":
        calibrate_dtw()
    elif args.cmd == "blocks":
        build_blocks(args.only, args.workers)
    else:
        pack(HABITAT_ARCHIVES if args.habitat_only else BLOCK_ARCHIVES)


if __name__ == "__main__":
    main()
