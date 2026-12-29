"""National 40 m source mosaics (EPSG:25833) for the all-Norway tile pyramid.

Every source is written into one national grid per layer (`GRID_DIR/<layer>.npy`, sparse memory maps), chunk
by chunk. A finished chunk leaves a marker in `GRID_DIR/done/`, so an interrupted run continues where it was.
0 always means "no data"; see `LAYERS` for how each value is stored.

| Stage     | Source                                                                 | Depends on |
| --------- | ---------------------------------------------------------------------- | ---------- |
| geo       | NGU Kalkinnhold N250 and Løsmasser. Also the land mask                  | -          |
| dtm       | Kartverket NHM DTM (WCS)                                               | -          |
| forest    | The forest of the published `site_meta.pmtiles`, no download            | -          |
| naturskog | Miljødirektoratet Naturskog                                            | -          |
| dtwcov    | NIBIO: where the depth-to-water map exists (WMS)                       | -          |
| dtw       | NIBIO 1 m LiDAR depth-to-water classes (WMS at 6.25 m)                 | forest     |
| twi       | Topographic wetness index from the DTM, to rank ground deeper than 1 m | dtm        |
| aef       | AlphaEarth 2024 embeddings at 40 m, in their own UTM tiles             | forest     |

The forest is no longer defined here: `site_meta.pmtiles` is, and only its pixels are scored. NIBIO SR16 is not a
layer either. `sr16_stats.py` reads it at its own 16 m from the county files.

    python -m soppsted.ingest.national_grid40 <stage> [<stage> ...]
"""

from __future__ import annotations

import argparse
import io
import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import (
    Executor,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from soppsted.config import PROCESSED_DIR
from soppsted.ingest.alphaearth import _ensure_index
from soppsted.ingest.dtw_losmasser import (
    DTW_WMS_URL,
    ensure_kalk_gdb,
    ensure_national_losmasser_gpkg,
    map_losmasse_group,
)
from soppsted.ingest.national_geo import (
    NATIONAL_TILES,
    NATURSKOG_BASE,
    NATURSKOG_SERVICES,
    _fetch_dtm_chunk,
    _get_with_retry,
)

CACHE_DIR = PROCESSED_DIR / "national" / "tile_cache"
GRID_DIR = CACHE_DIR / "grid40"
AEF_DIR = CACHE_DIR / "aef2024_40m"

RES = 40
XMIN, YMIN, XMAX, YMAX = -128_000, 6_400_000, 1_152_000, 8_000_000
WIDTH, HEIGHT = (XMAX - XMIN) // RES, (YMAX - YMIN) // RES
CHUNK_M = 64_000
DTW_CHUNK_M = 16_000

# Stored value -> meaning
LAYERS: dict[str, str] = {
    "land": "uint8",         # 1 = Norwegian mainland and coastal islands
    "kalk": "uint8",         # NGU lime content 1-5
    "soil_group": "uint8",   # see map_losmasse_group, 1-5
    "infiltration": "uint8", # NGU infiltration potential + 1
    "elev": "float32",       # metres; 0 = sea or not fetched
    "ns_prob": "uint8",      # naturskog probability 0-100, + 1
    "ns_pre1940": "uint8",   # value + 1
    "ns_hogst": "uint8",     # clearcut year - 1979
    "forest": "uint8",       # 1 = nearest cell to at least one forest pixel in the published tiles
    "dtw_covered": "uint8",  # 1 = inside NIBIO's depth-to-water map
    "dtw_class": "uint8",    # 1 + index into DTW_CLASS_CM; DTW_DEEP = deeper than 1 m
    "twi": "float32",
}

DTW_COLOURS = ((0, 0, 128), (0, 0, 255), (30, 144, 255), (0, 191, 255), (135, 206, 250))
DTW_CLASS_CM = (0.0, 12.0, 37.0, 62.0, 87.0)  # midpoints of NIBIO's classes: water, 0-25, 25-50, 50-75, 75-100
DTW_DEEP = 6
# The 40th percentile inside each 40 m cell keeps NIBIO's own share of every class. A mean would lose about
# 40 % of the wettest class, since seeps are narrower than a cell.
DTW_QUANTILE = 0.40

AEF_YEAR = 2024
AEF_BLOCK = 1024  # COG block size at the 40 m overview, 41 km


def _compute_twi(elev: np.ndarray, pixel_size: float, downsample: int = 4) -> np.ndarray:
    """Compute Topographic Wetness Index (TWI) using exact sparse D8 flow accumulation.

    Computes on downsampled grid (e.g. 64m) for speed and hydrological smoothness,
    then smoothly combines with fine 16m local slope.
    """
    h, w = elev.shape
    dh, dw = h // downsample, w // downsample
    # Block-average elevation to downsample resolution (64m)
    trimmed = elev[: dh * downsample, : dw * downsample]
    elev_c = np.nanmean(
        trimmed.reshape(dh, downsample, dw, downsample), axis=(1, 3)
    ).astype(np.float64)
    # Fill tiny NaNs with 0
    nan_c = np.isnan(elev_c)
    elev_c = np.where(nan_c, 0.0, elev_c)
    # Tiny deterministic tie-breaker prevents flat-cell loops in D8 graph
    rng = np.random.default_rng(42)
    elev_j = elev_c + rng.uniform(0.0, 1e-4, size=elev_c.shape)

    # Find steepest strictly-downhill D8 neighbor
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    dists = [math.hypot(dr, dc) * pixel_size * downsample for dr, dc in offsets]

    best_slope = np.zeros((dh, dw), dtype=np.float64)
    best_nb = np.full((dh, dw), -1, dtype=np.int64)
    idx_grid = np.arange(dh * dw, dtype=np.int64).reshape(dh, dw)

    for (dr, dc), dist in zip(offsets, dists):
        r0 = max(0, -dr)
        r1 = min(dh, dh - dr)
        c0 = max(0, -dc)
        c1 = min(dw, dw - dc)
        drop = elev_j[r0:r1, c0:c1] - elev_j[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        s = drop / dist
        better = s > best_slope[r0:r1, c0:c1]
        best_slope[r0:r1, c0:c1] = np.where(better, s, best_slope[r0:r1, c0:c1])
        nb_idx = idx_grid[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        best_nb[r0:r1, c0:c1] = np.where(better, nb_idx, best_nb[r0:r1, c0:c1])

    # Solve (I - A^T) * area = cell_area where A_{i, down[i]} = 1
    n = dh * dw
    src_nodes = np.flatnonzero(best_nb.ravel() >= 0)
    dst_nodes = best_nb.ravel()[src_nodes]
    # Build (I - M) where M[dst, src] = 1
    row_idx = np.concatenate([np.arange(n), dst_nodes])
    col_idx = np.concatenate([np.arange(n), src_nodes])
    data = np.concatenate([np.ones(n, dtype=np.float64), -np.ones(len(src_nodes), dtype=np.float64)])
    mat = csr_matrix((data, (row_idx, col_idx)), shape=(n, n))
    cell_area = float((pixel_size * downsample) ** 2)
    upslope_area = spsolve(mat, np.full(n, cell_area, dtype=np.float64)).reshape(dh, dw)
    upslope_area = np.maximum(upslope_area, cell_area)

    # Specific catchment area a = A / contour_width
    sca_c = upslope_area / (pixel_size * downsample)
    tan_beta_c = np.maximum(best_slope, 0.015)
    twi_c = np.log(sca_c / tan_beta_c).astype(np.float32)
    twi_c[nan_c] = np.nan

    # Upsample smoothly back to exact (h, w) master grid
    twi_full = np.full((h, w), np.nan, dtype=np.float32)
    src_t = from_bounds(0, 0, dw * downsample, dh * downsample, dw, dh)
    dst_t = from_bounds(0, 0, w, h, w, h)
    reproject(
        source=twi_c,
        destination=twi_full,
        src_transform=src_t,
        src_crs="EPSG:25833",
        src_nodata=np.nan,
        dst_transform=dst_t,
        dst_crs="EPSG:25833",
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    twi_full[np.isnan(elev)] = np.nan
    return twi_full


def layer(name: str, writable: bool = False) -> np.memmap:
    """Open a national layer. Created as a sparse file of zeros the first time it is written."""
    path = GRID_DIR / f"{name}.npy"
    if not path.exists() and writable:
        GRID_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        np.lib.format.open_memmap(tmp, mode="w+", dtype=LAYERS[name], shape=(HEIGHT, WIDTH)).flush()
        tmp.rename(path)
    return np.load(path, mmap_mode="r+" if writable else "r")


def window(xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[slice, slice]:
    """Rows and columns covering a UTM33 box, clipped to the grid."""
    c0, c1 = math.floor((xmin - XMIN) / RES), math.ceil((xmax - XMIN) / RES)
    r0, r1 = math.floor((YMAX - ymax) / RES), math.ceil((YMAX - ymin) / RES)
    return slice(max(r0, 0), min(r1, HEIGHT)), slice(max(c0, 0), min(c1, WIDTH))


def _land_points() -> np.ndarray:
    """Centres of all 100 m land pixels in the rasters used for training."""
    parts = []
    for tile in NATIONAL_TILES:
        with rasterio.open(tile.directory / "norway_land.tif") as src:
            r, c = np.nonzero(src.read(1) == 1)
        parts.append(np.c_[tile.xmin + c * 100 + 50, tile.ymax - r * 100 - 50])
    return np.vstack(parts)


def land_chunks(size: int = CHUNK_M) -> list[tuple[int, int]]:
    """South-west corners of all chunks holding Norwegian land."""
    idx = np.unique((_land_points() - (XMIN, YMIN)) // size, axis=0)
    return [(int(XMIN + i * size), int(YMIN + j * size)) for i, j in idx]


def forest_mask(win: tuple[slice, slice]) -> np.ndarray:
    """The cells that the published forest pixels take their values from."""
    return np.asarray(layer("forest")[win]) == 1


def _run_stage(name: str, keys: Iterable[tuple], work: Callable, pool: Executor) -> None:
    """Run `work(*key)` for every key without a marker. Errors surface after the other chunks are saved."""
    done_dir = GRID_DIR / "done"
    done_dir.mkdir(parents=True, exist_ok=True)

    def marker(key: tuple) -> Path:
        return done_dir / f"{name}_{'_'.join(map(str, key))}"

    keys = list(keys)
    todo = [k for k in keys if not marker(k).exists()]
    print(f"[{name}] {len(keys) - len(todo)}/{len(keys)} chunks cached, {len(todo)} to do", flush=True)
    started, failed = time.time(), []
    with pool:
        futures = {pool.submit(work, *k): k for k in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            if fut.exception() is not None:
                failed.append((futures[fut], fut.exception()))
            else:
                marker(futures[fut]).touch()
            if i % 25 == 0 or i == len(todo):
                print(f"[{name}] {i}/{len(todo)} after {time.time() - started:.0f} s", flush=True)
    if failed:
        raise RuntimeError(f"[{name}] {len(failed)} chunks failed, run the stage again. First: {failed[0]!r}")


# --- Geology and land ---------------------------------------------------------------------------


def _geo_chunk(x: int, y: int) -> None:
    box = (x, y, x + CHUNK_M, y + CHUNK_M)
    win = window(*box)
    shape = (win[0].stop - win[0].start, win[1].stop - win[1].start)
    transform = from_origin(x, y + CHUNK_M, RES, RES)

    def burn(geoms: pd.Series, values: np.ndarray) -> np.ndarray:
        shapes = [(g, int(v)) for g, v in zip(geoms, values) if v > 0]
        if not shapes:
            return np.zeros(shape, dtype=np.uint8)
        return rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8")

    kalk = gpd.read_file(ensure_kalk_gdb(), layer="Kalkinnhold_berggrunnN250", bbox=box)
    soil = gpd.read_file(ensure_national_losmasser_gpkg(), layer="LøsmasseFlate", bbox=box)
    # The bedrock map is in WGS84 UTM33, less than a metre from EUREF89, so the box above fits both
    kalk, soil = kalk.to_crs("EPSG:25833"), soil.to_crs("EPSG:25833")
    groups = np.nan_to_num([map_losmasse_group(v) for v in soil["løsmassetype"]], nan=0.0)
    layers = {
        # The bedrock polygons stop at the border, but run out into the sea. Forest never does.
        "land": burn(kalk.geometry, np.ones(len(kalk))),
        "kalk": burn(kalk.geometry, kalk["kalkinnhold_hovedbergart"].fillna(0).to_numpy()),
        "soil_group": burn(soil.geometry, groups),
        "infiltration": burn(soil.geometry, (soil["infiltrasjonPotensial"].astype(float) + 1).fillna(0).to_numpy()),
    }
    for name, arr in layers.items():
        layer(name, writable=True)[win] = arr


# --- Web services -------------------------------------------------------------------------------


def _chunk_client() -> httpx.Client:
    return httpx.Client(timeout=120.0)


def _dtm_chunk(x: int, y: int) -> None:
    n = CHUNK_M // RES
    with _chunk_client() as client:
        elev = _fetch_dtm_chunk(client, (x, y, x + CHUNK_M, y + CHUNK_M), n, n)
    layer("elev", writable=True)[window(x, y, x + CHUNK_M, y + CHUNK_M)] = np.nan_to_num(elev, nan=0.0)


def _wms_rgba(client: httpx.Client, url: str, wms_layer: str, x: int, y: int, size_m: int, px: int) -> np.ndarray:
    resp = _get_with_retry(client, url, {
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap", "LAYERS": wms_layer, "STYLES": "",
        "SRS": "EPSG:25833", "BBOX": f"{x},{y},{x + size_m},{y + size_m}", "WIDTH": str(px), "HEIGHT": str(px),
        "FORMAT": "image/png", "TRANSPARENT": "TRUE",
    })
    if not resp.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"WMS error from {url}: {resp.text[:300]}")
    return np.array(Image.open(io.BytesIO(resp.content)).convert("RGBA"))


def _colour_index(rgba: np.ndarray, colours: Iterable[tuple[int, int, int]], values: Iterable[int]) -> np.ndarray:
    out = np.zeros(rgba.shape[:2], dtype=np.uint8)
    packed = rgba[..., 0].astype(np.uint32) << 16 | rgba[..., 1].astype(np.uint32) << 8 | rgba[..., 2]
    opaque = rgba[..., 3] > 128
    for (r, g, b), value in zip(colours, values):
        out[opaque & (packed == (r << 16 | g << 8 | b))] = value
    return out


def _naturskog_codes(client: httpx.Client, service: str, box: tuple[int, int, int, int], dtype: str) -> np.ndarray:
    """Naturskog layer as compressed integers. The F32 export in `national_geo` has the same values, but is
    about 20 times larger, and the server sends it very slowly."""
    n = (box[2] - box[0]) // RES
    nodata = {"U8": 255, "U16": 65535}[dtype]
    resp = _get_with_retry(client, f"{NATURSKOG_BASE}/{service}/ImageServer/exportImage", {
        "bbox": ",".join(map(str, box)), "bboxSR": "25833", "size": f"{n},{n}", "imageSR": "25833",
        "format": "tiff", "pixelType": dtype, "noData": str(nodata), "compression": "LZ77",
        "interpolation": "RSP_NearestNeighbor", "f": "image",
    })
    with MemoryFile(resp.content) as mf, mf.open() as src:
        arr = src.read(1)
    if arr.shape != (n, n):
        raise ValueError(f"{service} returned {arr.shape}")
    return arr.astype(np.int32)


def _naturskog_chunk(x: int, y: int) -> None:
    box = (x, y, x + CHUNK_M, y + CHUNK_M)
    win = window(*box)
    # source layer -> (our layer, pixel type, added to the value so that 0 is free for "no data")
    targets = {"naturskog_prob": ("ns_prob", "U8", 1), "naturskog_pre1940": ("ns_pre1940", "U8", 1),
               "naturskog_hogst_year": ("ns_hogst", "U16", -1979)}
    with _chunk_client() as client:
        for source, (service, lo, hi) in NATURSKOG_SERVICES.items():
            name, dtype, offset = targets[source]
            codes = _naturskog_codes(client, service, box, dtype)
            layer(name, writable=True)[win] = np.where((codes >= lo) & (codes <= hi), codes + offset, 0).astype(np.uint8)


def _dtwcov_chunk(x: int, y: int) -> None:
    with _chunk_client() as client:
        rgba = _wms_rgba(client, DTW_WMS_URL, "dtw_dekning", x, y, CHUNK_M, CHUNK_M // RES)
    green = (rgba[..., 3] > 128) & (rgba[..., 1] > rgba[..., 0])
    layer("dtw_covered", writable=True)[window(x, y, x + CHUNK_M, y + CHUNK_M)] = green


def _dtw_chunk(x: int, y: int) -> None:
    px = 2560  # 6.25 m, inside the scale limit of the class layer
    with _chunk_client() as client:
        rgba = _wms_rgba(client, DTW_WMS_URL, "markfuktighetsklasser", x, y, DTW_CHUNK_M, px)
    native = _colour_index(rgba, DTW_COLOURS, range(1, 6))
    native[native == 0] = DTW_DEEP
    n, sub = DTW_CHUNK_M // RES, 6
    at = ((np.arange(n * sub) + 0.5) * px / (n * sub)).astype(int)
    cells = native[at][:, at].reshape(n, sub, n, sub).transpose(0, 2, 1, 3).reshape(n, n, sub * sub)
    k = int(DTW_QUANTILE * (sub * sub - 1))
    layer("dtw_class", writable=True)[window(x, y, x + DTW_CHUNK_M, y + DTW_CHUNK_M)] = np.partition(cells, k, axis=-1)[..., k]


def forest_dtw_chunks() -> list[tuple[int, int]]:
    out = []
    for x, y in land_chunks(DTW_CHUNK_M):
        if forest_mask(window(x, y, x + DTW_CHUNK_M, y + DTW_CHUNK_M)).any():
            out.append((x, y))
    return out


# --- Wetness index ------------------------------------------------------------------------------


def _twi_chunk(x: int, y: int) -> None:
    margin = 8_000  # so that streams entering from the neighbouring chunk are seen
    rows, cols = window(x - margin, y - margin, x + CHUNK_M + margin, y + CHUNK_M + margin)
    twi = _compute_twi(np.array(layer("elev")[rows, cols]), float(RES), downsample=2)
    win = window(x, y, x + CHUNK_M, y + CHUNK_M)
    inner = twi[win[0].start - rows.start:win[0].stop - rows.start, win[1].start - cols.start:win[1].stop - cols.start]
    layer("twi", writable=True)[win] = np.nan_to_num(inner, nan=0.0)


# --- AlphaEarth ---------------------------------------------------------------------------------


def aef_tiles() -> pd.DataFrame:
    index = _ensure_index()
    tiles = index[index["year"] == AEF_YEAR].reset_index(drop=True)
    tiles["stem"] = [Path(p).stem for p in tiles["path"]]
    tiles["zone"] = tiles["crs"].str[-2:]
    return tiles


def aef_block_path(zone: str, stem: str, row: int, col: int) -> Path:
    return AEF_DIR / f"{zone}_{stem}_{row}_{col}.npy"


def forest_aef_blocks() -> list[tuple[str, str, int, int]]:
    """(url, zone, row, col) of the 41 km blocks with Norwegian forest."""
    pts = []
    for x, y in land_chunks():
        f = forest_mask(window(x, y, x + CHUNK_M, y + CHUNK_M))
        r, c = np.nonzero(f.reshape(160, 10, 160, 10).any(axis=(1, 3)))
        pts.append(np.c_[x + c * 400 + 200, y + CHUNK_M - r * 400 - 200])
    xy = np.vstack(pts)
    return aef_blocks_near(*Transformer.from_crs(25833, 4326, always_xy=True).transform(xy[:, 0], xy[:, 1]))


def aef_blocks_near(lon: np.ndarray, lat: np.ndarray) -> list[tuple[str, str, int, int]]:
    """(url, zone, row, col) of the 41 km blocks within 500 m of any of the points.

    These COGs are stored south-up: row 0 is the southern edge of the tile.
    """
    size, pad, out = AEF_BLOCK * 40, 500, []
    for crs, group in aef_tiles().groupby("crs"):
        px, py = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        for t in group.itertuples():
            near = (lon >= t.wgs84_west - 0.02) & (lon <= t.wgs84_east + 0.02)
            for row in range(2):
                for col in range(2):
                    x0, y0 = t.utm_west + col * size, t.utm_south + row * size
                    if (near & (px > x0 - pad) & (px < x0 + size + pad) & (py > y0 - pad) & (py < y0 + size + pad)).any():
                        out.append((t.http_url, t.zone, row, col))
    return out


def _aef_block(url: str, zone: str, row: int, col: int) -> None:
    env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff,.tif",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES", "GDAL_HTTP_MULTIPLEX": "YES",
        "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2", "GDAL_HTTP_TIMEOUT": "90",
    }
    with rasterio.Env(**env), rasterio.open(url, overview_level=1) as src:
        if src.shape != (2 * AEF_BLOCK, 2 * AEF_BLOCK):
            raise ValueError(f"unexpected overview size {src.shape} in {url}")
        if src.transform.e <= 0:
            raise ValueError(f"{url} is not stored south-up like the others")
        cube = src.read(window=Window(col * AEF_BLOCK, row * AEF_BLOCK, AEF_BLOCK, AEF_BLOCK))
    AEF_DIR.mkdir(parents=True, exist_ok=True)
    path = aef_block_path(zone, Path(url).stem, row, col)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f, np.moveaxis(cube, 0, -1))  # (row, col, band): one pixel's bands are read together
    tmp.rename(path)


# --- Command line -------------------------------------------------------------------------------


def run(stage: str) -> None:
    if stage == "geo":
        # Before the worker processes start, so they do not all download the same files
        ensure_kalk_gdb()
        ensure_national_losmasser_gpkg()
        for name in ("land", "kalk", "soil_group", "infiltration"):
            layer(name, writable=True)
        _run_stage(stage, land_chunks(), _geo_chunk, ProcessPoolExecutor(6))
    elif stage == "dtm":
        layer("elev", writable=True)
        # One chunk further out, so slopes and streams at the border are computed from real terrain
        core = land_chunks()
        around = {(x + dx, y + dy) for x, y in core for dx in (-CHUNK_M, 0, CHUNK_M) for dy in (-CHUNK_M, 0, CHUNK_M)}
        touching = {(x, y) for x, y in around if XMIN <= x < XMAX and YMIN <= y < YMAX}
        _run_stage(stage, sorted(core) + sorted(touching - set(core)), _dtm_chunk, ThreadPoolExecutor(6))
    elif stage == "forest":
        from soppsted.national_tiles import (  # imports this module
            mark_forest_cells,
            published_blocks,
        )

        layer("forest", writable=True)
        _run_stage(stage, [(t.x, t.y) for t in published_blocks()], mark_forest_cells, ProcessPoolExecutor(10))
    elif stage == "naturskog":
        for name in ("ns_prob", "ns_pre1940", "ns_hogst"):
            layer(name, writable=True)
        _run_stage(stage, land_chunks(), _naturskog_chunk, ThreadPoolExecutor(6))
    elif stage == "dtwcov":
        layer("dtw_covered", writable=True)
        _run_stage(stage, land_chunks(), _dtwcov_chunk, ThreadPoolExecutor(4))
    elif stage == "dtw":
        layer("dtw_class", writable=True)
        _run_stage(stage, forest_dtw_chunks(), _dtw_chunk, ThreadPoolExecutor(8))
    elif stage == "twi":
        layer("twi", writable=True)
        _run_stage(stage, land_chunks(), _twi_chunk, ProcessPoolExecutor(6))
    elif stage == "aef":
        blocks = forest_aef_blocks()
        print(f"[aef] {len(blocks)} blocks with forest, {len(blocks) * 0.067:.1f} GB", flush=True)
        by_key = {(zone, Path(url).stem, r, c): url for url, zone, r, c in blocks}
        _run_stage(stage, by_key, lambda zone, stem, r, c: _aef_block(by_key[(zone, stem, r, c)], zone, r, c),
                   ThreadPoolExecutor(48))
    else:
        raise ValueError(f"unknown stage {stage}")


STAGES = ("geo", "dtm", "forest", "naturskog", "dtwcov", "dtw", "twi", "aef")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="+", choices=STAGES)
    for stage in parser.parse_args().stages:
        run(stage)


if __name__ == "__main__":
    main()
