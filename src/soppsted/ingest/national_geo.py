"""Fast national-scale terrain (Kartverket DTM) and forest age/clearcut (Miljødirektoratet Naturskog).

Compact 100 m rasters over ALL of mainland Norway, stored as tiles so that extending the coverage
never touches rasters that are already cached:

- `geo/`        Southern & Central Norway (the original 500 x 700 km raster)
- `geo_north/`  Nord-Trøndelag to Nordkapp and Vardø, overlapping `geo/` by 60 km
- `geo_west/`   the outermost western islands

Where tiles overlap, the first tile in `NATIONAL_TILES` wins.

The DTM returns 0 at sea, but real elevations up to ~100 km into Sweden, Finland and Russia. Use
`norway_land.tif` (see `build_norway_land_masks`) to decide what is Norwegian land.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Proj, Transformer
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import uniform_filter, zoom

from soppsted.config import PROCESSED_DIR
from soppsted.ingest.dtw_losmasser import ensure_kalk_gdb

NAT_RES = 100


@dataclass(frozen=True)
class NationalTile:
    """One cached block of the national 100 m grid (EPSG:25833)."""

    dirname: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return (self.xmax - self.xmin) // NAT_RES

    @property
    def height(self) -> int:
        return (self.ymax - self.ymin) // NAT_RES

    @property
    def directory(self) -> Path:
        return PROCESSED_DIR / "national" / self.dirname


SOUTH_TILE = NationalTile("geo", -60000, 6440000, 440000, 7140000)
NORTH_TILE = NationalTile("geo_north", 260000, 7080000, 1120000, 7960000)
WEST_TILE = NationalTile("geo_west", -80000, 6440000, -60000, 7140000)
NATIONAL_TILES: tuple[NationalTile, ...] = (SOUTH_TILE, NORTH_TILE, WEST_TILE)

LAYER_NAMES: tuple[str, ...] = (
    "dtm_elev", "dtm_slope", "dtm_northness", "dtm_eastness",
    "dtm_solar_autumn", "dtm_tpi_300m",
    "naturskog_prob", "naturskog_pre1940", "naturskog_hogst_year",
)

WCS_URL = "https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833"
NATURSKOG_BASE = "https://image001.miljodirektoratet.no/arcgis/rest/services"
NATURSKOG_SERVICES = {
    "naturskog_prob": ("naturskog/naturskogssannsynlighet", 0, 100),
    "naturskog_pre1940": ("naturskog/skog_etablert_foer_1940_ikke_flatehogd", 0, 10),
    "naturskog_hogst_year": ("naturskog/stoettelag_hogst_satelitt", 1980, 2030),
}


def _write_nat_tif(path: Path, arr: np.ndarray, tile: NationalTile) -> None:
    profile = {
        "driver": "GTiff",
        "height": tile.height,
        "width": tile.width,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:25833",
        "transform": from_bounds(tile.xmin, tile.ymin, tile.xmax, tile.ymax, tile.width, tile.height),
        "nodata": np.nan,
        "compress": "deflate",
        "tiled": True,
        "num_threads": "all_cpus",
    }
    # Write beside the target and rename, so an interrupted run never leaves a half raster as "cached"
    tmp = path.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr.astype(np.float32), 1)
    tmp.replace(path)


def _get_with_retry(client: httpx.Client, url: str, params: dict) -> httpx.Response:
    for attempt in range(4):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


def _fetch_mosaic(tile: NationalTile, chunk_px: int, fetch_chunk) -> np.ndarray:
    """Fill one tile from parallel chunk downloads. `fetch_chunk(client, bounds, w, h)` returns (h, w)."""
    out = np.full((tile.height, tile.width), np.nan, dtype=np.float32)
    jobs = [
        (r0, min(r0 + chunk_px, tile.height), c0, min(c0 + chunk_px, tile.width))
        for r0 in range(0, tile.height, chunk_px)
        for c0 in range(0, tile.width, chunk_px)
    ]

    with httpx.Client(timeout=120.0) as client:
        def run(job: tuple[int, int, int, int]) -> None:
            r0, r1, c0, c1 = job
            bounds = (
                tile.xmin + c0 * NAT_RES, tile.ymax - r1 * NAT_RES,
                tile.xmin + c1 * NAT_RES, tile.ymax - r0 * NAT_RES,
            )
            out[r0:r1, c0:c1] = fetch_chunk(client, bounds, c1 - c0, r1 - r0)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(run, jobs))
    return out


def _fetch_dtm_chunk(client: httpx.Client, bounds: tuple[int, int, int, int], w: int, h: int) -> np.ndarray:
    resp = _get_with_retry(client, WCS_URL, {
        "SERVICE": "WCS", "VERSION": "1.0.0", "REQUEST": "GetCoverage",
        "COVERAGE": "NHM_DTM_25833", "CRS": "EPSG:25833",
        "BBOX": ",".join(map(str, bounds)),
        "WIDTH": str(w), "HEIGHT": str(h), "FORMAT": "GeoTIFF",
    })
    with MemoryFile(resp.content) as mf, mf.open() as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[(arr < -50) | (arr > 2600)] = np.nan
        buf = np.full((h, w), np.nan, dtype=np.float32)
        reproject(
            source=arr, destination=buf,
            src_transform=src.transform, src_crs=src.crs or "EPSG:25833", src_nodata=np.nan,
            dst_transform=from_bounds(*bounds, w, h), dst_crs="EPSG:25833", dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return buf


def _fetch_naturskog_chunk(
    client: httpx.Client, bounds: tuple[int, int, int, int], w: int, h: int, service: str
) -> np.ndarray:
    resp = _get_with_retry(client, f"{NATURSKOG_BASE}/{service}/ImageServer/exportImage", {
        "bbox": ",".join(map(str, bounds)), "bboxSR": "25833",
        "size": f"{w},{h}", "imageSR": "25833",
        "format": "tiff", "pixelType": "F32", "noData": "-9999",
        "interpolation": "RSP_NearestNeighbor", "f": "image",
    })
    with MemoryFile(resp.content) as mf, mf.open() as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    arr[arr <= -9000] = np.nan
    return arr[:h, :w]


def latitude_and_convergence_grid(tile: NationalTile, step: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Exact latitude and meridian convergence (radians) for every pixel of a tile.

    In Finnmark a UTM33 northing alone is up to 0.9 degrees off in latitude, and grid north is up to
    15 degrees off true north. Both vary smoothly, so a 5 km lattice interpolated linearly is exact
    to a few metres.
    """
    ny, nx = tile.height // step + 1, tile.width // step + 1
    xs = np.linspace(tile.xmin + NAT_RES / 2, tile.xmax - NAT_RES / 2, nx)
    ys = np.linspace(tile.ymax - NAT_RES / 2, tile.ymin + NAT_RES / 2, ny)
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True).transform(gx, gy)
    conv = Proj("EPSG:25833").get_factors(lon, lat).meridian_convergence
    factors = (tile.height / ny, tile.width / nx)
    return tuple(  # type: ignore[return-value]
        zoom(np.radians(a), factors, order=1, mode="nearest", grid_mode=False).astype(np.float32)
        for a in (lat, conv)
    )


def autumn_solar_ratio(slope_rad: np.ndarray, aspect_rad: np.ndarray, lat_rad: np.ndarray) -> np.ndarray:
    """Direct sun on the slope relative to flat ground at the same latitude (decl 3 deg, solar noon +/- 4 h)."""
    decl = math.radians(3.0)
    total = np.zeros_like(slope_rad, dtype=np.float32)
    flat = np.zeros_like(slope_rad, dtype=np.float32)
    for hr in np.linspace(-4.0, 4.0, 9):
        ha = math.radians(15.0 * hr)
        sin_alt = np.sin(lat_rad) * math.sin(decl) + np.cos(lat_rad) * math.cos(decl) * math.cos(ha)
        alt = np.arcsin(np.clip(sin_alt, 0.05, 1.0))
        cos_az = np.clip(
            (math.sin(decl) - np.sin(lat_rad) * np.sin(alt)) / (np.cos(lat_rad) * np.cos(alt) + 1e-9), -1.0, 1.0
        )
        az = np.arccos(cos_az)
        if hr > 0:
            az = 2.0 * math.pi - az
        cos_inc = np.sin(alt) * np.cos(slope_rad) + np.cos(alt) * np.sin(slope_rad) * np.cos(az - aspect_rad)
        total += np.maximum(0.0, cos_inc)
        flat += np.sin(alt)
    return (total / np.maximum(flat, 1e-6)).astype(np.float32)


def _derive_terrain(elev: np.ndarray, tile: NationalTile) -> dict[str, np.ndarray]:
    valid = ~np.isnan(elev)
    elev_f = np.where(valid, elev, 0.0).astype(np.float32)
    dz_dy_s, dz_dx_e = np.gradient(elev_f, float(NAT_RES))
    slope_rad = np.arctan(np.hypot(dz_dx_e, dz_dy_s)).astype(np.float32)
    lat_rad, conv_rad = latitude_and_convergence_grid(tile)
    # Grid bearing + convergence = true bearing
    aspect_rad = np.mod(np.arctan2(-dz_dx_e, dz_dy_s) + conv_rad, 2.0 * np.pi).astype(np.float32)

    rows = np.array_split(np.arange(tile.height), 24)
    with ThreadPoolExecutor(max_workers=8) as pool:
        solar = np.vstack(list(pool.map(
            lambda r: autumn_solar_ratio(slope_rad[r], aspect_rad[r], lat_rad[r]), rows
        )))
    layers = {
        "dtm_slope": np.degrees(slope_rad),
        "dtm_northness": np.cos(aspect_rad),
        "dtm_eastness": np.sin(aspect_rad),
        "dtm_solar_autumn": solar,
        "dtm_tpi_300m": elev_f - uniform_filter(elev_f, size=7),  # ~350 m radius
    }
    for arr in layers.values():
        arr[~valid] = np.nan
    return layers


def _build_tile(tile: NationalTile, force: bool) -> dict[str, Path]:
    tile.directory.mkdir(parents=True, exist_ok=True)
    outputs = {n: tile.directory / f"{n}.tif" for n in LAYER_NAMES}
    if all(p.exists() for p in outputs.values()) and not force:
        print(f"[nat_geo] Using cached national terrain & Naturskog rasters in {tile.directory}")
        return outputs

    terrain = [n for n in LAYER_NAMES if n.startswith("dtm_")]
    if force or not all(outputs[n].exists() for n in terrain):
        if not outputs["dtm_elev"].exists() or force:
            print(f"[nat_geo] Fetching 100m Kartverket DTM for {tile.dirname} ({tile.width}x{tile.height} px) ...")
            elev = _fetch_mosaic(tile, 2200, _fetch_dtm_chunk)
            _write_nat_tif(outputs["dtm_elev"], elev, tile)
        else:
            with rasterio.open(outputs["dtm_elev"]) as src:
                elev = src.read(1)
        for nm, arr in _derive_terrain(elev, tile).items():
            _write_nat_tif(outputs[nm], arr, tile)
        print(f"[nat_geo] Built {tile.dirname} DTM terrain & latitude-aware solar rasters.")

    for nm, (service, lo, hi) in NATURSKOG_SERVICES.items():
        if outputs[nm].exists() and not force:
            continue
        # <= 1750 px per request stays inside the ArcGIS ImageServer size limit
        arr = _fetch_mosaic(
            tile, 1750, lambda c, b, w, h, svc=service: _fetch_naturskog_chunk(c, b, w, h, svc)
        )
        arr[(arr < lo) | (arr > hi)] = np.nan
        _write_nat_tif(outputs[nm], arr, tile)
        print(f"[nat_geo] Built {tile.dirname}/{nm}.tif ({np.mean(~np.isnan(arr))*100:.1f}% valid)")
    return outputs


def build_national_dtm_and_naturskog(force: bool = False) -> dict[str, dict[str, Path]]:
    """Fetch the 100 m DTM & Naturskog tiles that are missing. Returns {tile dirname: {layer: path}}."""
    return {tile.dirname: _build_tile(tile, force) for tile in NATIONAL_TILES}


def build_norway_land_masks(force: bool = False) -> dict[str, Path]:
    """Write `norway_land.tif` (1 = Norwegian land) per tile: NGU bedrock polygons AND elevation > 0.

    The NGU polygons stop at the border but run out into the sea; the DTM is the other way round.
    """
    outputs = {}
    for tile in NATIONAL_TILES:
        path = tile.directory / "norway_land.tif"
        outputs[tile.dirname] = path
        if path.exists() and not force:
            continue
        polys = gpd.read_file(
            ensure_kalk_gdb(),
            layer="Kalkinnhold_berggrunnN250",
            bbox=(tile.xmin, tile.ymin, tile.xmax, tile.ymax),
        ).to_crs("EPSG:25833")
        transform = from_bounds(tile.xmin, tile.ymin, tile.xmax, tile.ymax, tile.width, tile.height)
        norway = rasterize(
            ((g, 1) for g in polys.geometry), out_shape=(tile.height, tile.width), transform=transform, dtype="uint8"
        )
        with rasterio.open(tile.directory / "dtm_elev.tif") as src:
            norway &= (np.nan_to_num(src.read(1), nan=0.0) > 0.0).astype(np.uint8)
        with rasterio.open(
            path, "w", driver="GTiff", height=tile.height, width=tile.width, count=1, dtype="uint8",
            crs="EPSG:25833", transform=transform, compress="deflate", tiled=True,
        ) as dst:
            dst.write(norway, 1)
        print(f"[nat_geo] Built {tile.dirname}/norway_land.tif ({norway.sum() / 100:,.0f} km2)")
    return outputs


def sample_national_dtm_and_naturskog(xs: np.ndarray, ys: np.ndarray) -> pd.DataFrame:
    """Sample the national 100 m rasters at arbitrary UTM33 points (NaN outside every tile)."""
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    data = {n: np.full(len(xs_a), np.nan, dtype=np.float32) for n in sorted(LAYER_NAMES)}
    todo = np.ones(len(xs_a), dtype=bool)
    for tile in NATIONAL_TILES:
        cols = np.floor((xs_a - tile.xmin) / NAT_RES).astype(np.int64)
        rows = np.floor((tile.ymax - ys_a) / NAT_RES).astype(np.int64)
        hit = todo & (cols >= 0) & (cols < tile.width) & (rows >= 0) & (rows < tile.height)
        if not hit.any():
            continue
        todo &= ~hit
        r, c = rows[hit], cols[hit]
        win = Window(int(c.min()), int(r.min()), int(np.ptp(c)) + 1, int(np.ptp(r)) + 1)
        for name, vals in data.items():
            path = tile.directory / f"{name}.tif"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run `soppsted fetch` to build the national rasters.")
            with rasterio.open(path) as src:
                vals[hit] = src.read(1, window=win)[r - win.row_off, c - win.col_off]
    return pd.DataFrame(data)
