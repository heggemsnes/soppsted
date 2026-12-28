"""NIBIO 1 m LiDAR depth to water (DTW), read straight from their COGs, and NGU bedrock lime content and løsmasser."""

from __future__ import annotations

import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point

from soppsted.config import RAW_DIR

DTW_URL_TEMPLATE = "https://kart8.nibio.no/uttak_Download/markfuktighetskart/{county}_25833_dtw-int16_RASTER.tif"
DTW_WMS_URL = "https://wms.nibio.no/cgi-bin/markfuktighetskart"
ALL_DTW_COUNTIES = ("03", "30", "34", "38", "42", "11", "46", "15", "50", "18", "54")

LOSMASSER_NORGE_URL = (
    "https://nedlasting.ngu.no/api/fileproxy/"
    "e5847c27-0c30-44b6-9198-a797c177fa20/233b328c-ae69-4c58-b316-9b9d83d31359"
)

KALK_URL = (
    "https://nedlasting.ngu.no/api/fileproxy/"
    "f5aeef1c-a080-40a9-b509-5e8a2f846928/faac1b2f-398b-4a66-ac7d-04c5ab52116d"
)

# Simplify NGU løsmassetype codes into ecologically meaningful soil groups for fungi:
# 1 = bare rock / thin humus over bedrock (dominates coastal Søndeled!)
# 2 = moraine (glacial till — classic spruce/chanterelle/porcini soil!)
# 3 = glaciofluvial / fluvial / beach sand & gravel (well-drained pine/bolete soil!)
# 4 = marine clay / silt (nutrient-rich, heavy/poorly drained!)
# 5 = organic peat / bog (myr — wet, low oxygen; edges good for traktkantarell!)
def map_losmasse_group(code: float | int | None) -> float:
    if code is None or np.isnan(code):
        return np.nan
    c = int(code)
    if c in (100, 101, 130, 120):  # bare rock / thin cover / talus
        return 1.0
    if 10 <= c <= 19:              # moraine (morene)
        return 2.0
    if 20 <= c <= 39 or 50 <= c <= 79:  # sand / gravel / glaciofluvial / weathering
        return 3.0
    if 40 <= c <= 49:              # marine clay / fjord deposits
        return 4.0
    if 90 <= c <= 99:              # peat / bog (torv og myr)
        return 5.0
    return 2.0


def _download(url: str, path: Path) -> None:
    """Stream to a temporary name first, so an interrupted download is never mistaken for a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
    tmp.replace(path)


def ensure_kalk_gdb() -> Path:
    """NGU lime content of the bedrock (1-5) for all of Norway. Its outline is also our land mask."""
    gdb_path = RAW_DIR / "geology" / "KalkinnholdBerggrunn.gdb"
    if not gdb_path.exists():
        zip_path = RAW_DIR / "geology" / "kalkinnhold.zip"
        if not zip_path.exists():
            print("[geology] Downloading NGU Kalkinnhold i berggrunn ...")
            _download(KALK_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(gdb_path.parent)
    return gdb_path


def ensure_national_losmasser_gpkg() -> Path:
    """NGU superficial deposits for all of Norway, about 1.2 GB unpacked."""
    gpkg_path = RAW_DIR / "geology" / "losmasser_norge.gpkg"
    if gpkg_path.exists() and gpkg_path.stat().st_size > 10_000_000:
        return gpkg_path
    zip_path = RAW_DIR / "geology" / "losmasser_norge.zip"
    if not zip_path.exists():
        print("[losmasser] Downloading national NGU Løsmasser GPKG ...")
        _download(LOSMASSER_NORGE_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        gpkgs = [m for m in zf.namelist() if m.endswith(".gpkg")]
        with zf.open(gpkgs[0]) as src, gpkg_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return gpkg_path


def sample_geology_and_losmasser_points(xs: np.ndarray, ys: np.ndarray) -> pd.DataFrame:
    """Spatial-join NGU Kalkinnhold (1-5) + NGU Løsmasser (soil group & infiltration) nationwide."""
    n = len(xs)
    pts = gpd.GeoDataFrame(
        {"_idx": np.arange(n)},
        geometry=[Point(float(x), float(y)) for x, y in zip(xs, ys)],
        crs="EPSG:25833",
    )
    bbox = (float(xs.min()) - 500, float(ys.min()) - 500, float(xs.max()) + 500, float(ys.max()) + 500)

    # 1. NGU Kalkinnhold
    kalk_gdf = gpd.read_file(ensure_kalk_gdb(), layer="Kalkinnhold_berggrunnN250", bbox=bbox)[
        ["kalkinnhold_hovedbergart", "geometry"]
    ]
    if kalk_gdf.crs is not None and kalk_gdf.crs.to_epsg() != 25833:
        kalk_gdf = kalk_gdf.to_crs("EPSG:25833")
    j_kalk = gpd.sjoin(pts, kalk_gdf, how="left", predicate="within").drop_duplicates("_idx").set_index("_idx")

    # 2. NGU Løsmasser (national GPKG!)
    lm_gpkg = ensure_national_losmasser_gpkg()
    lm_gdf = gpd.read_file(lm_gpkg, layer="LøsmasseFlate", bbox=bbox)[
        ["løsmassetype", "infiltrasjonPotensial", "geometry"]
    ]
    if lm_gdf.crs is not None and lm_gdf.crs.to_epsg() != 25833:
        lm_gdf = lm_gdf.to_crs("EPSG:25833")
    j_lm = gpd.sjoin(pts, lm_gdf, how="left", predicate="within").drop_duplicates("_idx").set_index("_idx")

    out = pd.DataFrame(index=np.arange(n))
    out["ngu_kalk"] = j_kalk["kalkinnhold_hovedbergart"].reindex(out.index).astype(np.float32)
    raw_lm = j_lm["løsmassetype"].reindex(out.index).to_numpy()
    out["soil_group"] = np.array([map_losmasse_group(v) for v in raw_lm], dtype=np.float32)
    out["soil_thin_rock"] = (out["soil_group"] == 1.0).astype(np.float32)
    out["soil_moraine"] = (out["soil_group"] == 2.0).astype(np.float32)
    out["soil_sand_gravel"] = (out["soil_group"] == 3.0).astype(np.float32)
    out["soil_marine_clay"] = (out["soil_group"] == 4.0).astype(np.float32)
    out["soil_peat_bog"] = (out["soil_group"] == 5.0).astype(np.float32)
    out["soil_infiltration"] = j_lm["infiltrasjonPotensial"].reindex(out.index).astype(np.float32)
    return out


def _sample_dtw_chunk(url: str, idxs: np.ndarray, coords: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        VSI_CACHE="TRUE",
        GDAL_HTTP_MULTIPLEX="YES",
    ):
        with rasterio.open(url) as src:
            vals = np.array([v[0] for v in src.sample(coords)], dtype=np.float32)
            vals[(vals < 0) | (vals >= 30000)] = np.nan
            return idxs, vals


def _sample_dtw_chunk_with_retry(url: str, idxs: np.ndarray, coords: list) -> tuple[np.ndarray, np.ndarray]:
    for attempt in range(4):
        try:
            return _sample_dtw_chunk(url, idxs, coords)
        except rasterio.errors.RasterioError:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def sample_dtw_points_national(
    xs: np.ndarray,
    ys: np.ndarray,
    counties: tuple[str, ...] = ALL_DTW_COUNTIES,
    chunk_size: int = 250,
    strict: bool = False,
) -> np.ndarray:
    """Sample official 1m LiDAR NIBIO Depth-to-Water (cm) for any UTM33 points in mainland Norway.

    NaN means "no DTW mapped here". With `strict` (training data) a failed download raises instead of
    being returned as NaN; without it (live lookups) a failure only prints a warning.
    """
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    out = np.full(len(xs_a), np.nan, dtype=np.float32)

    # First read lightweight headers to assign each point to its matching county COG
    jobs: list[tuple[str, np.ndarray, list[tuple[float, float]]]] = []
    assigned = np.zeros(len(xs_a), dtype=bool)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for c in counties:
            url = DTW_URL_TEMPLATE.format(county=c)
            try:
                with rasterio.open(url) as src:
                    b = src.bounds
            except rasterio.errors.RasterioError as exc:
                if strict:
                    raise
                print(f"[dtw] Warning: county {c} unavailable ({exc})")
                continue
            mask = (~assigned) & (xs_a >= b.left) & (xs_a <= b.right) & (ys_a >= b.bottom) & (ys_a <= b.top)
            idxs = np.flatnonzero(mask)
            if len(idxs) == 0:
                continue
            # Sort spatially by 256m block so adjacent points share cached GDAL HTTP blocks!
            bx = (xs_a[idxs] // 256).astype(np.int64)
            by = (ys_a[idxs] // 256).astype(np.int64)
            order = np.lexsort((bx, by))
            idxs = idxs[order]
            for s in range(0, len(idxs), chunk_size):
                sub = idxs[s : s + chunk_size]
                coords = list(zip(xs_a[sub].tolist(), ys_a[sub].tolist()))
                jobs.append((url, sub, coords))

    print(f"[dtw] Sampling 1m LiDAR Depth-to-Water for {len(xs_a):,} points across {len(jobs)} block-sorted chunks ...")
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_sample_dtw_chunk_with_retry, url, sub, coords) for (url, sub, coords) in jobs]
        for fut in as_completed(futs):
            try:
                sub, vals = fut.result()
                ok = ~np.isnan(vals)
                fill = ok & np.isnan(out[sub])
                out[sub[fill]] = vals[fill]
            except rasterio.errors.RasterioError as exc:
                if strict:
                    raise
                print(f"[dtw] Warning chunk failed: {exc}")
            done += 1
            if done % 25 == 0 or done == len(futs):
                print(f"[dtw] Progress: {done}/{len(futs)} chunks")
    print(f"[dtw] Sampled {np.mean(~np.isnan(out))*100:.1f}% valid DTW values.")
    return out
