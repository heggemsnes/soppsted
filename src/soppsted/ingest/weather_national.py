"""National daily NVE seNorge weather ingestion (2016-2026).

Features:
- Async parallel NVE GTS mesh across ALL of mainland Norway (2016-2026), fetched incrementally:
  a regular 24 km mesh to ~64 N, then one representative land cell per 34 km box up to Nordkapp.
- Privacy-preserving 1 km coordinate snapping for external API calls (never sends 1 m secret GPS!).
- Coastal water-cell spiral fallback (critical for coastal Søndeled / Risør!).

The forecast for the next days is fetched in `national_timing_export.py`, through the same soil-water model.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree

from soppsted.config import (
    DATA_START_YEAR,
    PROCESSED_DIR,
    PROSPECTIVE_YEAR,
    REGIONS,
)
from soppsted.hydrology import compute_climate_relative_weather_features
from soppsted.ingest.national_geo import NAT_RES, NORTH_TILE, build_norway_land_masks

GTS_BASE = "https://gts.nve.no/api/GridTimeSeries"
_TO_WGS84 = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True)

NATIONAL_WEATHER_THEMES = ("rr", "tm", "gwb_sssrel")


def snap_utm_1km(x: float, y: float) -> tuple[int, int]:
    """Snap coordinates to 1 km UTM33 cell center so exact secret-spot GPS is never sent externally."""
    return int(round(x / 1000.0) * 1000), int(round(y / 1000.0) * 1000)


def _clean_gts_series(payload: dict, theme: str) -> np.ndarray:
    nodata = payload.get("NoDataValue", 65535)
    raw = np.asarray(payload.get("Data", []), dtype=np.float32)
    raw[raw == nodata] = np.nan
    if theme == "tm":
        med = float(np.nanmedian(raw)) if np.any(~np.isnan(raw)) else 0.0
        if med > 150.0:
            raw = raw - 273.15
        raw[(raw < -50.0) | (raw > 45.0)] = np.nan
    elif theme == "gwb_sssrel":
        raw[(raw < 0.0) | (raw > 120.0)] = np.nan
    elif theme == "rr":
        raw[(raw < 0.0) | (raw > 500.0)] = np.nan
    return raw


NORTH_BOX_M = 34000
NORTH_MESH_YMIN = 7078000


def build_northern_weather_mesh(existing_xy: np.ndarray) -> list[tuple[int, int]]:
    """One representative Norwegian cell per 34 km box from Nord-Trøndelag to Nordkapp.

    A plain grid would lose most coastal boxes to the sea and put many inland cells on glaciers and
    summits. Each box instead uses the pixel nearest its centre whose elevation is within 50 m of the
    box's median FOREST elevation (all land where there is no forest). Boxes are dropped when they
    hold < 25 km2 of Norwegian land, or already have a cell within 20 km (`existing_xy`).
    """
    with rasterio.open(NORTH_TILE.directory / "dtm_elev.tif") as src:
        elev = src.read(1)
    with rasterio.open(NORTH_TILE.directory / "naturskog_prob.tif") as src:
        forest = ~np.isnan(src.read(1))
    with rasterio.open(build_norway_land_masks()[NORTH_TILE.dirname]) as src:
        land = src.read(1) == 1  # NVE and the DTM both cover parts of Sweden and Finland
    covered = cKDTree(existing_xy) if len(existing_xy) else None

    n = NORTH_BOX_M // NAT_RES
    pts: list[tuple[int, int]] = []
    for r1 in range((NORTH_TILE.ymax - NORTH_MESH_YMIN) // NAT_RES, 0, -n):
        for c0 in range(0, NORTH_TILE.width, n):
            box = (slice(max(r1 - n, 0), r1), slice(c0, c0 + n))
            if land[box].sum() < 2500:
                continue
            cand = land[box] & forest[box]
            if cand.sum() < 1000:
                cand = land[box]
            cand = cand & (np.abs(elev[box] - np.median(elev[box][cand])) <= 50.0)
            rr, cc = np.nonzero(cand)
            k = int(np.argmin((rr - cand.shape[0] / 2) ** 2 + (cc - cand.shape[1] / 2) ** 2))
            x, y = snap_utm_1km(
                NORTH_TILE.xmin + (c0 + cc[k] + 0.5) * NAT_RES,
                NORTH_TILE.ymax - (box[0].start + rr[k] + 0.5) * NAT_RES,
            )
            if covered is None or covered.query([x, y])[0] >= 20000:
                pts.append((x, y))
    return sorted(set(pts))


def build_national_weather_mesh() -> list[tuple[int, int]]:
    """Build a multi-resolution UTM33 land mesh covering Southern & Central Norway.

    - 24 km spacing over broad Southern/Central Norway (x: -40k..420k, y: 6440k..7100k)
    - Denser 10 km spacing inside two regions (Oslomarka + Søndeled/Agder)
    """
    pts: set[tuple[int, int]] = set()
    # Coarse national mesh (South + Mid Norway)
    for y in range(6450000, 7100000, 24000):
        for x in range(-40000, 400000, 24000):
            pts.add((x, y))
    # Finer mesh inside the two regions
    for reg in REGIONS.values():
        step = 10000
        for y in range(reg.ymin + step // 2, reg.ymax, step):
            for x in range(reg.xmin + step // 2, reg.xmax, step):
                pts.add((int(round(x / 1000) * 1000), int(round(y / 1000) * 1000)))
    return sorted(pts)


async def _fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    x: int,
    y: int,
    start_str: str,
    end_str: str,
    theme: str,
) -> tuple[int, int, str, dict | None]:
    url = f"{GTS_BASE}/{x}/{y}/{start_str}/{end_str}/{theme}.json"
    async with sem:
        for attempt in range(6):
            try:
                resp = await client.get(url)
                if resp.status_code in (400, 404):
                    return x, y, theme, None
                resp.raise_for_status()
                return x, y, theme, resp.json()
            except Exception:
                # Only 400/404 means "no cell here". Never record a timeout as sea.
                if attempt == 5:
                    raise
                await asyncio.sleep(0.8 * (attempt + 1))
    return x, y, theme, None


async def _fetch_mesh_async(
    points: list[tuple[int, int]],
    start_str: str,
    end_str: str,
    themes: tuple[str, ...] = NATIONAL_WEATHER_THEMES,
    concurrency: int = 16,
) -> dict[tuple[int, int], dict[str, dict | None]]:
    sem = asyncio.Semaphore(concurrency)
    results: dict[tuple[int, int], dict[str, dict | None]] = {pt: {} for pt in points}
    async with httpx.AsyncClient(timeout=45.0) as client:
        # First probe `tm` on all points to immediately filter out sea/Sweden cells (saves 66% of calls!)
        tm_tasks = [_fetch_one(client, sem, x, y, start_str, end_str, "tm") for (x, y) in points]
        land_points: list[tuple[int, int]] = []
        for coro in asyncio.as_completed(tm_tasks):
            x, y, theme, payload = await coro
            results[(x, y)][theme] = payload
            if payload is not None:
                land_points.append((x, y))
        print(f"[weather_nat] Identified {len(land_points)}/{len(points)} valid Norwegian land cells.")

        other_themes = [t for t in themes if t != "tm"]
        other_tasks = [
            _fetch_one(client, sem, x, y, start_str, end_str, t)
            for (x, y) in land_points
            for t in other_themes
        ]
        done = 0
        for coro in asyncio.as_completed(other_tasks):
            x, y, theme, payload = await coro
            results[(x, y)][theme] = payload
            done += 1
            if done % 150 == 0 or done == len(other_tasks):
                print(f"[weather_nat] Progress: {done}/{len(other_tasks)} series fetched")
    return results


def resolve_to_nve_cells(points: list[tuple[int, int]], max_shift_m: int = 8000) -> list[tuple[int, int]]:
    """Replace points NVE treats as sea with the nearest Norwegian land pixel where NVE has a cell.

    Uses one-day requests, so the full 11-year series is only downloaded for points known to exist.
    Points with no NVE cell within `max_shift_m` are dropped.
    """
    with rasterio.open(NORTH_TILE.directory / "norway_land.tif") as src:
        land = src.read(1) == 1
    rings = sorted(
        ((dx, dy) for dx in range(-max_shift_m, max_shift_m + 1, 2000) for dy in range(-max_shift_m, max_shift_m + 1, 2000)
         if (dx, dy) != (0, 0) and dx * dx + dy * dy <= max_shift_m**2),
        key=lambda d: d[0] ** 2 + d[1] ** 2,
    )

    def is_land(x: int, y: int) -> bool:
        r, c = (NORTH_TILE.ymax - y) // NAT_RES, (x - NORTH_TILE.xmin) // NAT_RES
        return 0 <= r < land.shape[0] and 0 <= c < land.shape[1] and bool(land[r, c])

    async def run() -> list[tuple[int, int] | None]:
        sem = asyncio.Semaphore(16)
        async with httpx.AsyncClient(timeout=45.0) as client:
            async def resolve(x: int, y: int) -> tuple[int, int] | None:
                for dx, dy in [(0, 0)] + [d for d in rings if is_land(x + d[0], y + d[1])]:
                    hit = await _fetch_one(client, sem, x + dx, y + dy, "2024-07-01", "2024-07-02", "tm")
                    if hit[3] is not None:
                        return x + dx, y + dy
                return None

            return await asyncio.gather(*(resolve(x, y) for x, y in points))

    resolved = asyncio.run(run())
    moved = sum(r is not None and r != p for r, p in zip(resolved, points))
    dropped = [p for r, p in zip(resolved, points) if r is None]
    print(f"[weather_nat] {len(points)} mesh points: {moved} moved to the nearest NVE land cell, dropped {dropped}")
    return sorted({r for r in resolved if r is not None})


def _payloads_to_frames(
    raw_map: dict[tuple[int, int], dict[str, dict | None]],
    pts: list[tuple[int, int]],
    start_d: date,
    end_d: date,
    first_cell_id: int,
) -> pd.DataFrame:
    n_days = (end_d - start_d).days + 1
    dates = pd.date_range(start_d, end_d, freq="D")
    frames = []
    cid = first_cell_id
    for x, y in pts:
        td = raw_map[(x, y)]
        if td.get("tm") is None or td.get("rr") is None:
            continue
        lon, lat = _TO_WGS84.transform(x, y)
        alt = float(td["tm"].get("Altitude", np.nan))
        cols: dict[str, object] = {
            "cell_id": np.full(n_days, cid, dtype=np.int32),
            "wx_x": np.full(n_days, x, dtype=np.int32),
            "wx_y": np.full(n_days, y, dtype=np.int32),
            "lat": np.full(n_days, lat, dtype=np.float32),
            "lon": np.full(n_days, lon, dtype=np.float32),
            "wx_alt": np.full(n_days, alt, dtype=np.float32),
            "date": dates,
        }
        for theme in NATIONAL_WEATHER_THEMES:
            payload = td.get(theme)
            fixed = np.full(n_days, np.nan, dtype=np.float32)
            if payload is not None:
                arr = _clean_gts_series(payload, theme)
                m = min(len(arr), n_days)
                fixed[:m] = arr[:m]
            cols[theme] = fixed
        frames.append(pd.DataFrame(cols))
        cid += 1
    raw_df = pd.concat(frames, ignore_index=True)
    # Interpolate rare single-day NVE glitches
    for c in NATIONAL_WEATHER_THEMES:
        raw_df[c] = raw_df.groupby("cell_id")[c].transform(lambda s: s.interpolate(limit=5))
    return raw_df


def _compute_cell_features(raw_df: pd.DataFrame, normals: Mapping | None = None) -> pd.DataFrame:
    """Bucket model, phenology and annual rain normal. Every feature uses one cell only.

    `normals` are frozen climate normals from `fit_cell_weather_normals`. v3 always passes them; v2 had none.
    """
    feat_df = compute_climate_relative_weather_features(raw_df, normals=normals)
    if normals is not None:
        rain = {cell_id: n["cell_annual_rr_normal"] for cell_id, n in normals.items()}
        return feat_df.assign(cell_annual_rr_normal=feat_df["cell_id"].map(rain).astype(np.float32))
    # Cell annual precipitation normal (climate continentality/oceanicity proxy for habitat!)
    yr_rr = feat_df[feat_df["year"].between(2016, 2025)].groupby(["cell_id", "year"])["rr"].sum()
    cell_rr_norm = yr_rr.groupby("cell_id").median().rename("cell_annual_rr_normal").astype(np.float32)
    return feat_df.merge(cell_rr_norm, on="cell_id", how="left")


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch_national_weather(
    start_year: int = DATA_START_YEAR - 1,  # 2016 so 2017 gets prior-year summer carbon reserve!
    end_year: int = PROSPECTIVE_YEAR,       # includes 2026 for frozen prospective evaluation!
    force: bool = False,
) -> Path:
    """Daily NVE weather + bucket features for all of mainland Norway, one row per cell and day.

    Southern cells come first. Northern cells are appended with the next free `cell_id`s, so ids that
    enriched datasets already refer to never change.
    """
    out_dir = PROCESSED_DIR / "national" / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"nve_national_raw_{start_year}_{end_year}.parquet"
    feat_path = out_dir / f"nve_national_features_{start_year}_{end_year}.parquet"

    if not raw_path.exists() or force:
        start_d = date(start_year - 1, 11, 1)  # Nov 2015 spin-up for 2016 snowpack/bucket
        end_d = min(date(end_year, 12, 31), date.today())
        pts = build_national_weather_mesh()
        print(f"[weather_nat] Probing {len(pts)} cells across South/Mid Norway ({start_d} .. {end_d}) ...")
        raw_map = asyncio.run(_fetch_mesh_async(pts, start_d.isoformat(), end_d.isoformat()))
        raw_df = _payloads_to_frames(raw_map, pts, start_d, end_d, first_cell_id=0)
        _write_parquet_atomic(raw_df, raw_path)
    else:
        raw_df = pd.read_parquet(raw_path)

    cells = raw_df[["wx_x", "wx_y"]].drop_duplicates().to_numpy()
    if cells[:, 1].max() < NORTH_MESH_YMIN + 2 * NORTH_BOX_M:
        # Same period as the cached cells, so every cell has identical dates and normals
        start_d, end_d = raw_df["date"].min().date(), raw_df["date"].max().date()
        pts = resolve_to_nve_cells(build_northern_weather_mesh(cells))
        print(f"[weather_nat] Probing {len(pts)} northern cells ({start_d} .. {end_d}) ...")
        raw_map = asyncio.run(_fetch_mesh_async(pts, start_d.isoformat(), end_d.isoformat()))
        north = _payloads_to_frames(raw_map, pts, start_d, end_d, first_cell_id=int(raw_df["cell_id"].max()) + 1)
        north["date"] = north["date"].astype(raw_df["date"].dtype)
        raw_df = pd.concat([raw_df, north], ignore_index=True)
        _write_parquet_atomic(raw_df, raw_path)
        print(f"[weather_nat] Added {north['cell_id'].nunique()} northern land cells -> {raw_path}")

    cached = pd.read_parquet(feat_path) if feat_path.exists() and not force else None
    todo = raw_df if cached is None else raw_df[~raw_df["cell_id"].isin(cached["cell_id"].unique())]
    if todo.empty:
        print(f"[weather_nat] Using cached national weather features -> {feat_path}")
        return feat_path

    print(f"[weather_nat] Running 2-layer soil-water bucket & phenology for {todo['cell_id'].nunique()} cells ...")
    feat_df = _compute_cell_features(todo)
    if cached is not None:
        feat_df = pd.concat([cached, feat_df[cached.columns].astype(cached.dtypes.to_dict())], ignore_index=True)
    _write_parquet_atomic(feat_df, feat_path)
    print(f"[weather_nat] Saved climate-relative weather table ({feat_df.shape}) -> {feat_path}")
    return feat_path


