"""Fruiting multipliers for all 626 national weather cells, as compact binary grids for the website.

Writes to `outputs/norway/`:
- `timing_autumn_2024.bin`, `timing_autumn_2025.bin`  1 July - 15 November, every 4th day (35 days)
- `timing_2022.bin` .. `timing_2026.bin`               1 June - 30 November, every day (183 days)
- `timing_live.bin`                                   today and the next 9 days, from NVE's own forecast
- `norway_manifest.json`                              species, tile archives, weather cells, dates and scales

Binary format, little-endian, arrays in row-major order:

    offset  type  content
    0       4s    magic "SCTG"
    4       u32   version (1)
    8       u32   n_cells
    12      u32   n_species
    16      u32   n_classes (moisture classes)
    20      u32   n_days
    24      u8    multiplier x 40, [cell][species][class][day]
    then    8 bytes per [cell][day]:
            i16 rr_14d   rain and snowmelt the last 14 days, 0.1 mm
            u8  humus_14d  humus layer moisture, %
            u8  root_28d   root zone moisture, %
            i16 tm_14d   mean temperature the last 14 days, 0.1 degrees C
            u8  frost_14d  days below 0 degrees C the last 14 days
            u8  snow_dm  snow water equivalent, dm of snow at 100 kg/m3 (= mm / 10, so 1 unit is 10 mm of water)

    python -m soppsted.national_timing_export [--live-only | --daily-only]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from soppsted.config import (
    DATA_START_YEAR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROSPECTIVE_YEAR,
    TARGET_SPECIES,
)
from soppsted.hydrology import physiological_season_gate
from soppsted.ingest.weather_national import (
    GTS_BASE,
    _clean_gts_series,
    _compute_cell_features,
)
from soppsted.model_v2 import (
    LAPSE_SOURCES,
    SPECIES_TO_IDX,
    TIMING_V2_FEATURES,
    _logit,
    load_v2_bundle,
)

OUT_DIR = OUTPUT_DIR / "norway"
WEATHER_DIR = PROCESSED_DIR / "national" / "weather"
WEATHER_FEATURES = WEATHER_DIR / f"nve_national_features_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"
WEATHER_RAW = WEATHER_DIR / f"nve_national_raw_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"
MANIFEST = OUT_DIR / "norway_manifest.json"
BASE_URL = "https://data.soppsted.com"

MAGIC = b"SCTG"
FORMAT_VERSION = 1
N_CLASSES = 4
MULT_SCALE = 40.0
MULT_MAX = 5.5  # the model's own ceiling, as in `timing_model.json`
LIVE_DAYS = 10
DAILY_YEARS = (2022, 2023, 2024, 2025, 2026)
WEATHER_DTYPE = np.dtype([
    ("rr_14d_x10", "<i2"), ("humus_14d", "u1"), ("root_28d", "u1"),
    ("tm_14d_x10", "<i2"), ("frost_14d", "u1"), ("snow_dm", "u1"),
])
WEATHER_COLUMNS = (
    {"cell_id", "date", "doy", "snow_swe", "frost_days_14d", "tm_14d", "rr_14d", "humus_14d", "root_28d"}
    | set(LAPSE_SOURCES.values())
    | (set(TIMING_V2_FEATURES) - set(LAPSE_SOURCES) - {"species_idx", "moisture_class"})
)

BOOKMARKS = {
    "Hele Norge": (15.0, 65.0, 5.0),
    "Oslomarka": (10.72, 60.02, 10.2),
    "Søndeled": (9.075, 58.761, 10.6),
    "Kristiansand": (7.95, 58.18, 10.2),
    "Stavanger": (5.85, 58.92, 10.0),
    "Bergen": (5.40, 60.38, 10.2),
    "Ålesund": (6.35, 62.45, 10.0),
    "Lillehammer": (10.45, 61.13, 10.0),
    "Trondheim": (10.35, 63.38, 10.2),
    "Bodø": (14.60, 67.28, 10.0),
    "Tromsø": (18.95, 69.65, 10.0),
    "Alta": (23.25, 69.93, 10.0),
}


# --- Scoring ------------------------------------------------------------------------------------


def multipliers(bundle: dict, weather: pd.DataFrame) -> np.ndarray:
    """Fruiting relative to normal, float [species][class][row of `weather`], before rounding."""
    base = weather.copy()
    # The grid is per weather cell, so temperatures are at the cell's own elevation
    for lapse, source in LAPSE_SOURCES.items():
        base[lapse] = base[source]
    out = np.empty((len(TARGET_SPECIES), N_CLASSES, len(base)), dtype=np.float64)
    for s, sp in enumerate(TARGET_SPECIES):
        gate = physiological_season_gate(
            base["tm_lapse_14d"].to_numpy(), base["frost_days_14d"].to_numpy(), base["snow_swe"].to_numpy(),
            base["doy"].to_numpy(), sp.season_start_doy, sp.season_end_doy,
        )
        for mc in range(N_CLASSES):
            x = base.assign(species_idx=SPECIES_TO_IDX[sp.slug], moisture_class=mc)[TIMING_V2_FEATURES]
            logit = _logit(bundle["timing_model"].predict_proba(x)[:, 1])
            out[s, mc] = np.clip(np.exp(logit - bundle["in_season_baselines"][sp.slug]) * gate, 0.0, MULT_MAX)
    return out


def encode_grid(mult: np.ndarray, weather: pd.DataFrame, n_cells: int, n_days: int) -> bytes:
    """Binary file for `weather` sorted by cell, then date. See the module docstring for the layout."""
    if len(weather) != n_cells * n_days:
        raise ValueError(f"expected {n_cells} x {n_days} rows, got {len(weather)}")
    header = MAGIC + np.array([FORMAT_VERSION, n_cells, len(TARGET_SPECIES), N_CLASSES, n_days], dtype="<u4").tobytes()
    by_cell = mult.reshape(len(TARGET_SPECIES), N_CLASSES, n_cells, n_days).transpose(2, 0, 1, 3)
    body = np.round(np.clip(by_cell, 0.0, 255.0 / MULT_SCALE) * MULT_SCALE).astype(np.uint8)

    def scaled(column: str, factor: float, lo: int, hi: int) -> np.ndarray:
        values = weather[column].to_numpy(dtype=np.float64)
        if np.isnan(values).any():
            raise ValueError(f"{column} has missing values")
        return np.clip(np.round(values * factor), lo, hi)

    wx = np.empty(len(weather), dtype=WEATHER_DTYPE)
    wx["rr_14d_x10"] = scaled("rr_14d", 10.0, -32768, 32767)
    wx["humus_14d"] = scaled("humus_14d", 1.0, 0, 255)
    wx["root_28d"] = scaled("root_28d", 1.0, 0, 255)
    wx["tm_14d_x10"] = scaled("tm_14d", 10.0, -32768, 32767)
    wx["frost_14d"] = scaled("frost_days_14d", 1.0, 0, 255)
    wx["snow_dm"] = scaled("snow_swe", 0.1, 0, 255)
    return header + body.tobytes() + wx.tobytes()


def decode_grid(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(multipliers [cell][species][class][day], weather records [cell][day]) from a timing file."""
    if data[:4] != MAGIC:
        raise ValueError("not a Soppsted timing grid")
    version, cells, species, classes, days = np.frombuffer(data, "<u4", 5, offset=4).tolist()
    if version != FORMAT_VERSION:
        raise ValueError(f"unknown version {version}")
    n = cells * species * classes * days
    if len(data) != 24 + n + cells * days * WEATHER_DTYPE.itemsize:
        raise ValueError("wrong file size")
    mult = np.frombuffer(data, np.uint8, n, offset=24).reshape(cells, species, classes, days) / MULT_SCALE
    return mult, np.frombuffer(data, WEATHER_DTYPE, offset=24 + n).reshape(cells, days)


def write_grid(name: str, bundle: dict, weather: pd.DataFrame, dates: list[pd.Timestamp]) -> dict:
    """Score `weather` on `dates` for every cell. Returns the manifest entry."""
    rows = weather[weather["date"].isin(dates)].sort_values(["cell_id", "date"])
    n_cells = rows["cell_id"].nunique()
    data = encode_grid(multipliers(bundle, rows), rows, n_cells, len(dates))
    path = OUT_DIR / f"{name}.bin"
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    mult, _ = decode_grid(data)
    print(f"[timing] {path.name}: {n_cells} cells x {len(dates)} days, {len(data) / 1e6:.2f} MB, "
          f"mean multiplier {mult.mean():.2f}, max {mult.max():.2f}", flush=True)
    return {"file": path.name, "dates": [d.strftime("%Y-%m-%d") for d in dates]}


def write_daily_seasons(bundle: dict, weather: pd.DataFrame) -> dict[str, dict]:
    """One grid per year with every day from 1 June to 30 November. Returns the manifest's `daily_seasons`."""
    first_trained, last_trained = bundle["train_years"]
    seasons = {}
    for year in DAILY_YEARS:
        dates = list(pd.date_range(f"{year}-06-01", f"{year}-11-30", freq="D"))
        # A year the model has learned from fits better than a forecast would, and the apps must say so
        seasons[str(year)] = write_grid(f"timing_{year}", bundle, weather, dates) | {
            "trained_on_year": first_trained <= year <= last_trained
        }
    return seasons


# --- Live forecast ------------------------------------------------------------------------------


def _fetch_recent(raw: pd.DataFrame, first: date, last: date, threads: int = 8) -> pd.DataFrame:
    """NVE's daily rain and temperature, history and forecast, for every cell between two dates.

    Every cell gets its own forecast. Interpolating from a subset would smear out rain in the western fjords,
    where it varies more between neighbouring cells than the forecast changes from day to day.
    """
    cells = raw.groupby("cell_id")[["wx_x", "wx_y", "lat", "lon", "wx_alt"]].first()
    dates = pd.date_range(first, last, freq="D")

    with httpx.Client(timeout=45.0, limits=httpx.Limits(max_connections=threads)) as client:
        def series(job: tuple[int, int, int, str]) -> np.ndarray:
            _, x, y, theme = job
            for attempt in range(5):
                try:
                    resp = client.get(f"{GTS_BASE}/{x}/{y}/{first}/{last}/{theme}.json")
                    resp.raise_for_status()
                    values = _clean_gts_series(resp.json(), theme)
                    if len(values) != len(dates):
                        raise ValueError(f"{len(values)} days from NVE, expected {len(dates)}")
                    return values
                except httpx.HTTPError:
                    if attempt == 4:
                        raise
                    time.sleep(1.0 * (attempt + 1))
            raise AssertionError("unreachable")

        jobs = [(cid, int(c.wx_x), int(c.wx_y), theme) for cid, c in cells.iterrows() for theme in ("tm", "rr")]
        with ThreadPoolExecutor(threads) as pool:
            fetched = dict(zip([(j[0], j[3]) for j in jobs], pool.map(series, jobs)))

    recent = pd.concat([
        pd.DataFrame({"cell_id": cid, **c.to_dict(), "date": dates, "tm": fetched[cid, "tm"], "rr": fetched[cid, "rr"]})
        for cid, c in cells.iterrows()
    ], ignore_index=True)
    # tm = kept strict: a gap here would silently become a wrong forecast
    share = recent[["tm", "rr"]].isna().any(axis=1).mean()
    if share > 0.01:
        raise RuntimeError(f"NVE returned {share:.1%} missing values between {first} and {last}")
    recent[["tm", "rr"]] = recent.groupby("cell_id")[["tm", "rr"]].transform(lambda s: s.interpolate(limit_direction="both"))
    return recent


def _features_for(cells: pd.DataFrame) -> pd.DataFrame:
    feat = _compute_cell_features(cells)
    return feat.loc[feat["date"] >= cells.attrs["keep_from"], sorted(WEATHER_COLUMNS)]


def live_weather(today: date) -> pd.DataFrame:
    """Weather features for today .. today+9 in every cell.

    The cached history since 2015 is extended with NVE's latest days and forecast, and the whole series runs
    through the training code. Climate normals and soil moisture are therefore the ones the model was trained on.
    """
    raw = pd.read_parquet(WEATHER_RAW, columns=["cell_id", "wx_x", "wx_y", "lat", "lon", "wx_alt", "date", "rr", "tm"])
    # The last cached days may have been a forecast when they were stored, so they are fetched again
    first = min(raw["date"].max().date(), today) - timedelta(days=10)
    recent = _fetch_recent(raw, first, today + timedelta(days=LIVE_DAYS - 1))
    recent["date"] = recent["date"].astype(raw["date"].dtype)
    full = pd.concat([raw[raw["date"] < pd.Timestamp(first)], recent[raw.columns]], ignore_index=True)

    ids = np.array_split(full["cell_id"].unique(), 14)
    parts = [full[full["cell_id"].isin(i)] for i in ids]
    for p in parts:
        p.attrs["keep_from"] = pd.Timestamp(today)
    with ProcessPoolExecutor(14) as pool:
        return pd.concat(pool.map(_features_for, parts), ignore_index=True)


# --- Manifest -----------------------------------------------------------------------------------


def _weather_cells() -> dict[str, list]:
    cells = json.loads((OUT_DIR / "weather_cell_normals.json").read_text())["cells"]
    keys = {"id": "cell_id", "lat": "lat", "lon": "lon", "x": "x_utm33", "y": "y_utm33", "alt": "alt_m"}
    return {short: [c[key] for c in cells] for short, key in keys.items()}


def write_manifest(timelines: dict, daily_seasons: dict) -> Path:
    from soppsted.national_tiles import (
        BOUNDS,
        HABITAT_ARCHIVES,
        MAX_ZOOM,
        MIN_ZOOM,
        SITE_TERRAIN_META,
        TREE_ARCHIVE,
        TREE_CHANNELS,
    )

    manifest = {
        "version": "3.0",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": BASE_URL,
        "species": [
            {
                "slug": s.slug, "name": s.norwegian_name, "scientific": s.scientific_name,
                "detectability": s.detectability,
                "season_start_doy": s.season_start_doy, "season_end_doy": s.season_end_doy,
            }
            for s in TARGET_SPECIES
        ],
        "tiles": {
            "minzoom": MIN_ZOOM, "maxzoom": MAX_ZOOM, "bounds": list(BOUNDS),
            "archives": {
                "hab": [f"{n}.pmtiles" for n in HABITAT_ARCHIVES],
                "meta": "site_meta.pmtiles", "extra": "site_extra.pmtiles",
                "terrain": "site_terrain.pmtiles", "trees": f"{TREE_ARCHIVE}.pmtiles", "trails": "trails.pmtiles",
            },
        },
        "bookmarks": {name: list(view) for name, view in BOOKMARKS.items()},
        "weather_cells": _weather_cells(),
        "timelines": timelines,
        "daily_seasons": daily_seasons,
        "timing_format": {
            "magic": MAGIC.decode(), "version": FORMAT_VERSION, "mult_scale": MULT_SCALE,
            "order": ["cell", "species", "class", "day"],
            "weather_fields": [
                {"name": "rr_14d", "type": "i16", "unit": "mm", "scale": 0.1},
                {"name": "humus_14d", "type": "u8", "unit": "%", "scale": 1},
                {"name": "root_28d", "type": "u8", "unit": "%", "scale": 1},
                {"name": "tm_14d", "type": "i16", "unit": "degC", "scale": 0.1},
                {"name": "frost_14d", "type": "u8", "unit": "days", "scale": 1},
                {"name": "snow_swe", "type": "u8", "unit": "mm water equivalent", "scale": 10},
            ],
        },
        # value = byte * max / 255
        "site_terrain_channels": SITE_TERRAIN_META["channels"],
        "site_trees_channels": {
            c: {"name": name, "max": 1.0 if name == "sr16_covered" else 100.0} for c, name in zip("rgba", TREE_CHANNELS, strict=True)
        },
    }
    tmp = MANIFEST.with_suffix(".part")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(MANIFEST)
    print(f"[timing] wrote {MANIFEST.name}, {MANIFEST.stat().st_size / 1024:.0f} KB")
    return MANIFEST


def export_national_timing(live_only: bool = False, daily_only: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_v2_bundle()
    if live_only:
        manifest = json.loads(MANIFEST.read_text())
        timelines, daily_seasons = manifest["timelines"], manifest["daily_seasons"]
    else:
        weather = pd.read_parquet(WEATHER_FEATURES, columns=sorted(WEATHER_COLUMNS))
        daily_seasons = write_daily_seasons(bundle, weather)
        if daily_only:
            return write_manifest(json.loads(MANIFEST.read_text())["timelines"], daily_seasons)
        timelines = {
            f"autumn_{year}": write_grid(
                f"timing_autumn_{year}", bundle, weather, list(pd.date_range(f"{year}-07-01", f"{year}-11-15", freq="4D"))
            )
            for year in (2024, 2025)
        }
        del weather
    today = date.today()
    started = time.time()
    live = live_weather(today)
    print(f"[timing] live weather for {live['cell_id'].nunique()} cells in {time.time() - started:.0f} s", flush=True)
    timelines["live_9d"] = write_grid("timing_live", bundle, live, list(pd.date_range(today, periods=LIVE_DAYS)))
    shutil.copyfile(OUTPUT_DIR / "backtest_report_v2.json", OUT_DIR / "backtest_report_v2.json")
    return write_manifest(timelines, daily_seasons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--live-only", action="store_true", help="refresh only the forecast")
    only.add_argument("--daily-only", action="store_true", help="rebuild only the daily seasons")
    args = parser.parse_args()
    export_national_timing(args.live_only, args.daily_only)


if __name__ == "__main__":
    main()
