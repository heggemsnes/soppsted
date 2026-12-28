"""Checks for the all-Norway extent: geometry, raster tiles, weather mesh and AlphaEarth tile lookup.

Tests of downloaded data are skipped until `soppsted fetch` has run.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import Point

from soppsted.config import (
    HOST_TREE_GROUPS,
    NATIONAL_TRAIN_WKT,
    NATIONAL_UTM33_BOUNDS,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    TARGET_SPECIES,
)
from soppsted.ingest.alphaearth import assign_points_to_tiles
from soppsted.ingest.national_geo import (
    LAYER_NAMES,
    NATIONAL_TILES,
    NORTH_TILE,
    autumn_solar_ratio,
    latitude_and_convergence_grid,
    sample_national_dtm_and_naturskog,
)

GBIF_DIR = RAW_DIR / "gbif_v2"
WEATHER = PROCESSED_DIR / "national" / "weather" / "nve_national_features_2016_2026.parquet"
NORMALS = OUTPUT_DIR / "norway" / "weather_cell_normals.json"

needs_rasters = pytest.mark.skipif(
    not all((t.directory / f"{n}.tif").exists() for t in NATIONAL_TILES for n in LAYER_NAMES), reason="terrain is not downloaded"
)
needs_weather = pytest.mark.skipif(not (WEATHER.exists() and NORMALS.exists()), reason="weather is not downloaded")
needs_gbif = pytest.mark.skipif(
    not (GBIF_DIR / "terrestrial_bg_2026_FROZEN.parquet").exists(), reason="observations are not downloaded"
)

# lon, lat
MAINLAND = {
    "Lindesnes": (7.05, 57.98), "Søndeled": (9.075, 58.761), "Stad": (5.10, 62.19), "Lierne": (13.9, 64.4),
    "Bodø": (14.40, 67.28), "Røst": (12.08, 67.52), "Andenes": (16.12, 69.31), "Tromsø": (18.95, 69.65),
    "Kautokeino": (23.04, 69.01), "Hasvik": (22.16, 70.48), "Nordkapp": (25.78, 71.17), "Vardø": (31.10, 70.37),
    "Pasvik": (29.0, 69.10),
}
ABROAD = {"Stockholm": (18.07, 59.33), "Umeå": (20.26, 63.83), "Kiruna": (20.23, 67.86), "Rovaniemi": (25.7, 66.5)}


def test_extent_covers_mainland_norway_only() -> None:
    poly = wkt.loads(NATIONAL_TRAIN_WKT)
    assert poly.is_valid
    assert poly.exterior.is_ccw, "GBIF reads a clockwise ring as the rest of the world"
    for name, p in MAINLAND.items():
        assert poly.contains(Point(p)), name
    for name, p in ABROAD.items():
        assert not poly.contains(Point(p)), name


def test_tiles_span_the_national_grid() -> None:
    assert min(t.xmin for t in NATIONAL_TILES) == NATIONAL_UTM33_BOUNDS[0]
    assert max(t.xmax for t in NATIONAL_TILES) == NATIONAL_UTM33_BOUNDS[2]
    assert min(t.ymin for t in NATIONAL_TILES) == NATIONAL_UTM33_BOUNDS[1]
    assert max(t.ymax for t in NATIONAL_TILES) == NATIONAL_UTM33_BOUNDS[3]


def test_latitude_and_convergence_at_vardo() -> None:
    lat, conv = latitude_and_convergence_grid(NORTH_TILE)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True).transform(*MAINLAND["Vardø"])
    r, c = int((NORTH_TILE.ymax - y) // 100), int((x - NORTH_TILE.xmin) // 100)
    assert abs(math.degrees(lat[r, c]) - 70.37) < 0.001
    # Convergence ~ (lon - 15) * sin(lat)
    assert abs(math.degrees(conv[r, c]) - 16.1 * math.sin(math.radians(70.37))) < 0.3


def test_solar_ratio_at_71_north() -> None:
    lat = np.full(3, math.radians(71.0), dtype=np.float32)
    slope = np.radians([0.0, 15.0, 15.0]).astype(np.float32)
    aspect = np.radians([0.0, 180.0, 0.0]).astype(np.float32)  # flat, south-facing, north-facing
    flat, south, north = autumn_solar_ratio(slope, aspect, lat)
    assert abs(flat - 1.0) < 1e-5
    assert south > 1.4 and north < 0.6


@needs_rasters
def test_sampling_crosses_tile_boundary_without_a_seam() -> None:
    # y = 7140000 is where the southern raster ends
    ys = np.arange(7135050, 7145050, 100)
    elev = sample_national_dtm_and_naturskog(np.full(len(ys), 370050), ys)["dtm_elev"]
    assert elev.notna().all()
    step = elev.diff().abs()
    assert step.iloc[49:52].max() <= step.max() + 1e-6 and step.max() < 200
    outside = sample_national_dtm_and_naturskog(np.array([2_000_000]), np.array([7_000_000]))
    assert outside.isna().all(axis=None)


def test_alphaearth_lookup_uses_true_tile_containment() -> None:
    tiles = pd.DataFrame({
        "crs": ["EPSG:32634", "EPSG:32634"],
        "wgs84_west": [18.0, 20.0], "wgs84_east": [21.0, 24.0],
        "utm_west": [400000.0, 481920.0], "utm_east": [481920.0, 563840.0],
        "utm_south": [7700000.0, 7700000.0], "utm_north": [7781920.0, 7781920.0],
    })
    lon, lat = Transformer.from_crs("EPSG:32634", "EPSG:4326", always_xy=True).transform(
        [410000.0, 481000.0, 483000.0, 600000.0], [7780000.0, 7701000.0, 7780000.0, 7750000.0]
    )
    assert assign_points_to_tiles(tiles, np.array(lon), np.array(lat)).tolist() == [0, 0, 1, -1]
    # 25 E is inside this zone 34 square, but zone 34 tiles are empty past 24 E
    border = tiles.assign(utm_west=[400000.0, 581920.0], utm_east=[481920.0, 763840.0])
    assert assign_points_to_tiles(border, np.array([23.5, 25.0]), np.array([69.8, 69.8])).tolist() == [1, -1]


def test_downy_birch_is_a_host_tree() -> None:
    assert 9118014 in HOST_TREE_GROUPS["bjork"][1]  # Betula pubescens
    assert 5331886 not in HOST_TREE_GROUPS["bjork"][1]  # Betula liaotungensis


@needs_weather
def test_weather_covers_the_north_and_exports_normals() -> None:
    cells = pd.read_parquet(WEATHER, columns=["cell_id", "lat", "date"])
    per_cell = cells.groupby("cell_id").agg(lat=("lat", "first"), n=("date", "size"))
    assert (per_cell["lat"] >= 64.2).sum() >= 120
    assert per_cell["lat"].max() > 70.5
    assert per_cell["n"].nunique() == 1, "Every cell must cover the same days"
    normals = json.loads(NORMALS.read_text(encoding="utf-8"))
    assert normals["n_cells"] == len(per_cell) == len({c["cell_id"] for c in normals["cells"]})
    assert all(math.isfinite(v) for c in normals["cells"] for v in c.values())


@needs_gbif
def test_gbif_tables_are_national_and_keep_2026_quarantined() -> None:
    target_keys = {s.gbif_taxon_key for s in TARGET_SPECIES}
    for name, years in (("targets_2017_2025", (2017, 2025)), ("terrestrial_bg_2017_2025", (2017, 2025)),
                        ("targets_2026_FROZEN", (2026, 2026)), ("terrestrial_bg_2026_FROZEN", (2026, 2026))):
        df = pd.read_parquet(GBIF_DIR / f"{name}.parquet")
        assert df["obs_id"].is_unique
        assert df["year"].between(*years).all(), name
        assert df["lat"].max() > 70.5, name
        if "bg" in name:
            north = df[df["lat"] >= 64.2]
            assert not north["species_key"].isin(target_keys).any()
            assert north["month"].between(6, 11).all()
