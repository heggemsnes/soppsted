"""Verification of the national raster tiles, timing grids and manifest, and of the rules that build them.

Tests of the built files are skipped until `soppsted.national_tiles` and `soppsted.national_timing_export` have run.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache

import mercantile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pmtiles.reader import MmapSource, Reader, all_tiles
from pmtiles.tile import Compression, TileType
from pyproj import Transformer
from scipy.spatial import cKDTree

from soppsted import national_tiles as nt
from soppsted import national_timing_export as te
from soppsted import timing_v3
from soppsted.config import TARGET_SPECIES
from soppsted.hydrology import physiological_season_gate
from soppsted.release_v3 import BUNDLE_PATH, load_v3_bundle

REGIONS = {
    "Oslomarka": (10.72, 60.02),
    "Søndeled": (9.075, 58.80),
    "Bergen": (5.45, 60.36),
    "Lillehammer": (10.55, 61.13),
    "Trondheim": (10.25, 63.38),
    "Tromsø": (19.05, 69.63),
    "Alta": (23.35, 69.90),
}
ABROAD = {
    "Strömstad": (11.35, 58.95), "Östersund": (14.5, 63.2), "Kiruna": (20.5, 67.85),
    "Inari": (27.0, 68.9), "Murmansk": (32.5, 68.95), "North Sea": (3.5, 60.0),
}
SLUGS = [s.slug for s in TARGET_SPECIES]
needs_tiles = pytest.mark.skipif(
    not all((nt.OUT_DIR / f"{n}.pmtiles").exists() for n in nt.ARCHIVES), reason="national tiles are not built"
)
TIMING_FILES = ("timing_autumn_2024", "timing_autumn_2025", "timing_live", *(f"timing_{year}" for year in te.DAILY_YEARS))
needs_timing = pytest.mark.skipif(
    not (BUNDLE_PATH.exists() and all((te.OUT_DIR / f"{n}.bin").exists() for n in TIMING_FILES)), reason="national timing is not built"
)


def _tile(name: str, z: int, x: int, y: int) -> np.ndarray | None:
    with (nt.OUT_DIR / f"{name}.pmtiles").open("rb") as f:
        data = Reader(MmapSource(f)).get(z, x, y)
    return None if data is None else np.array(Image.open(io.BytesIO(data)))


@lru_cache
def _region(place: str) -> dict[str, np.ndarray]:
    t = mercantile.tile(*REGIONS[place], 11)
    return {name: _tile(name, 11, t.x, t.y) for name in nt.ARCHIVES}


def _species(tiles: dict[str, np.ndarray]) -> np.ndarray:
    """(species, row, col)"""
    return np.concatenate([np.moveaxis(tiles[n], -1, 0) for n in nt.HABITAT_ARCHIVES])


# --- Archives -----------------------------------------------------------------------------------


@needs_tiles
@pytest.mark.parametrize("name", nt.ARCHIVES)
def test_header(name: str) -> None:
    with (nt.OUT_DIR / f"{name}.pmtiles").open("rb") as f:
        assert f.read(8) == b"PMTiles\x03"
        header = Reader(MmapSource(f)).header()
    assert (header["min_zoom"], header["max_zoom"]) == (5, 11)
    assert header["tile_type"] == TileType.PNG
    assert header["tile_compression"] == Compression.NONE
    assert header["internal_compression"] == Compression.GZIP
    assert header["clustered"]
    assert [header[k] / 1e7 for k in ("min_lon_e7", "min_lat_e7", "max_lon_e7", "max_lat_e7")] == list(nt.BOUNDS)


@needs_tiles
def test_archives_hold_the_same_tiles_and_every_tile_has_its_parent() -> None:
    listings = {}
    for name in nt.ARCHIVES:
        with (nt.OUT_DIR / f"{name}.pmtiles").open("rb") as f:
            listings[name] = {zxy for zxy, _ in all_tiles(MmapSource(f))}
    tiles = listings["site_meta"]
    assert all(other == tiles for other in listings.values())
    assert sum(z == 11 for z, _, _ in tiles) > 4000
    assert all((z - 1, x // 2, y // 2) in tiles for z, x, y in tiles if z > 5)


@needs_tiles
@pytest.mark.parametrize("place", REGIONS)
def test_region_has_forest_and_plausible_values(place: str) -> None:
    tiles = _region(place)
    assert all(t is not None and t.shape == (256, 256, 4) for t in tiles.values())
    alpha = tiles["site_meta"][..., 3]
    forest = alpha > 0
    assert forest.mean() > 0.1
    assert set(np.unique(alpha)) <= {0, 128, 255}
    assert np.array_equal(tiles["site_extra"][..., 3], alpha)
    assert np.array_equal(tiles["site_terrain"][..., 3] > 0, forest)
    habitat = _species(tiles)
    assert habitat.shape[0] == 16
    assert (habitat[:, forest] > 0).all() and (habitat[:, ~forest] == 0).all()
    assert (habitat[:, forest].std(axis=1) > 5).all()
    assert tiles["site_meta"][..., 0].max() <= 3
    assert len(np.unique(tiles["site_meta"][..., 0][forest])) >= 3
    assert tiles["site_terrain"][..., 0][forest].min() < 10  # a trail within 100 m somewhere


@needs_tiles
def test_species_follow_their_hosts_and_climate() -> None:
    mean = {p: dict(zip(SLUGS, _species(_region(p))[:, _region(p)["site_meta"][..., 3] > 0].mean(axis=1))) for p in REGIONS}
    broadleaf = {p: _region(p)["site_meta"][..., 1][_region(p)["site_meta"][..., 3] > 0].mean() for p in REGIONS}
    # Oak, beech and hazel belong to the southern coast. Spruce is not tested: the host classifier takes much of
    # the birch in Troms for spruce, which is a weakness of the model and not of the tiles.
    assert broadleaf["Søndeled"] > 5 * max(broadleaf["Tromsø"], broadleaf["Alta"], 0.2)
    # Beech and oak associates do not reach Troms and Finnmark; birch boletes do
    assert mean["Søndeled"]["svart_trompetsopp"] > 2 * mean["Alta"]["svart_trompetsopp"]
    for north in ("Tromsø", "Alta"):
        birch = max(mean[north]["brunskrubb"], mean[north]["rodskrubb"])
        assert birch > max(mean[north]["svart_trompetsopp"], mean[north]["blomkalsopp"], mean[north]["granmatriske"])


@needs_tiles
def test_trail_distance_matches_the_vertices() -> None:
    t = mercantile.tile(*REGIONS["Oslomarka"], 11)
    b = mercantile.xy_bounds(t)
    step = (b.right - b.left) / 256
    rows, cols = np.meshgrid(np.arange(8, 256, 24), np.arange(8, 256, 24), indexing="ij")
    x, y = Transformer.from_crs(3857, 25833, always_xy=True).transform(b.left + (cols + 0.5) * step, b.top - (rows + 0.5) * step)
    dist = cKDTree(np.load(nt.VERTICES)).query(np.column_stack([x.ravel(), y.ravel()]))[0].reshape(x.shape)
    tile = _region("Oslomarka")["site_terrain"][rows, cols]
    ok = tile[..., 3] > 0
    assert ok.sum() > 30
    assert np.abs(tile[..., 0][ok] - np.clip(np.round(dist[ok] / 10), 0, 255)).max() <= 1


@needs_tiles
def test_nothing_is_drawn_outside_norway() -> None:
    for place, (lon, lat) in ABROAD.items():
        t = mercantile.tile(lon, lat, 11)
        for name in ("site_meta", "site_terrain", "hab_group0"):
            image = _tile(name, 11, t.x, t.y)
            assert image is None or not image.any(), (place, name)


@needs_tiles
def test_overviews_summarise_the_full_resolution() -> None:
    t = mercantile.tile(*REGIONS["Lillehammer"], 8)
    full = np.zeros((2048, 2048), np.uint8)
    for r in range(8):
        for c in range(8):
            image = _tile("hab_group0", 11, t.x * 8 + c, t.y * 8 + r)
            if image is not None:
                full[r * 256:r * 256 + 256, c * 256:c * 256 + 256] = image[..., 0]
    assert np.array_equal(_tile("hab_group0", 8, t.x, t.y)[..., 0], nt.masked_mean(full, full > 0, 8))


# --- Rules --------------------------------------------------------------------------------------


def test_png_encoder_is_lossless() -> None:
    rng = np.random.default_rng(1)
    for image in (rng.integers(0, 256, (256, 256, 4), np.uint8), np.zeros((256, 256, 4), np.uint8)):
        image[:64] = 7
        assert np.array_equal(np.array(Image.open(io.BytesIO(nt.encode_png(image)))), image)


def test_habitat_overview_is_the_mean_of_the_forest_only() -> None:
    a = np.zeros((4, 4), np.uint8)
    a[0, 0] = 100                      # one forest pixel among four
    a[2:, 2:] = [[10, 20], [30, 40]]
    out = nt.overview("hab_group0", np.stack([a] * 4, axis=-1), a > 0, a > 0, 2)
    assert out[..., 0].tolist() == [[100, 0], [0, 25]]


def test_depth_to_water_outside_nibios_map() -> None:
    knots = {"deep": {"twi": [5.0, 10.0], "dtw_cm": [1000.0, 101.0]}, "all": {"twi": [5.0, 10.0], "dtw_cm": [800.0, 10.0]}}
    deep = nt.grid.DTW_DEEP
    mapped, best = nt.depth_to_water(
        np.array([1, 5, deep, deep, deep]), np.array([1, 1, 1, 1, 0]), np.array([5, 5, 5, 10, 10.0]), knots
    )
    assert mapped[:4].tolist() == [0.0, 87.0, 1000.0, 101.0]
    assert np.isnan(mapped[4])  # the habitat model was trained with missing values there
    assert best.tolist() == [0.0, 87.0, 1000.0, 101.0, 10.0]


def test_climate_normals_are_smooth_between_cells() -> None:
    cells = pd.DataFrame({"cell_gdd_normal": np.tile([500.0, 1500.0], 18)})
    xy = np.array([(x * 24_000.0, y * 24_000.0) for x in range(6) for y in range(6)])
    line = np.column_stack([np.full(400, 50_000.0), np.linspace(0, 120_000, 400)])
    out = nt.interpolate_normals(cells, cKDTree(xy), line)
    assert np.abs(np.diff(out["cell_gdd_normal"])).max() < 25  # per 300 m, where neighbours differ by 1000


# --- Habitat percentiles ------------------------------------------------------------------------


def test_byte_230_is_the_best_tenth_of_the_forest_area() -> None:
    rng = np.random.default_rng(5)
    logits, weights = rng.normal(-3.0, 0.8, 200_000).astype(np.float16), rng.uniform(0.1, 0.3, 200_000)
    quantiles = nt.histogram_quantiles(nt.logit_histogram(logits[None], weights)[0])
    assert quantiles.shape == (1001,) and (np.diff(quantiles) >= 0).all()
    none = np.zeros(len(logits), bool)
    out = nt.habitat_bytes(logits, none, none, quantiles, quantiles)
    assert out.min() >= 1
    for limit, share in ((191, 0.253), (230, 0.10), (242, 0.051)):
        assert abs(weights[out >= limit].sum() / weights.sum() - share) < 0.003


def test_forest_quantiles_weigh_pixels_by_area() -> None:
    logits = np.array([[-4.0, -2.0]], np.float16)
    quantiles = nt.histogram_quantiles(nt.logit_histogram(logits, np.array([3.0, 1.0]))[0])
    assert abs(quantiles[700] + 4.0) < 0.01 and abs(quantiles[800] + 2.0) < 0.01


def test_logits_outside_the_histogram_are_an_error() -> None:
    for bad in (np.nan, 9.0, -13.0):
        with pytest.raises(ValueError):
            nt.logit_histogram(np.array([[0.0, bad]]), np.ones(2))


def test_clear_cuts_and_the_fallback_model_have_their_own_rules() -> None:
    primary, fallback = np.linspace(-8, 2, 1001), np.linspace(-4, 0, 1001)
    logits = np.array([2.0, 2.0, -2.0, -1.0, -11.0], np.float16)
    use_fallback = np.array([False, False, False, True, False])
    cut = np.array([False, True, False, False, False])
    out = nt.habitat_bytes(logits, use_fallback, cut, primary, fallback)
    # The 75th percentile by the fallback model's own quantiles, the 60th by those of the primary one
    assert out.tolist() == [255, 64, 153, 191, 1]


def test_area_weights_follow_the_latitude() -> None:
    forest = np.zeros((nt.SIDE, nt.SIDE), bool)
    forest[0, :3] = forest[-1, 0] = True
    t = mercantile.tile(*REGIONS["Tromsø"], nt.BLOCK_ZOOM)
    b = mercantile.bounds(t)
    weights = nt.area_weights(t, forest)
    assert np.allclose(weights, np.cos(np.radians([b.north] * 3 + [b.south])) ** 2, atol=1e-4)


@needs_tiles
def test_habitat_covers_the_forest_and_nothing_else() -> None:
    for place in ("Søndeled", "Alta"):
        habitat = _species(_region(place))
        forest = _region(place)["site_meta"][..., 3] > 0
        assert ((habitat > 0) == forest).all()


# --- Timing grids -------------------------------------------------------------------------------


def _manifest() -> dict:
    return json.loads(te.MANIFEST.read_text())


@needs_timing
@pytest.mark.parametrize(("key", "n_days"), [("autumn_2024", 35), ("autumn_2025", 35), ("live_9d", 10)])
def test_timing_file_layout(key: str, n_days: int) -> None:
    entry = _manifest()["timelines"][key]
    data = (te.OUT_DIR / entry["file"]).read_bytes()
    assert data[:4] == b"SCTG"
    assert np.frombuffer(data, "<u4", 5, offset=4).tolist() == [1, 626, 16, 4, n_days]
    assert len(data) == 24 + 626 * 16 * 4 * n_days + 626 * n_days * 8
    assert len(entry["dates"]) == n_days == len(set(entry["dates"]))
    mult, weather = te.decode_grid(data)
    assert 0.0 <= mult.min() and mult.max() <= 5.5
    assert weather["humus_14d"].max() <= 100 and weather["frost_14d"].max() <= 14
    assert -400 < weather["tm_14d_x10"].min() and weather["tm_14d_x10"].max() < 300


@needs_timing
@pytest.mark.parametrize("year", te.DAILY_YEARS)
def test_daily_season_has_every_day_from_june_to_november(year: int) -> None:
    entry = _manifest()["daily_seasons"][str(year)]
    assert entry["dates"] == [d.strftime("%Y-%m-%d") for d in pd.date_range(f"{year}-06-01", f"{year}-11-30")]
    data = (te.OUT_DIR / entry["file"]).read_bytes()
    assert data[:4] == b"SCTG"
    assert np.frombuffer(data, "<u4", 5, offset=4).tolist() == [1, 626, 16, 4, 183]
    mult, weather = te.decode_grid(data)  # also checks the file size
    assert 0.0 <= mult.min() and 1.0 < mult.max() <= 5.5
    assert weather["humus_14d"].max() <= 100 and weather["frost_14d"].max() <= 14
    # Two-week means and sums move a little from day to day, so a jump would mean days out of order
    assert np.abs(np.diff(weather["tm_14d_x10"].astype(int), axis=1)).max() < 40


@needs_timing
@pytest.mark.parametrize("year", ["2024", "2025"])
def test_daily_season_agrees_with_the_four_day_grid(year: str) -> None:
    manifest = _manifest()
    daily, sparse = manifest["daily_seasons"][year], manifest["timelines"][f"autumn_{year}"]
    days = [daily["dates"].index(d) for d in sparse["dates"]]
    mult, weather = te.decode_grid((te.OUT_DIR / daily["file"]).read_bytes())
    old_mult, old_weather = te.decode_grid((te.OUT_DIR / sparse["file"]).read_bytes())
    assert np.array_equal(mult[..., days], old_mult)
    assert np.array_equal(weather[:, days], old_weather)


@needs_timing
@pytest.mark.parametrize(
    ("group", "key"), [("timelines", "autumn_2025"), *(("daily_seasons", str(year)) for year in te.DAILY_YEARS)]
)
def test_grid_holds_the_multipliers_of_the_model_exactly(group: str, key: str) -> None:
    """For 25 cells, every species, class and day is the byte `round(multipliers x 40)`."""
    manifest, bundle = _manifest(), load_v3_bundle()
    entry = manifest[group][key]
    data = (te.OUT_DIR / entry["file"]).read_bytes()
    _, records = te.decode_grid(data)
    cells, n_days = manifest["weather_cells"]["id"], len(entry["dates"])
    assert cells == bundle["timing_cell_ids"].tolist()
    picks = np.sort(np.random.default_rng(7).choice(len(cells), 25, replace=False))
    weather = pd.read_parquet(
        te.WEATHER_PATH, columns=te.WEATHER_COLUMNS,
        filters=[("cell_id", "in", [cells[c] for c in picks]), ("date", "in", list(pd.to_datetime(entry["dates"])))],
    ).sort_values(["cell_id", "date"])
    mult = timing_v3.multipliers(bundle, weather).reshape(16, 4, len(picks), n_days).transpose(2, 0, 1, 3)
    stored = np.frombuffer(data, np.uint8, len(cells) * 16 * 4 * n_days, offset=24).reshape(len(cells), 16, 4, n_days)
    assert np.array_equal(stored[picks], np.round(mult * 40).astype(np.uint8))
    for column, field in (("tm_14d", "tm_14d_x10"), ("rr_14d", "rr_14d_x10")):
        wanted = np.round(weather[column].to_numpy(np.float64) * 10).reshape(len(picks), n_days)
        assert np.array_equal(records[field][picks], wanted)


@needs_timing
def test_winter_forecast_is_consistent_with_the_season_gate() -> None:
    entry = _manifest()["timelines"]["live_9d"]
    mult, weather = te.decode_grid((te.OUT_DIR / entry["file"]).read_bytes())
    doy = np.array([pd.Timestamp(d).day_of_year for d in entry["dates"]])
    snow = np.where(weather["snow_dm"] > 0, 10.0, 0.0)  # at least 5 mm of water, so above the 3 mm limit
    for s, sp in enumerate(TARGET_SPECIES):
        gate = physiological_season_gate(
            weather["tm_14d_x10"] / 10 + 0.05, weather["frost_14d"], snow, doy[None, :], sp.season_start_doy, sp.season_end_doy
        )
        assert (mult[:, s] <= 5.5 * gate[:, None, :] + 0.05).all()


@needs_timing
def test_northern_autumn_ends_earlier() -> None:
    manifest = _manifest()
    lat = np.array(manifest["weather_cells"]["lat"])
    for year in ("2024", "2025"):
        entry = manifest["timelines"][f"autumn_{year}"]
        mult, weather = te.decode_grid((te.OUT_DIR / entry["file"]).read_bytes())
        october = [i for i, d in enumerate(entry["dates"]) if d[5:7] == "10"]
        north, south = lat > 69, lat < 60
        assert weather["tm_14d_x10"][north][:, october].mean() < weather["tm_14d_x10"][south][:, october].mean() - 20
        assert mult[north][..., october].mean() < 0.6 * mult[south][..., october].mean()


def test_manifest_schema() -> None:
    m = _manifest()
    assert m["version"] == "3.0"
    assert m["model_version"] == "v3.0"
    assert m["base_url"] == "https://data.soppsted.com"
    assert [s["slug"] for s in m["species"]] == SLUGS
    assert all(set(s) == {"slug", "name", "scientific", "detectability", "season_start_doy", "season_end_doy"} for s in m["species"])
    assert m["tiles"] == {
        "minzoom": 5, "maxzoom": 11, "bounds": [4.5, 57.9, 31.3, 71.25],
        "archives": {
            "hab": [f"hab_group{k}.pmtiles" for k in range(4)], "meta": "site_meta.pmtiles",
            "extra": "site_extra.pmtiles", "terrain": "site_terrain.pmtiles", "trees": "site_trees_sr16.pmtiles", "trails": "trails.pmtiles",
        },
    }
    assert len(m["bookmarks"]) == 12 and all(len(v) == 3 for v in m["bookmarks"].values())
    cells = m["weather_cells"]
    assert set(cells) == {"id", "lat", "lon", "x", "y", "alt"} and all(len(v) == 626 for v in cells.values())
    assert cells["id"] == sorted(cells["id"])  # the order of the binary grids
    assert {k: v["file"] for k, v in m["timelines"].items()} == {
        "autumn_2024": "timing_autumn_2024.bin", "autumn_2025": "timing_autumn_2025.bin", "live_9d": "timing_live.bin",
    }
    assert {k: (v["file"], v["trained_on_year"]) for k, v in m["daily_seasons"].items()} == {
        "2022": ("timing_2022.bin", True), "2023": ("timing_2023.bin", True), "2024": ("timing_2024.bin", True),
        "2025": ("timing_2025.bin", True), "2026": ("timing_2026.bin", False),
    }
    assert m["site_terrain_channels"]["r"]["max"] == 2550.0
    assert m["site_trees_channels"] == {
        "r": {"name": "sr16_furu", "max": 100.0}, "g": {"name": "sr16_lauv", "max": 100.0},
        "b": {"name": "sr16_gran", "max": 100.0}, "a": {"name": "sr16_covered", "max": 1.0},
    }
