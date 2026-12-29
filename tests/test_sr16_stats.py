"""Verification of `soppsted.sr16_stats`: the point path equals the map path, and both follow the rules for SR16.

Tests on the real rasters are skipped until `python -m soppsted.ingest.sr16` has run.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from soppsted import national_trees as trees
from soppsted import sr16_stats as sr16
from soppsted.config import RAW_DIR
from soppsted.ingest import sr16 as ingest

FEATURES = sr16.HABITAT_SR16_FEATURES
STRUCTURE = ("age", "height_m", "basal_area", "crown_cover")


def _on_disk() -> bool:
    root = RAW_DIR / "sr16"
    dirs = [root / ("oslo" if c == "03" else f"county_{c}") for c in ingest.SR16_COUNTIES]
    return all(any(d.glob(f"*_{layer}.tif")) for d in dirs for layer in ingest.SR16_LAYERS)


needs_rasters = pytest.mark.skipif(not _on_disk(), reason="SR16 is not downloaded")

# --- Point path against map path on the real rasters --------------------------------------------

REGIONS = {  # 125 points in each
    "Oslo/Akershus border": (10.80, 60.05),
    "Søndeled (Agder)": (9.075, 58.80),
    "Bergen (Vestland)": (5.45, 60.36),
    "Østerdalen (Innlandet)": (11.35, 61.45),
    "Trondheim (Trøndelag)": (10.35, 63.35),
    "Målselv (Troms)": (18.60, 69.05),
    "Alta (Finnmark)": (23.35, 69.90),
    "Pasvik (Finnmark)": (29.35, 69.25),
}
HALF_BOX = 6_000  # m


@lru_cache
def _sample(place: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x, y and year: 45 anywhere, up to 40 in harvested stands around the year of harvest, the rest on forest edges."""
    rng = np.random.default_rng(list(place.encode()))
    cx, cy = Transformer.from_crs(4326, 25833, always_xy=True).transform(*REGIONS[place])
    col0, row0, side = int((cx - HALF_BOX) // 16), int((cy - HALF_BOX) // 16), 2 * HALF_BOX // 16
    patch = sr16.read_patch(col0, row0, col0 + side, row0 + side)
    forest, harvest = patch["SRRTRESLAG"] > 0, patch["SRRGFWHAAR"]
    edge = np.zeros_like(forest)
    edge[:, 1:] = forest[:, 1:] != forest[:, :-1]

    def pick(where: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        r, c = np.nonzero(where)
        chosen = rng.choice(len(r), min(n, len(r)), replace=False)
        return r[chosen], c[chosen]

    cut = pick(forest & (harvest >= 2018), 40)
    edges = pick(edge, 80 - len(cut[0]))
    anywhere = pick(np.ones_like(forest), 45)
    r, c = (np.concatenate(v) for v in zip(cut, edges, anywhere, strict=True))
    year = rng.integers(2018, 2027, len(r))
    n = len(cut[0])
    year[:n] = np.clip(harvest[cut] + rng.integers(-1, 2, n), 2018, 2026)  # the year before, of and after
    inside = rng.uniform(0.01, 15.99, (2, len(r)))
    return (col0 + c) * 16 + inside[0], (row0 + r) * 16 + inside[1], year


def _assert_same(place: str) -> sr16.Sr16Flags:
    x, y, years = _sample(place)
    points, flags = sr16.sr16_window_stats_points(x, y, years)
    assert len(points) == 125
    for year in np.unique(years):
        of = years == year
        grid, grid_flags = sr16.sr16_window_stats_grid(x[of][None], y[of][None], year=int(year))
        for name in FEATURES:
            np.testing.assert_allclose(points[name].to_numpy()[of], grid[name][0], rtol=0, atol=1e-5, err_msg=name)
        for name in vars(flags):
            assert np.array_equal(getattr(flags, name)[of], getattr(grid_flags, name)[0]), name
    assert not points[~flags.dropped].isna().any().any()
    return flags


@needs_rasters
@pytest.mark.parametrize("place", REGIONS)
def test_points_equal_grid_on_real_rasters(place: str) -> None:
    _assert_same(place)


@needs_rasters
def test_the_thousand_points_cover_the_hard_cases() -> None:
    x, y, years = (np.concatenate(v) for v in zip(*(_sample(p) for p in REGIONS), strict=True))
    assert len(x) == 1000 and set(years) == set(range(2018, 2027))
    features, flags = sr16.sr16_window_stats_points(x, y, years)  # also: one call for points all over the country
    alone = [sr16.sr16_window_stats_points(*_sample(p))[0] for p in ("Søndeled (Agder)", "Pasvik (Finnmark)")]
    assert features.iloc[125:250].reset_index(drop=True).equals(alone[0])
    assert features.iloc[875:].reset_index(drop=True).equals(alone[1])
    assert flags.counts["fallback_80m_to_336m"] > 20 and flags.counts["no_forest_336m"] > 5
    now, _ = sr16.sr16_window_stats_points(x, y, 2026)
    assert (features["sr16_age_80m"] != now["sr16_age_80m"]).sum() > 50  # the harvest rule matters


@needs_rasters
def test_agrees_with_a_plain_loop_over_the_files() -> None:
    """GDAL looks up each of the 441 pixels by coordinate, and the rules are written out without the code under test."""
    x, y, years = (v[::12] for v in _sample("Søndeled (Agder)"))
    features, flags = sr16.sr16_window_stats_points(x, y, years)
    folder = RAW_DIR / "sr16" / "county_42"
    offsets = np.arange(-10, 11) * 16
    compared = 0
    for i in np.flatnonzero(~flags.dropped & ~flags.sr16_fallback_80m_to_336m):
        xy = [(x[i] + dx, y[i] + dy) for dy in offsets for dx in offsets]
        px = {}
        for layer in ingest.SR16_LAYERS:
            with rasterio.open(next(folder.glob(f"*_{layer}.tif"))) as src:
                px[layer] = np.array([v[0] for v in src.sample(xy, indexes=1)], dtype=float).reshape(21, 21)
        for w, cut in (("80m", slice(8, 13)), ("336m", slice(None))):
            p = {layer: v[cut, cut].ravel() for layer, v in px.items()}
            forest = np.isin(p["SRRTRESLAG"], (1, 2, 3))
            stands = forest & (p["SRRGFWHAAR"] < years[i]) & (p["SRRBONITET"] >= 0) & (p["SRRKRONEDEK"] >= 0)
            want = {
                "forest_share": forest.mean(),
                "gran_share": (p["SRRTRESLAG"][forest] == 1).mean(),
                "furu_share": (p["SRRTRESLAG"][forest] == 2).mean(),
                "bonitet": p["SRRBONITET"][forest & (p["SRRBONITET"] >= 0)].mean(),
                "age": p["SRRTREALDER"][stands].mean(),
                "height_m": p["SRRMHOYDE"][stands].mean() / 10,
                "basal_area": p["SRRGRFLATE"][stands].mean(),
                "crown_cover": p["SRRKRONEDEK"][stands].mean(),
            }
            for name, value in want.items():
                assert features.loc[i, f"sr16_{name}_{w}"] == pytest.approx(value, abs=1e-4), (i, name, w)
        compared += 1
    assert compared >= 5


@needs_rasters
def test_window_across_the_real_oslo_border_counts_both_counties() -> None:
    oslo, akershus = (sr16._counties()[ingest.SR16_COUNTIES.index(c)] for c in ("03", "32"))
    box = (oslo.left, oslo.top - oslo.height, oslo.left + oslo.width, oslo.top)
    a, b = (sr16.read_patch(*box, counties=(c,))["SRRTRESLAG"] > 0 for c in (oslo, akershus))
    assert not (a & b).any()  # no pixel is in two counties
    near = a[10:-10, 10:-10] & b[10:-10, 20:]  # Oslo, with Akershus 10 pixels to the east
    r, c = (v[:: len(v) // 50][:50] + 10 for v in np.nonzero(near))
    features, _ = sr16.sr16_window_stats_points((box[0] + c) * 16 + 8.0, (box[1] + r) * 16 + 8.0, 2026)
    for i in range(50):
        at = (slice(r[i] - 10, r[i] + 11), slice(c[i] - 10, c[i] + 11))
        assert a[at].any() and b[at].any()
        assert features["sr16_forest_share_336m"][i] == pytest.approx((a[at].sum() + b[at].sum()) / 441)


@needs_rasters
def test_species_agree_with_the_tree_tiles() -> None:
    x, y, years = _sample("Oslo/Akershus border")
    pine, broadleaf, spruce = trees.species_counts(x, y).T
    features, _ = sr16.sr16_window_stats_points(x, y, years)
    forest = pine + broadleaf + spruce
    assert np.allclose(features["sr16_forest_share_80m"], forest / 25)
    assert np.allclose(features["sr16_gran_share_80m"][forest > 0], spruce[forest > 0] / forest[forest > 0])
    assert np.allclose(features["sr16_furu_share_80m"][forest > 0], pine[forest > 0] / forest[forest > 0])


# --- The rules, on small made-up patches ---------------------------------------------------------


def _patch(side: int = 60) -> sr16.Patch:
    """Spruce everywhere: 80 years, 20 m, 30 m2/ha, 90 % crown cover, site index 14, never harvested."""
    values = {"SRRTRESLAG": 1, "SRRTREALDER": 80, "SRRMHOYDE": 200, "SRRGRFLATE": 30, "SRRKRONEDEK": 90,
              "SRRBONITET": 14, "SRRGFWHAAR": sr16.NODATA}
    return {layer: np.full((side, side), value, np.int16) for layer, value in values.items()}


def _reader(patch: sr16.Patch) -> sr16.ReadPatch:
    return lambda col0, row0, col1, row1: {k: v[row0:row1, col0:col1] for k, v in patch.items()}


def _one(patch: sr16.Patch, year: int, col: int = 30, row: int = 30) -> tuple[dict[str, float], dict[str, int]]:
    """Features and counts of one pixel, after checking that both paths agree on it."""
    x, y = np.array([col * 16 + 8.0]), np.array([row * 16 + 8.0])
    points, flags = sr16.sr16_window_stats_points(x, y, np.array([year]), _reader(patch))
    grid, grid_flags = sr16.sr16_window_stats_grid(x, y, year, _reader(patch))
    assert list(points) == list(grid) == FEATURES
    for name in FEATURES:
        np.testing.assert_array_equal(points[name].to_numpy(), grid[name][0])
    assert flags.counts == grid_flags.counts
    return points.iloc[0].to_dict(), flags.counts


NO_FLAGS = {"fallback_80m_to_336m": 0, "no_forest_336m": 0, "harvest_masked_336m": 0}


def test_feature_names() -> None:
    assert len(FEATURES) == len(set(FEATURES)) == 16
    assert FEATURES[:8] == [f"sr16_{v}_80m" for v in (
        "gran_share", "furu_share", "forest_share", "age", "height_m", "basal_area", "crown_cover", "bonitet")]
    assert not any("harvest" in name or "hogst" in name for name in FEATURES)
    assert ingest.SR16_COUNTIES == trees.COUNTIES


def test_shares_and_means_per_window() -> None:
    patch = _patch()
    patch["SRRTRESLAG"][28:33, 28] = 2  # 5 of the 25 are pine, 5 have no forest
    patch["SRRTRESLAG"][28:33, 29] = sr16.NODATA
    patch["SRRTREALDER"][28:33, 28] = 160
    patch["SRRTREALDER"][28:33, 29] = 999  # outside the forest, never counted
    patch["SRRBONITET"][28:33, 28] = 0  # a value, not nodata
    out, counts = _one(patch, 2026)
    assert counts == NO_FLAGS
    assert out["sr16_forest_share_80m"] == pytest.approx(20 / 25)
    assert out["sr16_gran_share_80m"] == pytest.approx(15 / 20)
    assert out["sr16_furu_share_80m"] == pytest.approx(5 / 20)
    assert out["sr16_age_80m"] == pytest.approx((15 * 80 + 5 * 160) / 20)
    assert out["sr16_bonitet_80m"] == pytest.approx(15 * 14 / 20)
    assert out["sr16_height_m_80m"] == pytest.approx(20.0)
    assert out["sr16_forest_share_336m"] == pytest.approx(436 / 441)
    assert out["sr16_age_336m"] == pytest.approx((431 * 80 + 5 * 160) / 436)


@pytest.mark.parametrize(("year", "masked"), [(2019, True), (2022, True), (2023, False)])
def test_stand_harvested_in_2022(year: int, masked: bool) -> None:
    patch = _patch()
    cut = (slice(28, 33), slice(30, 40))
    patch["SRRGFWHAAR"][cut] = 2022
    for layer in ("SRRTREALDER", "SRRMHOYDE", "SRRGRFLATE", "SRRKRONEDEK"):
        patch[layer][cut] = 0
    out, counts = _one(patch, year)
    assert counts == NO_FLAGS
    assert out["sr16_age_80m"] == pytest.approx(80 if masked else 80 * 10 / 25)
    assert out["sr16_height_m_80m"] == pytest.approx(20 if masked else 20 * 10 / 25)
    # Species, forest and site index are the same before and after
    assert out["sr16_forest_share_80m"] == 1 and out["sr16_gran_share_80m"] == 1 and out["sr16_bonitet_80m"] == 14


def test_structure_masked_at_80_m_comes_from_336_m() -> None:
    patch = _patch()
    patch["SRRGFWHAAR"][28:33, 28:33] = 2022
    patch["SRRTREALDER"][28:33, 28:33] = 0
    patch["SRRBONITET"][28:33, 28:33] = 20
    out, counts = _one(patch, 2020)
    assert counts == {**NO_FLAGS, "fallback_80m_to_336m": 1}
    assert all(out[f"sr16_{v}_80m"] == out[f"sr16_{v}_336m"] for v in STRUCTURE)
    assert out["sr16_age_80m"] == 80
    assert out["sr16_forest_share_80m"] == 1 and out["sr16_bonitet_80m"] == 20  # known at 80 m, so not copied


def test_no_forest_at_80_m_comes_from_336_m_except_its_share() -> None:
    patch = _patch()
    for values in patch.values():
        values[28:33, 28:33] = sr16.NODATA
    out, counts = _one(patch, 2026)
    assert counts == {**NO_FLAGS, "fallback_80m_to_336m": 1}
    assert out["sr16_forest_share_80m"] == 0
    assert out["sr16_forest_share_336m"] == pytest.approx(416 / 441)
    for name in ("gran_share", "furu_share", "bonitet", *STRUCTURE):
        assert out[f"sr16_{name}_80m"] == out[f"sr16_{name}_336m"]


def test_no_forest_within_336_m_is_flagged() -> None:
    patch = _patch()
    patch["SRRTRESLAG"][20:41, 20:41] = sr16.NODATA
    out, counts = _one(patch, 2026)
    assert counts == {**NO_FLAGS, "no_forest_336m": 1}
    assert out["sr16_forest_share_336m"] == 0
    _, counts = _one(patch, 2026, col=31)  # one column of the window is forest again
    assert counts == {**NO_FLAGS, "fallback_80m_to_336m": 1}


def test_everything_harvested_within_336_m_is_flagged_only_for_earlier_finds() -> None:
    patch = _patch()
    patch["SRRGFWHAAR"][:] = 2022
    assert _one(patch, 2022)[1] == {**NO_FLAGS, "harvest_masked_336m": 1}
    assert _one(patch, 2023)[1] == NO_FLAGS


def test_nodata_inside_the_forest_is_left_out() -> None:
    patch = _patch()
    patch["SRRBONITET"][28:33, 28] = patch["SRRKRONEDEK"][28:33, 28] = sr16.NODATA
    patch["SRRTREALDER"][28:33, 28] = 10
    out, counts = _one(patch, 2026)
    assert counts == NO_FLAGS
    assert (out["sr16_bonitet_80m"], out["sr16_crown_cover_80m"], out["sr16_age_80m"]) == (14, 90, 80)


def test_paths_agree_and_have_no_nan_on_random_patches() -> None:
    rng = np.random.default_rng(1)
    patch = _patch(200)
    coarse = lambda values, p: np.kron(rng.choice(values, (20, 20), p=p), np.ones((10, 10), np.int16)).astype(np.int16)  # noqa: E731
    patch["SRRTRESLAG"] = coarse([sr16.NODATA, 1, 2, 3], [0.6, 0.2, 0.1, 0.1])
    patch["SRRGFWHAAR"] = coarse([sr16.NODATA, 2019, 2022, 2025], [0.4, 0.2, 0.2, 0.2])
    patch["SRRTREALDER"] = rng.integers(0, 300, (200, 200), dtype=np.int16)
    patch["SRRBONITET"] = rng.choice([sr16.NODATA, 0, 6, 23], (200, 200)).astype(np.int16)
    axis = np.arange(10, 190) * 16 + 8.0
    x, y = np.meshgrid(axis, axis)
    for year in (2019, 2023, 2026):
        grid, grid_flags = sr16.sr16_window_stats_grid(axis, axis, year, _reader(patch))
        points, flags = sr16.sr16_window_stats_points(x.ravel(), y.ravel(), year, _reader(patch))
        assert flags.counts == grid_flags.counts and flags.counts["fallback_80m_to_336m"] > 0
        for name in FEATURES:
            assert grid[name].shape == (180, 180)
            np.testing.assert_array_equal(points[name].to_numpy(), grid[name].ravel())
        assert not points[~flags.dropped].isna().any().any()


def test_rejects_points_without_a_position_or_year() -> None:
    with pytest.raises(ValueError, match="finite"):
        sr16.sr16_window_stats_points(np.array([np.nan]), np.array([1.0]), 2026, _reader(_patch()))
    with pytest.raises(ValueError, match="year"):
        sr16.sr16_window_stats_points(np.array([1.0]), np.array([1.0]), np.array([np.nan]), _reader(_patch()))


# --- Files --------------------------------------------------------------------------------------


def _write_county(folder: Path, patch: sr16.Patch, keep: slice, left: int, top: int) -> sr16._County:
    """A county as NIBIO makes it: rows from the north, nodata outside `keep`, intervals in bands 2 and 3."""
    folder.mkdir()
    paths = {}
    for layer, values in patch.items():
        band = np.full(values.shape, sr16.NODATA, np.float32)
        band[:, keep] = values[:, keep]
        bands = 3 if layer in ("SRRTREALDER", "SRRGRFLATE", "SRRMHOYDE") else 1
        paths[layer] = folder / f"sr16_{layer}.tif"
        with rasterio.open(paths[layer], "w", driver="GTiff", width=values.shape[1], height=values.shape[0], count=bands,
                           dtype="float32" if layer in ("SRRKRONEDEK", "SRRGFWHAAR") else "int16", crs="EPSG:25833",
                           nodata=sr16.NODATA, transform=from_origin(left * 16, top * 16, 16, 16)) as dst:
            for i in range(bands):
                dst.write(band[::-1] + 1000 * i, i + 1)
    return sr16._open_county(paths)


def test_county_border_band_1_and_row_order(tmp_path: Path) -> None:
    patch = _patch()
    patch["SRRTREALDER"][:] = np.arange(60)[:, None] + 100  # older to the north
    west = _write_county(tmp_path / "west", patch, slice(0, 30), left=1000, top=460)
    east = _write_county(tmp_path / "east", patch, slice(30, 60), left=1000, top=460)
    read = lambda *box: sr16.read_patch(*box, counties=(west, east))  # noqa: E731
    whole = read(1000, 400, 1060, 460)
    assert all(np.array_equal(whole[layer], patch[layer]) for layer in patch)
    x, y = np.array([1030 * 16 + 1.0, 1030 * 16 + 1.0]), np.array([420 * 16 + 1.0, 440 * 16 + 1.0])
    features, flags = sr16.sr16_window_stats_points(x, y, 2026, read)
    assert flags.counts == NO_FLAGS
    assert (features[["sr16_forest_share_80m", "sr16_forest_share_336m"]] == 1).all().all()
    assert features["sr16_age_80m"].tolist() == [120, 140] and features["sr16_height_m_336m"].tolist() == [20, 20]


def test_a_failed_download_leaves_no_raster_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    name = f"sr16_32_{ingest.SR16_SPECIES_LAYER}.tif"
    with zipfile.ZipFile(tmp_path / "akershus_sr16.zip", "w") as zf:
        zf.writestr(name, b"raster" * 1000)
    found = ingest.ensure_county_layers("32", tmp_path, (ingest.SR16_SPECIES_LAYER,))
    target = tmp_path / "county_32" / name
    assert found == {ingest.SR16_SPECIES_LAYER: target} and target.read_bytes() == b"raster" * 1000

    target.unlink()

    def fail(src: object, dst: object, length: int) -> None:
        dst.write(b"half")
        raise OSError("connection lost")

    monkeypatch.setattr(ingest.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="connection lost"):
        ingest.ensure_county_layers("32", tmp_path, (ingest.SR16_SPECIES_LAYER,))
    assert list(target.parent.iterdir()) == []
