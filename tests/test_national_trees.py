"""Verification of `site_trees_sr16.pmtiles` against NIBIO SR16 and `site_meta.pmtiles`, and of the rules that build it.

Tests of the built file are skipped until `soppsted.national_trees` has run.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import mercantile
import numpy as np
import pytest
import rasterio
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pmtiles.tile import Compression, TileType

from soppsted import national_tiles as nt
from soppsted import national_trees as trees

REGIONS = {
    "Oslomarka": (10.72, 60.02),
    "Søndeled": (9.075, 58.80),
    "Larvik": (10.03, 59.07),
    "Østerdalen": (11.35, 61.45),
    "Pasvik": (29.35, 69.25),
    "Bergen": (5.45, 60.36),
    "Trondheim": (10.25, 63.38),
    "Tromsø": (19.05, 69.63),
    "Alta": (23.35, 69.90),
}
needs_trees = pytest.mark.skipif(
    not (trees.TREES_PATH.exists() and trees.META_PATH.exists()), reason="site_trees_sr16.pmtiles is not built"
)


def _tile(path: Path, z: int, x: int, y: int) -> np.ndarray:
    with path.open("rb") as f:
        return np.array(Image.open(io.BytesIO(Reader(MmapSource(f)).get(z, x, y))))


@lru_cache
def _ids() -> set[tuple[int, int, int]]:
    return trees.tile_ids(trees.META_PATH)


@lru_cache
def _region(place: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`site_trees_sr16` bytes and UTM33 x and y of the forest pixels in the 3 x 3 tiles around a place."""
    centre, rows, mx, my = mercantile.tile(*REGIONS[place], nt.MAX_ZOOM), [], [], []
    size = 2 * nt.MERC_HALF / (nt.TILE << nt.MAX_ZOOM)
    for t in [centre, *mercantile.neighbors(centre)]:
        if (t.z, t.x, t.y) not in _ids():
            continue
        forest = _tile(trees.META_PATH, t.z, t.x, t.y)[..., 3] > 0
        r, c = np.nonzero(forest)
        rows.append(_tile(trees.TREES_PATH, t.z, t.x, t.y)[forest])
        mx.append(-nt.MERC_HALF + (t.x * nt.TILE + c + 0.5) * size)
        my.append(nt.MERC_HALF - (t.y * nt.TILE + r + 0.5) * size)
    return np.concatenate(rows).astype(int), *nt._FROM_MERC.transform(np.concatenate(mx), np.concatenate(my))


@lru_cache
def _share(place: str) -> dict[str, float]:
    """Mean share per species in percent of the forest that SR16 covers."""
    rows = _region(place)[0]
    furu, lauv, gran = rows[rows[:, 3] > 0][:, :3].mean(axis=0) / 2.55
    return {"furu": furu, "lauv": lauv, "gran": gran}


def _sample_sr16(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The SR16 class right at each point, read by GDAL and not by the code under test."""
    out = np.zeros(len(x), dtype=int)
    for path in trees.county_files():
        with rasterio.open(path) as src:
            left, bottom, right, top = src.bounds
            inside = np.flatnonzero((x > left) & (x < right) & (y > bottom) & (y < top))
            values = np.array([v[0] for v in src.sample(np.column_stack([x[inside], y[inside]]))], dtype=int)
        known = (values >= 1) & (values <= 3)
        out[inside[known]] = values[known]
    return out


# --- The archive --------------------------------------------------------------------------------


@needs_trees
def test_header_and_metadata() -> None:
    with trees.TREES_PATH.open("rb") as f:
        assert f.read(8) == b"PMTiles\x03"
        reader = Reader(MmapSource(f))
        header, metadata = reader.header(), reader.metadata()
    assert (header["min_zoom"], header["max_zoom"]) == (5, 11)
    assert header["tile_type"] == TileType.PNG
    assert header["tile_compression"] == Compression.NONE
    assert header["clustered"]
    assert metadata["channels"] == {"r": "sr16_furu*255", "g": "sr16_lauv*255", "b": "sr16_gran*255", "a": "sr16_covered*255"}
    assert "NIBIO SR16" in metadata["attribution"]


@needs_trees
def test_holds_exactly_the_tiles_of_site_meta() -> None:
    assert trees.tile_ids(trees.TREES_PATH) == _ids()
    assert len(_ids()) == 7601


@needs_trees
def test_shares_add_up_and_stay_inside_the_forest_at_every_zoom() -> None:
    rng = np.random.default_rng(3)
    ids = sorted(_ids())
    for zoom in range(nt.MIN_ZOOM, nt.MAX_ZOOM + 1):
        level = [i for i in ids if i[0] == zoom]
        for k in rng.choice(len(level), min(len(level), 25), replace=False):
            meta, tree = _tile(trees.META_PATH, *level[k]), _tile(trees.TREES_PATH, *level[k])
            assert tree.shape == (256, 256, 4) and tree.dtype == np.uint8
            assert not tree[meta[..., 3] == 0].any(), level[k]
            assert set(np.unique(tree[..., 3])) <= {0, 255}
            assert np.array_equal(tree[..., :3].sum(axis=-1, dtype=int), tree[..., 3]), level[k]


@needs_trees
@pytest.mark.parametrize("place", REGIONS)
def test_agrees_with_sr16_itself(place: str) -> None:
    """60 000 points per region. A pixel holds the 80 m around it, so single points differ, but the region must not."""
    rows, x, y = _region(place)
    assert (rows[:, 3] > 0).mean() > 0.98
    pick = np.random.default_rng(1).choice(len(rows), min(60_000, len(rows)), replace=False)
    truth = _sample_sr16(x[pick], y[pick])
    rows, truth = rows[pick][truth > 0], truth[truth > 0]
    assert (rows[:, 3] == 255).all()
    for channel, value in enumerate(trees.CHANNEL_CLASSES):
        assert abs(rows[:, channel].mean() / 2.55 - 100 * (truth == value).mean()) < 4
    assert (np.array(trees.CHANNEL_CLASSES)[rows[:, :3].argmax(axis=1)] == truth).mean() > 0.75


@needs_trees
def test_trees_grow_where_they_should() -> None:
    share = {place: _share(place) for place in REGIONS}
    assert share["Oslomarka"]["gran"] > 50 and share["Oslomarka"]["lauv"] < 20
    assert share["Østerdalen"]["gran"] + share["Østerdalen"]["furu"] > 90
    assert share["Søndeled"]["furu"] > 50
    assert share["Larvik"]["lauv"] > 30
    assert share["Tromsø"]["lauv"] > 90 and share["Tromsø"]["gran"] < 5
    assert share["Alta"]["lauv"] + share["Alta"]["furu"] > 95
    assert share["Pasvik"]["furu"] > 70


@needs_trees
@pytest.mark.parametrize("zoom", [8, 10])
def test_overviews_are_the_mean_of_the_covered_z11_forest(zoom: int) -> None:
    t = mercantile.tile(*REGIONS["Larvik"], zoom)
    factor = 1 << (nt.MAX_ZOOM - zoom)
    full = np.zeros((nt.TILE * factor, nt.TILE * factor, 4), np.uint8)
    for r in range(factor):
        for c in range(factor):
            if (nt.MAX_ZOOM, t.x * factor + c, t.y * factor + r) in _ids():
                full[r * nt.TILE:(r + 1) * nt.TILE, c * nt.TILE:(c + 1) * nt.TILE] = _tile(
                    trees.TREES_PATH, nt.MAX_ZOOM, t.x * factor + c, t.y * factor + r)
    cells = full.reshape(nt.TILE, factor, nt.TILE, factor, 4).transpose(0, 2, 1, 3, 4).reshape(nt.TILE, nt.TILE, -1, 4).astype(int)
    covered = (cells[..., 3] == 255).sum(axis=-1)
    stored = _tile(trees.TREES_PATH, zoom, t.x, t.y).astype(int)
    assert covered.any()
    assert np.array_equal(stored[..., 3] == 255, covered > 0)
    mean = cells[..., :3].sum(axis=2) / np.maximum(covered, 1)[..., None]
    assert np.abs(stored[..., :3] - mean).max() < 1


# --- Rules --------------------------------------------------------------------------------------


def test_shares_are_rounded_to_exactly_the_whole() -> None:
    amounts = np.array([[1, 1, 1], [25, 0, 0], [2, 3, 20], [0, 0, 0], [0, 1, 0], [1, 0, 6]])
    packed = nt.pack_shares(amounts)
    assert packed.tolist() == [[85, 85, 85, 255], [255, 0, 0, 255], [20, 31, 204, 255], [0, 0, 0, 0], [0, 255, 0, 255], [36, 0, 219, 255]]
    many = np.random.default_rng(2).integers(0, 26, (5000, 3))
    packed = nt.pack_shares(many).astype(int)
    known = many.sum(axis=1) > 0
    assert (packed[known, :3].sum(axis=1) == 255).all()
    assert np.abs(packed[known, :3] - many[known] * 255 / many[known].sum(axis=1, keepdims=True)).max() < 1


def test_counts_the_five_by_five_around_a_point() -> None:
    grid = np.zeros((40, 40), np.uint8)  # row 0 is the southernmost
    grid[10:15, 20:25] = trees.SPRUCE
    grid[12, 22], grid[15, 22], grid[10, 20] = trees.PINE, trees.BROADLEAF, 0

    def read(col0: int, row0: int, col1: int, row1: int) -> np.ndarray:
        return grid[row0:row1, col0:col1]

    # The middle of the stand, and one pixel further north
    x, y = np.array([22.5, 22.5, 5.0]) * 16, np.array([12.5, 13.9, 5.0]) * 16
    assert trees.species_counts(x, y, read).tolist() == [[1, 0, 23], [1, 1, 19], [0, 0, 0]]


@pytest.mark.skipif(not (trees.RAW_DIR / "sr16" / "oslo").exists(), reason="SR16 is not downloaded")
def test_reads_the_rasters_the_right_way_up() -> None:
    x, y = np.meshgrid(np.arange(255_000, 257_000, 16) + 8.0, np.arange(6_655_000, 6_657_000, 16) + 8.0)
    x, y = x // 16 * 16 + 8, y // 16 * 16 + 8
    col, row = int(x[0, 0] // 16), int(y[0, 0] // 16)
    ours = trees.read_sr16(col, row, col + x.shape[1], row + x.shape[0])
    assert len(np.unique(ours)) == 4
    assert np.array_equal(ours.ravel(), _sample_sr16(x.ravel(), y.ravel()))


def test_overview_ignores_open_land_and_forest_without_a_species() -> None:
    forest = np.ones((4, 4), bool)
    image = np.zeros((4, 4, 4), np.uint8)
    image[0, 0], image[2, 2], image[3, 3] = [200, 10, 45, 255], [255, 0, 0, 255], [0, 100, 155, 255]
    out = nt.overview(nt.TREE_ARCHIVE, image, forest, forest, 2)
    assert out[0, 0].tolist() == [200, 10, 45, 255]
    assert out[1, 1].tolist() == [128, 50, 77, 255]  # from 127.5, 50 and 77.5
    assert not out[0, 1].any() and not out[1, 0].any()


def test_block_is_split_into_tiles_and_packed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block = mercantile.Tile(135, 74, nt.BLOCK_ZOOM)
    forest = np.zeros((nt.SIDE, nt.SIDE), bool)
    forest[300:310, 600:700] = True  # inside the tile one down and two across
    image = np.zeros((nt.SIDE, nt.SIDE, 4), np.uint8)
    image[forest] = [150, 60, 45, 255]
    path = tmp_path / "8_135_74.zip"
    assert nt.write_block(path, block, ({nt.TREE_ARCHIVE: image}, forest, forest)) == 4  # one per zoom, z8-11
    monkeypatch.setattr(nt, "OUT_DIR", tmp_path)
    _, counts, _ = nt._pack_archive(nt.TREE_ARCHIVE, [path])
    assert counts == {z: 1 for z in range(5, 12)}
    out = tmp_path / "site_trees_sr16.pmtiles"
    assert (11, 135 * 8 + 2, 74 * 8 + 1) in trees.tile_ids(out)
    assert np.array_equal(_tile(out, 11, 135 * 8 + 2, 74 * 8 + 1), image[256:512, 512:768])
    top = _tile(out, 5, 135 // 8, 74 // 8)
    assert np.unique(top[top.any(axis=-1)], axis=0).tolist() == [[150, 60, 45, 255]]
