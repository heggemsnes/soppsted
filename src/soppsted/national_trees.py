"""`site_trees_sr16.pmtiles`: how much of the forest is spruce, pine and broadleaves, from NIBIO SR16, z5-11.

SR16 is the national forest resource map: one tree species per 16 m pixel (`SRRTRESLAG`: 1 spruce, 2 pine,
3 broadleaves). The source is NIBIO's own county rasters. Their map service (`cgi-bin/sr16`) shows the same data, but
as rendered colours, and needs over a minute for a chunk of 2000 x 2000 pixels.

The tiles and the forest pixels are exactly those of `site_meta.pmtiles`. Each forest pixel gets the shares of the
SR16 pixels in the 80 m around its centre. Only pixels with a species count, so water, bog and roads do not dilute them.

    R pine, G broadleaves, B spruce: shares that add up to exactly 255
    A 255 where SR16 has a species, 0 where it has none (R, G and B are then 0 as well)

    python -m soppsted.national_trees [--workers 10]
"""

from __future__ import annotations

import os

# Must be set before numpy loads, see `national_tiles`
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import io
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import mercantile
import numpy as np
import rasterio
from PIL import Image
from pmtiles.reader import MmapSource, Reader, all_tiles
from rasterio.windows import Window

from soppsted import national_tiles as nt
from soppsted.config import RAW_DIR
from soppsted.ingest.sr16 import ensure_county_layers

META_PATH = nt.OUT_DIR / "site_meta.pmtiles"
TREES_PATH = nt.OUT_DIR / f"{nt.TREE_ARCHIVE}.pmtiles"

SPECIES_LAYER = "SRRTRESLAG"
COUNTIES = ("03", "11", "15", "18", "31", "32", "33", "34", "39", "40", "42", "46", "50", "55", "56")
SR16_RES = 16
SPRUCE, PINE, BROADLEAF = 1, 2, 3
CHANNEL_CLASSES = (PINE, BROADLEAF, SPRUCE)  # R, G, B
REACH = 2  # SR16 pixels to each side of the centre: 5 x 5, or 80 m

ReadClasses = Callable[[int, int, int, int], np.ndarray]


# --- site_meta ----------------------------------------------------------------------------------


def tile_ids(path: Path) -> set[tuple[int, int, int]]:
    with path.open("rb") as f:
        return {zxy for zxy, _ in all_tiles(MmapSource(f))}


def meta_blocks() -> list[mercantile.Tile]:
    """The z8 blocks with forest."""
    shift = nt.MAX_ZOOM - nt.BLOCK_ZOOM
    keys = {(x >> shift, y >> shift) for z, x, y in tile_ids(META_PATH) if z == nt.MAX_ZOOM}
    return [mercantile.Tile(x, y, nt.BLOCK_ZOOM) for x, y in sorted(keys)]


def meta_block(tile: mercantile.Tile) -> np.ndarray:
    """The z11 pixels of `site_meta` in one block."""
    per_side = nt.SIDE // nt.TILE
    out = np.zeros((nt.SIDE, nt.SIDE, 4), dtype=np.uint8)
    with META_PATH.open("rb") as f:
        reader = Reader(MmapSource(f))
        for ty in range(per_side):
            for tx in range(per_side):
                data = reader.get(nt.MAX_ZOOM, tile.x * per_side + tx, tile.y * per_side + ty)
                if data is not None:
                    at = (slice(ty * nt.TILE, (ty + 1) * nt.TILE), slice(tx * nt.TILE, (tx + 1) * nt.TILE))
                    out[at] = np.array(Image.open(io.BytesIO(data)))
    return out


# --- SR16 ---------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def county_files() -> tuple[Path, ...]:
    """The species raster of every county, about 145 MB in all. Files already on disk are kept."""
    with ThreadPoolExecutor(6) as pool:
        found = pool.map(lambda c: ensure_county_layers(c, RAW_DIR / "sr16", (SPECIES_LAYER,)), COUNTIES)
        return tuple(layers[SPECIES_LAYER] for layers in found)


def read_sr16(col0: int, row0: int, col1: int, row1: int) -> np.ndarray:
    """SR16 classes, 0 for none, in a box of the national 16 m grid: x = col * 16, y = row * 16 in UTM33.

    Rows run south to north, unlike in the files. Each county file is empty outside its county.
    """
    out = np.zeros((row1 - row0, col1 - col0), dtype=np.uint8)
    for path in county_files():
        with rasterio.open(path) as src:
            left, top = src.bounds.left / SR16_RES, src.bounds.top / SR16_RES
            if src.res != (SR16_RES, SR16_RES) or left % 1 or top % 1 or src.crs.to_epsg() != 25833:
                raise ValueError(f"{path.name} is not on the national 16 m grid")
            left, top = int(left), int(top)
            c0, c1 = max(col0, left), min(col1, left + src.width)
            r0, r1 = max(row0, top - src.height), min(row1, top)
            if c0 >= c1 or r0 >= r1:
                continue
            part = src.read(1, window=Window(c0 - left, top - r1, c1 - c0, r1 - r0))[::-1]
        known = (part >= SPRUCE) & (part <= BROADLEAF)
        out[r0 - row0:r1 - row0, c0 - col0:c1 - col0][known] = part[known]
    return out


def species_counts(x: np.ndarray, y: np.ndarray, read: ReadClasses = read_sr16) -> np.ndarray:
    """(n, 3) SR16 pixels of each class in `CHANNEL_CLASSES` in the 5 x 5 around each UTM33 point."""
    col, row = np.floor(x / SR16_RES).astype(int), np.floor(y / SR16_RES).astype(int)
    col0, row0 = col.min() - REACH, row.min() - REACH
    classes = read(col0, row0, col.max() + REACH + 1, row.max() + REACH + 1)
    r, c, side = row - row0 - REACH, col - col0 - REACH, 2 * REACH + 1
    out = np.empty((len(x), len(CHANNEL_CLASSES)), dtype=np.int64)
    for i, value in enumerate(CHANNEL_CLASSES):
        total = np.zeros((classes.shape[0] + 1, classes.shape[1] + 1), dtype=np.int32)
        np.cumsum(classes == value, axis=0, out=total[1:, 1:])
        np.cumsum(total[1:, 1:], axis=1, out=total[1:, 1:])
        out[:, i] = total[r + side, c + side] - total[r, c + side] - total[r + side, c] + total[r, c]
    return out


# --- Tiles --------------------------------------------------------------------------------------


def build_block(tile: mercantile.Tile, out_dir: Path) -> tuple[int, int]:
    """Save the tiles of one block. Returns (forest pixels, those that SR16 covers)."""
    forest = meta_block(tile)[..., 3] > 0
    mx, my = nt.block_pixel_centres(tile)
    r, c = np.nonzero(forest)
    x, y = nt._FROM_MERC.transform(mx[c], my[r])
    image = np.zeros((*forest.shape, 4), dtype=np.uint8)
    image[forest] = nt.pack_shares(species_counts(x, y))
    nt.write_block(out_dir / f"{tile.z}_{tile.x}_{tile.y}.zip", tile, ({nt.TREE_ARCHIVE: image}, forest, forest))
    return len(r), int((image[..., 3] > 0).sum())


def build(workers: int) -> None:
    blocks, started = meta_blocks(), time.time()
    print(f"[trees] SR16 species in {sum(p.stat().st_size for p in county_files()) / 1e6:.0f} MB from {len(COUNTIES)} counties", flush=True)
    forest = covered = 0
    with tempfile.TemporaryDirectory(prefix="sr16_trees_") as tmp:
        with ProcessPoolExecutor(workers) as pool:
            for i, (n, known) in enumerate(pool.map(build_block, blocks, [Path(tmp)] * len(blocks)), 1):
                forest, covered = forest + n, covered + known
                if i % 20 == 0 or i == len(blocks):
                    print(f"[trees] {i}/{len(blocks)} blocks after {time.time() - started:.0f} s", flush=True)
        _, counts, size = nt._pack_archive(nt.TREE_ARCHIVE, [Path(tmp) / f"{t.z}_{t.x}_{t.y}.zip" for t in blocks])
    if tile_ids(TREES_PATH) != tile_ids(META_PATH):
        raise RuntimeError(f"{TREES_PATH.name} and {META_PATH.name} do not hold the same tiles")
    print(f"[trees] SR16 covers {covered:,} of {forest:,} forest pixels, {covered / forest:.1%}")
    print(f"[trees] {TREES_PATH.name}: {size / 1e6:.1f} MB, {sum(counts.values())} tiles, per zoom {dict(sorted(counts.items()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=10, help="processes, each needs about 1 GB")
    build(parser.parse_args().workers)


if __name__ == "__main__":
    main()
