"""NIBIO SR16 forest statistics in the 80 m and 336 m around a point, for training points and map pixels alike.

Everything is counted on the national 16 m grid itself, in windows of 5 x 5 and 21 x 21 pixels around the pixel that
holds the point. `sr16_window_stats_points` cuts out one window per point, `sr16_window_stats_grid` uses integral images
for a whole map block. Both only produce integer sums, and `_features` turns the sums into features for both.

A pixel is forest if `SRRTRESLAG` has a species (1 spruce, 2 pine, 3 broadleaves). Per window:

    forest_share                             forest pixels / pixels in the window
    gran_share, furu_share                   spruce and pine pixels / forest pixels
    bonitet                                  mean site index (H40, m) of forest pixels. 0 is a value, see below
    age, height_m, basal_area, crown_cover   means of forest pixels that were not harvested in `year` or later

Codes in the files:

- Nodata is -9999 in all layers.
- `SRRBONITET` is 0 on 25 % of the forest and otherwise one of the H40 classes 6, 8, 11, 14, 17, 20 and 23. Missing
  values are -9999 (0.2 %), and the forest on 0 is lower and sparser than on 6, so 0 is kept as ground below the lowest
  class and counts in the mean.
- Age, height, basal area and crown cover are missing together on 1-3 % of the forest from Trøndelag and north, where
  species and site index are known. If that is all there is within 336 m, the point is flagged like a harvested one.
- `SRRGFWHAAR` is the year of the last harvest, and -9999 (never 0) where there was none.
- `SRRTREALDER`, `SRRGRFLATE` and `SRRMHOYDE` have the interval of the estimate in bands 2 and 3. Only band 1 is read.

SR16 sets harvested stands to age 0 and height 0, whatever the year of the find. That is why a stand cut in the year of
the find or later is left out. How much was left out is never a feature: "will be cut later" marks mature forest.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from soppsted.ingest.sr16 import SR16_LAYERS, SR16_SPECIES_LAYER, ensure_all_counties

MAP_YEAR = 2026
SR16_RES = 16
SPRUCE, PINE, BROADLEAF = 1, 2, 3
NODATA = -9999

WINDOWS = {"80m": 2, "336m": 10}  # pixels to each side of the centre: 5 x 5 and 21 x 21
MAX_REACH = max(WINDOWS.values())
HABITAT_SR16_FEATURES = [f"sr16_{v}_{w}" for w in ("80m", "336m") for v in (
    "gran_share", "furu_share", "forest_share", "age", "height_m", "basal_area", "crown_cover", "bonitet")]

# feature: (layer, divisor)
STRUCTURE = {
    "age": ("SRRTREALDER", 1.0),
    "height_m": ("SRRMHOYDE", 10.0),  # dm
    "basal_area": ("SRRGRFLATE", 1.0),
    "crown_cover": ("SRRKRONEDEK", 1.0),
}
BONITET_LAYER, HARVEST_LAYER = "SRRBONITET", "SRRGFWHAAR"
# Points are read together with their neighbours. The files are stored in strips as wide as the county, so a box that is
# wide and low decodes fewer pixels in vain than a square one
POINT_BOX = (256, 8_192)  # rows, cols
POINT_WORKERS = 3  # each reads the layers in parallel as well, and more of them only wait for each other

Patch = dict[str, np.ndarray]
ReadPatch = Callable[[int, int, int, int], Patch]
Sums = dict[str, np.ndarray]


@dataclass(frozen=True)
class Sr16Flags:
    """One boolean per point, in the shape of the input. The last two are never both set."""

    sr16_fallback_80m_to_336m: np.ndarray  # at least one 80 m feature is the 336 m value. Not set for dropped points
    sr16_no_forest_336m: np.ndarray  # no forest in 336 m
    sr16_harvest_masked_336m: np.ndarray  # forest in 336 m, but none with known structure that still stood in `year`

    @property
    def dropped(self) -> np.ndarray:
        """Not for the primary model: drop in training, score with the arm without SR16 on the map."""
        return self.sr16_no_forest_336m | self.sr16_harvest_masked_336m

    @property
    def counts(self) -> dict[str, int]:
        return {
            "fallback_80m_to_336m": int(self.sr16_fallback_80m_to_336m.sum()),
            "no_forest_336m": int(self.sr16_no_forest_336m.sum()),
            "harvest_masked_336m": int(self.sr16_harvest_masked_336m.sum()),
        }


# --- Rasters ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _County:
    paths: dict[str, Path]
    left: int  # in pixels of the national grid
    top: int
    width: int
    height: int


@lru_cache(maxsize=1)
def _counties() -> tuple[_County, ...]:
    return tuple(_open_county(paths) for paths in ensure_all_counties().values())


def _open_county(paths: dict[str, Path]) -> _County:
    grids = set()
    for layer in SR16_LAYERS:
        with rasterio.open(paths[layer]) as src:
            left, top = src.bounds.left / SR16_RES, src.bounds.top / SR16_RES
            if src.res != (SR16_RES, SR16_RES) or left % 1 or top % 1 or src.crs.to_epsg() != 25833:
                raise ValueError(f"{paths[layer].name} is not on the national 16 m grid")
            if src.nodata != NODATA:
                raise ValueError(f"{paths[layer].name} has nodata {src.nodata}, not {NODATA}")
            grids.add((int(left), int(top), src.width, src.height))
    if len(grids) != 1:
        raise ValueError(f"The layers next to {paths[SR16_SPECIES_LAYER].name} do not cover the same pixels")
    return _County(paths, *grids.pop())


def _read_band1(path: Path, window: Window) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, window=window)[::-1]


def read_patch(col0: int, row0: int, col1: int, row1: int, counties: tuple[_County, ...] | None = None) -> Patch:
    """All layers in a box of the national 16 m grid, as int16: x = col * 16, y = row * 16 in UTM33.

    Rows run south to north, unlike in the files. Each county file is empty outside its county, so a pixel gets all its
    layers from the county that has a species there, and is nodata in all of them if none has.
    """
    out = {layer: np.full((row1 - row0, col1 - col0), NODATA, dtype=np.int16) for layer in SR16_LAYERS}
    with ThreadPoolExecutor(len(SR16_LAYERS)) as pool:
        for county in _counties() if counties is None else counties:
            c0, c1 = max(col0, county.left), min(col1, county.left + county.width)
            r0, r1 = max(row0, county.top - county.height), min(row1, county.top)
            if c0 >= c1 or r0 >= r1:
                continue
            window = Window(c0 - county.left, county.top - r1, c1 - c0, r1 - r0)
            species = _read_band1(county.paths[SR16_SPECIES_LAYER], window)
            known = (species >= SPRUCE) & (species <= BROADLEAF)
            if not known.any():
                continue
            at = (slice(r0 - row0, r1 - row0), slice(c0 - col0, c1 - col0))
            out[SR16_SPECIES_LAYER][at][known] = species[known]
            others = [layer for layer in SR16_LAYERS if layer != SR16_SPECIES_LAYER]
            parts = pool.map(lambda layer: _read_band1(county.paths[layer], window), others)
            for layer, part in zip(others, parts, strict=True):
                np.copyto(out[layer][at], part, where=known, casting="unsafe")  # two layers are whole numbers in float32
    return out


# --- Sums over windows --------------------------------------------------------------------------


def _quantities(patch: Patch, year: np.ndarray | int) -> Sums:
    """What to add up per pixel. `year` is one number, or an array that broadcasts against the patch."""
    species, bonitet = patch[SR16_SPECIES_LAYER], patch[BONITET_LAYER]
    forest = (species >= SPRUCE) & (species <= BROADLEAF)
    rated = forest & (bonitet != NODATA)
    # Nodata in the harvest layer is negative, so never harvested. Requiring a bonitet as well guarantees that a window
    # with usable structure also has a bonitet
    usable = rated & ~(patch[HARVEST_LAYER] >= year)
    for layer, _ in STRUCTURE.values():
        usable &= patch[layer] != NODATA
    return {
        "forest": forest,
        "gran": species == SPRUCE,
        "furu": species == PINE,
        "rated": rated,
        "bonitet": np.where(rated, bonitet, 0),
        "usable": usable,
        **{name: np.where(usable, patch[layer], 0) for name, (layer, _) in STRUCTURE.items()},
    }


def _box_sums(values: np.ndarray, row: np.ndarray, col: np.ndarray) -> dict[str, np.ndarray]:
    """Sum of `values` in each of `WINDOWS` around the pixels (row, col), which are at least `MAX_REACH` from the edge."""
    # int32 may wrap around in a large patch, but the differences are still exact: no window comes near 2**31
    total = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.int32)
    np.cumsum(values, axis=0, dtype=np.int32, out=total[1:, 1:])
    np.cumsum(total[1:, 1:], axis=1, dtype=np.int32, out=total[1:, 1:])
    out = {}
    for name, reach in WINDOWS.items():
        r0, r1, c0, c1 = row - reach, row + reach + 1, col - reach, col + reach + 1
        out[name] = total[r1, c1] - total[r0, c1] - total[r1, c0] + total[r0, c0]
    return out


def _cut_sums(values: np.ndarray) -> dict[str, np.ndarray]:
    """The same for (n, 21, 21) windows that are already cut out."""
    out = {}
    for name, reach in WINDOWS.items():
        inner = slice(MAX_REACH - reach, MAX_REACH + reach + 1)
        out[name] = values[:, inner, inner].sum(axis=(1, 2), dtype=np.int32)
    return out


# --- Features -----------------------------------------------------------------------------------


def _mean(total: np.ndarray, n: np.ndarray, divisor: float = 1.0) -> np.ndarray:
    """total / n / divisor, NaN where n is 0."""
    return np.divide(total, n * divisor, out=np.full(n.shape, np.nan), where=n > 0).astype(np.float32)


def _features(sums: dict[str, Sums]) -> tuple[dict[str, np.ndarray], Sr16Flags]:
    """Features and flags from the sums per window, with the 80 m values that are missing copied from 336 m."""
    out: dict[str, np.ndarray] = {}
    for w, reach in WINDOWS.items():
        s = sums[w]
        out[f"sr16_forest_share_{w}"] = (s["forest"] / (2 * reach + 1) ** 2).astype(np.float32)
        out[f"sr16_gran_share_{w}"] = _mean(s["gran"], s["forest"])
        out[f"sr16_furu_share_{w}"] = _mean(s["furu"], s["forest"])
        out[f"sr16_bonitet_{w}"] = _mean(s["bonitet"], s["rated"])
        for name, (_, divisor) in STRUCTURE.items():
            out[f"sr16_{name}_{w}"] = _mean(s[name], s["usable"], divisor)

    near, far = sums["80m"], sums["336m"]
    no_forest = far["forest"] == 0
    masked = ~no_forest & (far["usable"] == 0)
    missing = {"gran_share": near["forest"] == 0, "furu_share": near["forest"] == 0, "bonitet": near["rated"] == 0}
    missing |= {name: near["usable"] == 0 for name in STRUCTURE}
    for name, where in missing.items():
        np.copyto(out[f"sr16_{name}_80m"], out[f"sr16_{name}_336m"], where=where)

    # No usable pixel is the widest of the three: without forest or bonitet there is none
    flags = Sr16Flags((near["usable"] == 0) & ~no_forest & ~masked, no_forest, masked)
    for name in HABITAT_SR16_FEATURES:
        if np.isnan(out[name][~flags.dropped]).any():
            raise AssertionError(f"{name} is NaN for points that are not dropped")
    return {name: out[name] for name in HABITAT_SR16_FEATURES}, flags


def _pixels(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Coordinates must be finite")
    return np.floor(x / SR16_RES).astype(np.int64), np.floor(y / SR16_RES).astype(np.int64)


def sr16_window_stats_points(
    xs_utm33: np.ndarray, ys_utm33: np.ndarray, years: np.ndarray | int, read: ReadPatch = read_patch
) -> tuple[pd.DataFrame, Sr16Flags]:
    """`HABITAT_SR16_FEATURES` as columns, one row per point in the order given, and the flags.

    `years` is the year of each find. Rows with `flags.dropped` have NaN where nothing is known.
    """
    x, y = np.asarray(xs_utm33, dtype=np.float64), np.asarray(ys_utm33, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("xs and ys must be 1D and equally long")
    year = np.broadcast_to(np.asarray(years), x.shape)
    if not np.isfinite(year.astype(np.float64)).all():
        raise ValueError("Every point needs a year")
    col, row = _pixels(x, y)

    reach = np.arange(-MAX_REACH, MAX_REACH + 1)

    def box_sums(index: np.ndarray) -> dict[str, Sums]:
        c, r = col[index], row[index]
        col0, row0 = int(c.min()) - MAX_REACH, int(r.min()) - MAX_REACH
        patch = read(col0, row0, int(c.max()) + MAX_REACH + 1, int(r.max()) + MAX_REACH + 1)
        at = ((r - row0)[:, None, None] + reach[:, None], (c - col0)[:, None, None] + reach)
        cut = {layer: values[at] for layer, values in patch.items()}
        sums: dict[str, Sums] = {w: {} for w in WINDOWS}
        for name, values in _quantities(cut, year[index][:, None, None]).items():
            for w, total in _cut_sums(values).items():
                sums[w][name] = total
        return sums

    if len(x) == 0:
        empty = np.zeros(0, dtype=bool)
        return pd.DataFrame({n: np.zeros(0, np.float32) for n in HABITAT_SR16_FEATURES}), Sr16Flags(empty, empty, empty)
    boxes = pd.DataFrame({"r": row // POINT_BOX[0], "c": col // POINT_BOX[1]}).groupby(["r", "c"]).indices.values()
    with ThreadPoolExecutor(POINT_WORKERS) as pool:
        parts = list(pool.map(box_sums, boxes))
    back = np.argsort(np.concatenate(list(boxes)))
    features, flags = _features(
        {w: {name: np.concatenate([part[w][name] for part in parts])[back] for name in parts[0][w]} for w in WINDOWS}
    )
    return pd.DataFrame(features), flags


def sr16_window_stats_grid(
    xs_utm33: np.ndarray, ys_utm33: np.ndarray, year: int = MAP_YEAR, read: ReadPatch = read_patch
) -> tuple[dict[str, np.ndarray], Sr16Flags]:
    """`HABITAT_SR16_FEATURES` for the pixels of one map block, `{name: float32 array}`, and the flags.

    1D `xs` and `ys` are the axes of a grid and give arrays of (len(ys), len(xs)). 2D arrays hold the coordinates of
    each pixel and give arrays of the same shape. A list of n forest pixels is passed as (1, n). The rasters are read for
    the whole box around the pixels, so pass one block at a time.
    """
    x, y = np.asarray(xs_utm33, dtype=np.float64), np.asarray(ys_utm33, dtype=np.float64)
    if x.ndim == y.ndim == 1:
        col, row = _pixels(x, y)
        col, row = np.broadcast_arrays(col[None, :], row[:, None])
    elif x.ndim == 2 and x.shape == y.shape:
        col, row = _pixels(x, y)
    else:
        raise ValueError("xs and ys must both be 1D, or 2D of the same shape")
    if col.size == 0:
        raise ValueError("No pixels")
    col0, row0 = int(col.min()) - MAX_REACH, int(row.min()) - MAX_REACH
    patch = read(col0, row0, int(col.max()) + MAX_REACH + 1, int(row.max()) + MAX_REACH + 1)
    sums: dict[str, Sums] = {w: {} for w in WINDOWS}
    for name, values in _quantities(patch, year).items():
        for w, total in _box_sums(values, row - row0, col - col0).items():
            sums[w][name] = total
    return _features(sums)
