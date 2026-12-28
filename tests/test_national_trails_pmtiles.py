"""Verification of the nationwide trail tiles and trail vertices, and of the rules that build them.

The tests of the built files are skipped until `python -m soppsted.national_trails_pmtiles` has run.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import mercantile
import numpy as np
import pytest
import shapely
from pmtiles.reader import MmapSource, Reader, all_tiles
from pmtiles.tile import Compression, TileType
from pyproj import Transformer

from soppsted.national_trails_pmtiles import (
    MAX_TILE_BYTES,
    PMTILES,
    VERTICES,
    Lines,
    is_public_parking,
    merge_official_routes,
    parse_osm,
    road_kind,
    road_label,
    trail_kind,
    trail_vertices,
)

KINDS = {"marked", "path", "track", "road_major", "road_local", "parking"}
CITIES = {
    "Oslo": (10.72, 59.98),
    "Søndeled": (9.08, 58.76),
    "Bergen": (5.36, 60.39),
    "Trondheim": (10.33, 63.42),
    "Tromsø": (18.93, 69.66),
}
needs_tiles = pytest.mark.skipif(not PMTILES.exists(), reason="trails.pmtiles is not built")
needs_vertices = pytest.mark.skipif(not VERTICES.exists(), reason="trail_vertices_utm33.npy is not built")


# --- Built files --------------------------------------------------------------------------------


def _decode(tile: mercantile.Tile) -> dict:
    decoded = subprocess.run(
        ["tippecanoe-decode", str(PMTILES), str(tile.z), str(tile.x), str(tile.y)],
        check=True, capture_output=True, text=True,
    )
    return json.loads(decoded.stdout)


def _kinds_around(city: str, zoom: int = 14, radius_m: float = 5000.0) -> Counter:
    """Features by kind in the tiles within `radius_m` of a city. A line counts once per tile."""
    lon, lat = CITIES[city]
    dlat = radius_m / 111_200
    dlon = dlat / np.cos(np.radians(lat))
    tiles = list(mercantile.tiles(lon - dlon, lat - dlat, lon + dlon, lat + dlat, zoom))
    with PMTILES.open("rb") as f:
        reader = Reader(MmapSource(f))
        tiles = [t for t in tiles if reader.get(t.z, t.x, t.y) is not None]  # none at sea
    kinds: Counter = Counter()
    with ThreadPoolExecutor() as pool:
        for tile in pool.map(_decode, tiles):
            for layer in tile["features"]:
                assert layer["properties"]["layer"] == "trails"
                kinds.update(f["properties"]["k"] for f in layer["features"])
    return kinds


@needs_tiles
def test_header_and_metadata() -> None:
    with PMTILES.open("rb") as f:
        assert f.read(8) == b"PMTiles\x03"
        reader = Reader(MmapSource(f))
        header, metadata = reader.header(), reader.metadata()
    assert header["tile_type"] == TileType.MVT
    assert header["tile_compression"] == Compression.GZIP
    assert (header["min_zoom"], header["max_zoom"]) == (7, 14)
    # From the Skagerrak coast to Finnmark
    assert header["min_lon_e7"] < 5.0e7 and header["max_lon_e7"] > 31.0e7
    assert header["min_lat_e7"] < 58.0e7 and header["max_lat_e7"] > 71.0e7
    assert [layer["id"] for layer in metadata["vector_layers"]] == ["trails"]
    assert set(metadata["vector_layers"][0]["fields"]) == {"k", "n", "m"}
    assert "OpenStreetMap" in metadata["attribution"] and "Kartverket" in metadata["attribution"]


@needs_tiles
def test_no_features_were_dropped_to_save_space() -> None:
    """tippecanoe only drops from tiles over the limit, and then lists it under `strategies`."""
    with PMTILES.open("rb") as f:
        source = MmapSource(f)
        strategies = Reader(source).metadata().get("strategies", [])
        largest = Counter()
        for (zoom, _, _), data in all_tiles(source):
            largest[zoom] = max(largest[zoom], len(data))
    assert not [key for zoom in strategies for key in zoom if "dropped" in key or "coalesced" in key], strategies
    assert set(largest) == set(range(7, 15))
    assert max(largest.values()) < MAX_TILE_BYTES
    assert largest[14] < 100_000


@needs_tiles
def test_metadata_does_not_reveal_local_paths() -> None:
    with PMTILES.open("rb") as f:
        assert "/Users/" not in json.dumps(Reader(MmapSource(f)).metadata())


@needs_tiles
@pytest.mark.parametrize("city", CITIES)
def test_every_kind_is_present_around_the_city(city: str) -> None:
    kinds = _kinds_around(city)
    print(city, dict(kinds))
    assert set(kinds) == KINDS, kinds


@needs_vertices
def test_vertices_cover_the_whole_country() -> None:
    xy = np.load(VERTICES)
    assert xy.dtype == np.float32 and xy.ndim == 2 and xy.shape[1] == 2
    assert np.isfinite(xy).all()
    assert len(xy) > 2_000_000
    assert ((xy[:, 1] > 6.4e6) & (xy[:, 1] < 6.7e6)).sum() > 500_000  # around and south of Oslo
    assert (xy[:, 1] > 7.5e6).sum() > 100_000  # Troms and Finnmark
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)
    for city, (lon, lat) in CITIES.items():
        x, y = to_utm.transform(lon, lat)
        near = np.hypot(xy[:, 0] - x, xy[:, 1] - y) < 5000
        assert near.sum() > 500, city


# --- Rules --------------------------------------------------------------------------------------


def test_trail_kinds() -> None:
    assert trail_kind({"highway": "path"}, False) == "path"
    assert trail_kind({"highway": "track"}, False) == "track"
    assert trail_kind({"highway": "track"}, True) == "marked"
    assert trail_kind({"highway": "residential"}, True) == "marked"
    assert trail_kind({"highway": "residential"}, False) is None
    assert trail_kind({"highway": "footway", "footway": "sidewalk"}, False) is None
    assert trail_kind({"highway": "footway", "indoor": "yes"}, True) is None
    assert trail_kind({"highway": "steps"}, False) is None


def test_road_kinds_and_labels() -> None:
    assert road_kind({"highway": "motorway_link"}) == "road_major"
    assert road_kind({"highway": "service"}) == "road_local"
    assert road_kind({"highway": "service", "service": "driveway"}) is None
    assert road_kind({"highway": "track"}) is None
    assert road_label({"highway": "trunk", "ref": "E 18"}) == "E18"
    assert road_label({"highway": "primary", "ref": "416", "name": "Risørveien"}) == "Fv416 · Risørveien"
    assert road_label({"highway": "service"}) == ""


def test_parking_must_be_public_and_above_ground() -> None:
    assert is_public_parking({"amenity": "parking"})
    assert is_public_parking({"amenity": "parking", "parking": "surface", "access": "yes"})
    assert not is_public_parking({"amenity": "parking", "access": "private"})
    assert not is_public_parking({"amenity": "parking", "parking": "multi-storey"})


def test_parse_osm_keeps_the_road_under_a_marked_route(tmp_path) -> None:
    nodes = "".join(f'<node id="{i}" version="1" lat="{60 + i / 1000}" lon="10.5"/>' for i in range(1, 5))
    square = '<node id="5" version="1" lat="60.0" lon="10.6"/><node id="6" version="1" lat="60.0" lon="10.602"/>' \
             '<node id="7" version="1" lat="60.002" lon="10.602"/><node id="8" version="1" lat="60.002" lon="10.6"/>'

    def way(way_id: int, refs: list[int], **tags: str) -> str:
        nds = "".join(f'<nd ref="{r}"/>' for r in refs)
        return f'<way id="{way_id}" version="1">{nds}' + "".join(
            f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()
        ) + "</way>"

    source = tmp_path / "small.osm"
    source.write_text(
        '<osm version="0.6">' + nodes + square
        + way(1, [1, 2], highway="residential", name="Skogveien")
        + way(2, [2, 3], highway="path")
        + way(3, [3, 4], highway="track")
        + way(4, [5, 6, 7, 8, 5], amenity="parking", name="Utfart")
        + '<relation id="1" version="1"><member type="way" ref="1" role=""/><member type="way" ref="2" role=""/>'
        '<tag k="type" v="route"/><tag k="route" v="hiking"/><tag k="name" v="Rundturen"/></relation></osm>',
        encoding="utf-8",
    )
    data = parse_osm(source)
    assert data.trails.kind == ["marked", "marked", "track"]
    assert data.trails.name == ["Skogveien", "Rundturen", ""]
    assert data.roads.kind == ["road_local"]
    assert len(data.parking) == 1
    assert data.parking[0][:2] == pytest.approx((10.601, 60.001))
    assert data.parking[0][2] == "Utfart"


def test_official_routes_mark_osm_trails_and_fill_gaps() -> None:
    trails = Lines()
    trails.add("path", "", False, "")
    trails.add("track", "", False, "")
    osm = np.array([
        shapely.LineString([(0, 0), (1000, 0)]),  # 8 m beside the official route
        shapely.LineString([(500, 200), (500, 3000)]),  # nowhere near it
    ])
    routes = np.array([
        shapely.LineString([(0, 8), (2000, 8)]),
        shapely.LineString([(0, 5000), (900, 5000)]),
    ])
    geoms, added = merge_official_routes(
        trails, osm, routes, np.array(["Blåstien", "Umerket"], dtype=object), np.array([True, False])
    )
    assert trails.kind == ["marked", "track"]
    assert trails.name == ["Blåstien", ""]
    assert added.kind == ["marked", "path"] and added.name == ["Blåstien", "Umerket"]
    assert shapely.length(geoms) == pytest.approx([980, 900], abs=25)


def test_vertices_are_dense_enough_and_unique_per_cell() -> None:
    line = shapely.LineString([(200_000, 6_600_000), (201_000, 6_600_500)])
    xy = trail_vertices(np.array([line, line]))
    assert xy.dtype == np.float32
    assert len(np.unique(np.floor(xy / 25), axis=0)) == len(xy)
    assert np.hypot(*np.diff(xy, axis=0).T).max() < 80
