"""Trails, marked hiking routes, drivable roads and parking for all of Norway, as one PMTiles archive.

Sources, cached in `data/raw/trails/` so re-runs make no network calls:
- OpenStreetMap, the Geofabrik extract for Norway (ODbL)
- Kartverket Turrutebasen, the nationwide file from Geonorge: official hiking routes (`Fotrute`)

Writes to `outputs/norway/`:
- `trails.pmtiles`           vector tiles z7-14 with one layer, `trails`. Properties: `k` (road_major|road_local|marked|path|track|parking),
                             optional `n` (name) and `m: 1` (marked, or tagged as a real hiking path)
- `trail_vertices_utm33.npy` float32 (N, 2), EPSG:25833 points along every marked, path and track line, at most
                             one per 25 m cell. For distance to the nearest trail with a `cKDTree`.
- `trails_stats.json`        feature counts by kind

A road that carries a marked route is written twice, as `marked` and as the road, so neither network gets
holes.

    python -m soppsted.national_trails_pmtiles [--tiles-only]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import osmium
import pyogrio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "trails"
OUT_DIR = ROOT / "outputs" / "norway"
OSM_PBF = RAW_DIR / "norway-latest.osm.pbf"
TURRUTE_ZIP = RAW_DIR / "turrutebasen_norge_25833_fgdb.zip"
FEATURES = RAW_DIR / "norway_trails.geojsonseq"
PMTILES = OUT_DIR / "trails.pmtiles"
VERTICES = OUT_DIR / "trail_vertices_utm33.npy"
STATS = OUT_DIR / "trails_stats.json"

OSM_URL = "https://download.geofabrik.de/europe/norway-latest.osm.pbf"
GEONORGE_ORDER_URL = "https://nedlasting.geonorge.no/api/order"
TURRUTE_UUID = "d1422d17-6d95-4ef1-96ab-8af31744dd63"
USER_AGENT = "trail-tiles-builder/1.0"
ATTRIBUTION = "© OpenStreetMap contributors (ODbL); Turrutebasen © Kartverket"

LAYER = "trails"
MIN_ZOOM = {"road_major": 7, "marked": 8, "track": 10, "road_local": 11, "path": 11, "parking": 11}
MAX_ZOOM = 14
MAX_TILE_BYTES = 500_000

PATH_HIGHWAYS = {"path", "footway", "bridleway"}
MAJOR_HIGHWAYS = {"motorway", "trunk", "primary", "secondary", "tertiary"}
LOCAL_HIGHWAYS = {"unclassified", "residential", "living_street", "service"}
# Only drawn where a hiking route follows them
ROUTE_ONLY_HIGHWAYS = {"steps", "cycleway", "pedestrian"}
SKIPPED_SERVICE = {"parking_aisle", "driveway", "alley"}
URBAN_FOOTWAYS = {"sidewalk", "crossing", "traffic_island", "access_aisle", "link"}
CLOSED_ACCESS = {"no", "private", "customers", "permit", "residents", "employees"}
URBAN_PARKING = {
    "street_side", "lane", "on_kerb", "half_on_kerb", "underground", "multi-storey", "rooftop",
    "garage_boxes", "carports", "sheds",
}
MAX_ROAD_LABEL = 32

# An OSM way is marked if most of it follows an official route, allowing for sloppy digitising
ROUTE_MATCH_M = 20.0
ROUTE_MATCH_SHARE = 0.6
MIN_UNMATCHED_ROUTE_M = 50.0

VERTEX_STEP_M = 40.0
VERTEX_CELL_M = 25.0


@dataclass
class Lines:
    """Parallel lists, one entry per line."""

    kind: list[str] = field(default_factory=list)
    name: list[str] = field(default_factory=list)
    hiking: list[bool] = field(default_factory=list)  # exported as `m: 1`
    wkb: list[str] = field(default_factory=list)  # hex, WGS84

    def add(self, kind: str, name: str, hiking: bool, wkb: str) -> None:
        self.kind.append(kind)
        self.name.append(name)
        self.hiking.append(hiking)
        self.wkb.append(wkb)


@dataclass
class OsmData:
    trails: Lines = field(default_factory=Lines)  # marked, path and track
    roads: Lines = field(default_factory=Lines)
    parking: list[tuple[float, float, str]] = field(default_factory=list)  # lon, lat, name


def _log(message: str, started: float) -> None:
    print(f"[national-trails] {time.perf_counter() - started:6.1f}s  {message}", flush=True)


# --- Download -----------------------------------------------------------------------------------


def _download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with httpx.stream("GET", url, headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True) as resp:
        resp.raise_for_status()
        with part.open("wb") as out:
            for chunk in resp.iter_bytes(1 << 20):
                out.write(chunk)
    part.replace(path)


def _turrutebasen_url() -> str:
    """Order the nationwide file. Geonorge has it ready, and asks for neither login nor email."""
    order = {
        "email": "",
        "orderLines": [{
            "metadataUuid": TURRUTE_UUID,
            "areas": [{"code": "0000", "name": "Hele landet", "type": "landsdekkende"}],
            "formats": [{"name": "FGDB"}],
            "projections": [{"code": "25833"}],
        }],
    }
    resp = httpx.post(GEONORGE_ORDER_URL, json=order, headers={"User-Agent": USER_AGENT}, timeout=60.0)
    resp.raise_for_status()
    return resp.json()["files"][0]["downloadUrl"]


def download_sources() -> None:
    _download(OSM_URL, OSM_PBF)
    if not TURRUTE_ZIP.exists():
        _download(_turrutebasen_url(), TURRUTE_ZIP)


# --- Classify OSM tags --------------------------------------------------------------------------


def trail_kind(tags: dict[str, str], on_route: bool) -> str | None:
    """`marked`, `path`, `track`, or None for ways that are no trail."""
    highway = tags.get("highway", "")
    if tags.get("indoor") == "yes" or tags.get("area") == "yes" or tags.get("foot") == "no":
        return None
    if on_route:
        return "marked"
    if highway == "track":
        return "track"
    if highway in PATH_HIGHWAYS and tags.get("footway") not in URBAN_FOOTWAYS:
        return "path"
    return None


def road_kind(tags: dict[str, str]) -> str | None:
    highway = tags.get("highway", "")
    if tags.get("area") == "yes" or tags.get("service") in SKIPPED_SERVICE:
        return None
    if highway.removesuffix("_link") in MAJOR_HIGHWAYS:
        return "road_major"
    return "road_local" if highway in LOCAL_HIGHWAYS else None


def road_label(tags: dict[str, str]) -> str:
    """Name with the route number in front, such as `Fv416 · Risørveien`, or whichever of them exists."""
    name = tags.get("name", "")
    ref = tags.get("ref", "").split(";")[0].replace("E ", "E").strip()
    if ref.isdigit():
        # OSM Norway leaves out the prefix: trunk roads are national (Rv), primary and secondary are county (Fv)
        prefix = {"motorway": "Rv", "trunk": "Rv", "primary": "Fv", "secondary": "Fv"}
        base = tags["highway"].removesuffix("_link")
        ref = prefix[base] + ref if base in prefix else ""
    both = f"{ref} · {name}" if ref and name else ref or name
    return both if len(both) <= MAX_ROAD_LABEL else name or ref


def is_public_parking(tags: dict[str, str]) -> bool:
    return (
        tags.get("amenity") == "parking"
        and tags.get("access") not in CLOSED_ACCESS
        and tags.get("parking") not in URBAN_PARKING
    )


# --- Parse OSM ----------------------------------------------------------------------------------


def _hiking_route_ways(pbf: Path) -> dict[int, str]:
    """`{way id: route name}` for every way in a hiking route."""
    routes: dict[int, str] = {}
    relations = osmium.FileProcessor(str(pbf), osmium.osm.RELATION).with_filter(
        osmium.filter.TagFilter(("route", "hiking"), ("route", "foot"))
    )
    for rel in relations:
        if rel.tags.get("type") != "route" or rel.tags.get("state") == "proposed":
            continue
        name = rel.tags.get("name", "")
        for member in rel.members:
            if member.type == "w" and not routes.get(member.ref):
                routes[member.ref] = name
    return routes


def parse_osm(pbf: Path) -> OsmData:
    routes = _hiking_route_ways(pbf)
    major = MAJOR_HIGHWAYS | {f"{h}_link" for h in MAJOR_HIGHWAYS}
    highways = PATH_HIGHWAYS | {"track"} | major | LOCAL_HIGHWAYS | ROUTE_ONLY_HIGHWAYS
    # The filter runs in C++, so Python only sees the objects we may keep
    objects = (
        osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations()
        .with_filter(osmium.filter.TagFilter(("amenity", "parking"), *(("highway", h) for h in sorted(highways))))
    )
    to_wkb = osmium.geom.WKBFactory().create_linestring
    data = OsmData()
    lots: list[tuple[str, str]] = []
    for obj in objects:
        tags = {t.k: t.v for t in obj.tags}
        if obj.is_node():
            if is_public_parking(tags):
                data.parking.append((obj.lon, obj.lat, tags.get("name", "")))
            continue
        on_route = obj.id in routes
        trail, road, lot = trail_kind(tags, on_route), road_kind(tags), is_public_parking(tags)
        if not (trail or road or lot):
            continue
        try:
            wkb = to_wkb(obj)
        except (osmium.InvalidLocationError, RuntimeError):
            continue  # one node only, or nodes cut off at the edge of the extract
        name = tags.get("name", "")
        if trail:
            hiking = trail == "marked" or trail == "path" and bool(
                name or "sac_scale" in tags or "trail_visibility" in tags
            )
            data.trails.add(trail, name or routes.get(obj.id, ""), hiking, wkb)
        if road:
            data.roads.add(road, road_label(tags), False, wkb)
        if lot:
            lots.append((wkb, name))
    if lots:
        outlines = shapely.from_wkb([wkb for wkb, _ in lots])
        # As a polygon, so that a side with many nodes does not pull the centre towards it
        rings = [shapely.Polygon(g.coords) if g.is_closed and len(g.coords) >= 4 else g for g in outlines]
        xy = shapely.get_coordinates(shapely.centroid(np.array(rings, dtype=object)))
        data.parking += [(lon, lat, name) for (lon, lat), (_, name) in zip(xy.tolist(), lots)]
    return data


# --- Turrutebasen -------------------------------------------------------------------------------


def read_turrutebasen(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(lines in UTM33, names, is_marked)` for every hiking route segment except winter routes."""
    with zipfile.ZipFile(path) as archive:
        gdb = archive.namelist()[0].split("/")[0]
    source = f"/vsizip/{path}/{gdb}"
    routes = pyogrio.read_dataframe(source, layer="fotrute_senterlinje", columns=["lokalid", "merking", "sesong"])
    info = pyogrio.read_dataframe(
        source, layer="fotruteinfo_tabell", columns=["fotrute_fk", "rutenavn"], read_geometry=False
    )
    info["rutenavn"] = info["rutenavn"].fillna("").str.strip().replace("Ukjent", "")  # "unknown"
    names = info[info["rutenavn"] != ""].drop_duplicates("fotrute_fk").set_index("fotrute_fk")["rutenavn"]
    routes = routes[routes["sesong"] != "V"]
    routes = routes.explode(index_parts=False)
    name = routes["lokalid"].map(names).fillna("").to_numpy(dtype=object)
    return routes.geometry.to_numpy(), name, (routes["merking"] == "JA").to_numpy()


def _near(tree_xy: np.ndarray, xy: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether each point has a tree point within `radius`, and the index of the nearest one."""
    if len(tree_xy) == 0 or len(xy) == 0:
        return np.zeros(len(xy), dtype=bool), np.zeros(len(xy), dtype=int)
    distance, index = cKDTree(tree_xy, balanced_tree=False).query(xy, distance_upper_bound=radius, workers=-1)
    return np.isfinite(distance), index


def _uncovered_runs(xy: np.ndarray, line: np.ndarray, covered: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    """Stretches of the lines that are not covered, each keeping one covered point at both ends.

    `line` numbers the line of each point, in order. Returns the stretches and the line each is from.
    """
    runs: list[np.ndarray] = []
    owners: list[int] = []
    starts = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    ends = np.r_[starts[1:], len(line)]
    open_lines = np.add.reduceat(~covered, starts) > 0
    for start, end in zip(starts[open_lines], ends[open_lines]):
        edges = np.flatnonzero(np.diff(np.r_[True, covered[start:end], True].astype(np.int8)))
        for a, b in zip(edges[::2], edges[1::2]):
            run = xy[start + max(0, a - 1) : min(end, start + b + 1)]
            if len(run) >= 2 and np.hypot(*np.diff(run, axis=0).T).sum() >= MIN_UNMATCHED_ROUTE_M:
                runs.append(run)
                owners.append(int(line[start]))
    return runs, owners


def merge_official_routes(
    trails: Lines, trails_utm: np.ndarray, routes: np.ndarray, route_names: np.ndarray, is_marked: np.ndarray
) -> tuple[np.ndarray, Lines]:
    """Mark the OSM trails that follow a marked official route, in place, and return the routes OSM lacks.

    Returns their UTM33 lines, and the matching kinds and names without WKB. Unmarked official routes
    become paths.
    """
    osm_xy, osm_line = shapely.get_coordinates(shapely.segmentize(trails_utm, 20.0), return_index=True)
    dense, dense_line = shapely.get_coordinates(shapely.segmentize(routes, 10.0), return_index=True)
    marked_point = is_marked[dense_line]

    near, nearest = _near(dense[marked_point], osm_xy, ROUTE_MATCH_M)
    n = len(trails_utm)
    share = np.bincount(osm_line, weights=near, minlength=n) / np.maximum(np.bincount(osm_line, minlength=n), 1)
    marked_line = dense_line[marked_point]
    # Any matched point of the line will do for the name
    matched_route = np.full(n, -1)
    matched_route[osm_line[near]] = marked_line[nearest[near]]
    for i in np.flatnonzero(share >= ROUTE_MATCH_SHARE):
        trails.kind[i] = "marked"
        trails.hiking[i] = True
        trails.name[i] = trails.name[i] or route_names[matched_route[i]]

    added = Lines()
    geoms: list[np.ndarray] = []
    on_marked = np.array([k == "marked" for k in trails.kind], dtype=bool)[osm_line]
    for kind, points, known in (
        ("marked", marked_point, osm_xy[on_marked]),
        ("path", ~marked_point, osm_xy),
    ):
        covered, _ = _near(known, dense[points], ROUTE_MATCH_M + 5.0)
        runs, owners = _uncovered_runs(dense[points], dense_line[points], covered)
        geoms += [shapely.LineString(run) for run in runs]
        for owner in owners:
            added.add(kind, route_names[owner], True, "")
    return shapely.simplify(np.array(geoms, dtype=object), 1.0), added


# --- Geometry and output ------------------------------------------------------------------------


def _reproject(geoms: np.ndarray, source: str, target: str, decimals: int | None = None) -> np.ndarray:
    """Reproject in threads, since pyproj releases the GIL and there are tens of millions of points."""
    xy = shapely.get_coordinates(geoms)

    def convert(chunk: np.ndarray) -> np.ndarray:
        # A Transformer must not be shared between threads
        out = Transformer.from_crs(source, target, always_xy=True).transform(chunk[:, 0], chunk[:, 1])
        return np.column_stack(out)

    with ThreadPoolExecutor() as pool:
        out = np.concatenate(list(pool.map(convert, np.array_split(xy, 32))))
    return shapely.set_coordinates(geoms.copy(), out if decimals is None else out.round(decimals))


def trail_vertices(trails_utm: np.ndarray) -> np.ndarray:
    """Points at most 40 m apart along every line, thinned to one per 25 m cell."""
    xy = shapely.get_coordinates(shapely.segmentize(trails_utm, VERTEX_STEP_M))
    cell = np.floor(xy / VERTEX_CELL_M).astype(np.int64)
    _, first = np.unique(cell[:, 0] * 10_000_000 + cell[:, 1], return_index=True)
    return xy[np.sort(first)].astype(np.float32)


def _feature_lines(lines: Lines, geoms: np.ndarray) -> Iterator[str]:
    for kind, name, hiking, geometry in zip(lines.kind, lines.name, lines.hiking, shapely.to_geojson(geoms)):
        yield _feature(kind, name, hiking, geometry)


def _feature(kind: str, name: str, hiking: bool, geometry: str) -> str:
    label = f',"n":{json.dumps(name, ensure_ascii=False)}' if name else ""
    flag = ',"m":1' if hiking else ""
    return (
        f'{{"type":"Feature","tippecanoe":{{"minzoom":{MIN_ZOOM[kind]}}},'
        f'"properties":{{"k":"{kind}"{label}{flag}}},"geometry":{geometry}}}\n'
    )


def build_features() -> dict:
    """Write the GeoJSON sequence for tippecanoe and the vertex index. Returns the statistics."""
    started = time.perf_counter()
    with ThreadPoolExecutor(1) as pool:
        official = pool.submit(read_turrutebasen, TURRUTE_ZIP)
        osm = parse_osm(OSM_PBF)
        routes, route_names, is_marked = official.result()
    _log(f"parsed {len(osm.trails.kind)} trails, {len(osm.roads.kind)} roads, {len(osm.parking)} car parks", started)

    trails_wgs = shapely.from_wkb(osm.trails.wkb)
    trails_utm = _reproject(trails_wgs, "EPSG:4326", "EPSG:25833")
    added_utm, added = merge_official_routes(osm.trails, trails_utm, routes, route_names, is_marked)
    _log(f"merged Turrutebasen, {len(added.kind)} stretches missing in OSM", started)

    every_trail = np.concatenate([trails_utm, added_utm])
    kinds = np.array(osm.trails.kind + added.kind)
    vertices = trail_vertices(every_trail)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VERTICES, vertices)
    _log(f"saved {len(vertices)} trail vertices", started)

    added_wgs = _reproject(added_utm, "EPSG:25833", "EPSG:4326", decimals=6)
    part = FEATURES.with_suffix(".part")
    with part.open("w", encoding="utf-8") as out:
        out.writelines(_feature_lines(osm.roads, shapely.from_wkb(osm.roads.wkb)))
        out.writelines(_feature_lines(osm.trails, trails_wgs))
        out.writelines(_feature_lines(added, added_wgs))
        for lon, lat, name in osm.parking:
            point = f'{{"type":"Point","coordinates":[{lon:.6f},{lat:.6f}]}}'
            out.write(_feature("parking", name, False, point))
    part.replace(FEATURES)

    counts = Counter(osm.roads.kind) + Counter(kinds.tolist()) + Counter({"parking": len(osm.parking)})
    length = shapely.length(every_trail)
    stats = {
        "features": {kind: counts[kind] for kind in MIN_ZOOM},
        "features_total": counts.total(),
        "trail_km": {k: round(float(length[kinds == k].sum()) / 1000) for k in ("marked", "path", "track")},
        "added_from_turrutebasen": dict(Counter(added.kind)),
        "trail_vertices": len(vertices),
    }
    STATS.write_text(json.dumps(stats, indent=2) + "\n")
    _log(f"wrote {FEATURES.name}: {stats}", started)
    return stats


def build_tiles() -> None:
    """Run tippecanoe. Only tiles over the size limit lose features, and at z14 the largest is far below it."""
    part = PMTILES.with_name("trails.part.pmtiles")
    # tippecanoe stores its command line in the public metadata, so give it no absolute paths
    subprocess.run(
        [
            "tippecanoe", "-o", str(part.relative_to(ROOT)), "--force", "--read-parallel", "--no-progress-indicator",
            f"--layer={LAYER}", "--name=Soppsted trails Norway", f"--attribution={ATTRIBUTION}",
            f"-Z{min(MIN_ZOOM.values())}", f"-z{MAX_ZOOM}",
            "--drop-rate=1",  # by default tippecanoe thins points below the top zoom
            "--simplification=4", "--simplification-at-maximum-zoom=1", "--no-simplification-of-shared-nodes",
            "--drop-densest-as-needed", f"--maximum-tile-bytes={MAX_TILE_BYTES}", "--no-feature-limit",
            str(FEATURES.relative_to(ROOT)),
        ],
        check=True,
        cwd=ROOT,
    )
    part.replace(PMTILES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles-only", action="store_true", help="reuse the features from the last run")
    args = parser.parse_args()
    if not args.tiles_only:
        download_sources()
        build_features()
    started = time.perf_counter()
    build_tiles()
    _log(f"wrote {PMTILES.name}, {PMTILES.stat().st_size / 1e6:.1f} MB", started)


if __name__ == "__main__":
    main()
