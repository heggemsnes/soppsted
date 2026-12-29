"""Download layers of NIBIO SR16 (16x16 m Norwegian forest rasters) with HTTP Range requests.

The county ZIPs hold 23 rasters and are several GB, so only the `.tif` layers asked for are streamed out of them.

    python -m soppsted.ingest.sr16 [--workers 4]    # all of `SR16_LAYERS` for all counties, about 4.8 GB
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from soppsted.config import RAW_DIR

SR16_COUNTIES = ("03", "11", "15", "18", "31", "32", "33", "34", "39", "40", "42", "46", "50", "55", "56")
SR16_SPECIES_LAYER = "SRRTRESLAG"
# Age (years), basal area (m2/ha), mean height (dm), crown cover (%), site index (H40, m) and year of last harvest.
# The first three have an estimate in band 1 and its interval in bands 2 and 3.
SR16_STRUCTURE_LAYERS = ("SRRTREALDER", "SRRGRFLATE", "SRRMHOYDE", "SRRKRONEDEK", "SRRBONITET", "SRRGFWHAAR")
SR16_LAYERS = (SR16_SPECIES_LAYER, *SR16_STRUCTURE_LAYERS)

CHUNK_BYTES = 8 * 1024 * 1024  # one HTTP request each
ATTEMPTS = 5
SR16_URL_TEMPLATE = "https://kart8.nibio.no/uttak_Download/sr16raster/{county}_25833_sr16_RASTER.zip"


class _HTTPRangeFile:
    """Minimal seekable file-like object over HTTP Range requests for remote ZIP streaming."""

    def __init__(self, url: str, timeout: float = 120.0) -> None:
        self.url = url
        self.client = httpx.Client(follow_redirects=True, timeout=timeout)
        head = self.client.head(url)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        data = self._get(self.pos, end)
        self.pos += len(data)
        return data

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(ATTEMPTS):
            try:
                r = self.client.get(self.url, headers={"Range": f"bytes={start}-{end}"})
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end - start + 1:
                    raise httpx.TransportError(f"Range request answered {r.status_code} with {len(r.content)} bytes")
                return r.content
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self.client.close()


def _extract(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    """Write one member to `target`. It gets its name only when complete, and `zipfile` has checked the CRC."""
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        with zf.open(info) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK_BYTES)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def ensure_county_layers(county_code: str, raw_sr16: Path, layers: tuple[str, ...]) -> dict[str, Path]:
    """Ensure the SR16 GeoTIFFs `layers` for `county_code` exist locally (reusing cached zips or streaming via Range)."""
    sub_dir = raw_sr16 / ("oslo" if county_code == "03" and (raw_sr16 / "oslo").exists() else f"county_{county_code}")
    sub_dir.mkdir(parents=True, exist_ok=True)

    found: dict[str, Path] = {}
    for layer in layers:
        hits = sorted(sub_dir.glob(f"*_{layer}.tif"))
        if hits:
            found[layer] = hits[0]
    missing = [layer for layer in layers if layer not in found]
    if not missing:
        return found

    # A full zip already on disk is used first (oslo_sr16.zip and akershus_sr16.zip), else only the layers are streamed
    name_map = {"03": "oslo_sr16.zip", "32": "akershus_sr16.zip"}
    local_zip = raw_sr16 / name_map.get(county_code, f"{county_code}_sr16.zip")
    remote = None if local_zip.exists() and zipfile.is_zipfile(local_zip) else _HTTPRangeFile(
        SR16_URL_TEMPLATE.format(county=county_code)
    )
    try:
        with zipfile.ZipFile(remote or local_zip, "r") as zf:
            for layer in missing:
                info = next((i for i in zf.infolist() if i.filename.endswith(f"_{layer}.tif")), None)
                if info is None:
                    raise FileNotFoundError(f"The SR16 zip of county {county_code} has no {layer}")
                target = sub_dir / Path(info.filename).name
                how = "streaming" if remote else f"from {local_zip.name}:"
                print(f"[sr16] {how} {target.name} ({info.compress_size / 1e6:.1f} MB)", flush=True)
                _extract(zf, info, target)
                found[layer] = target
    finally:
        if remote:
            remote.close()
    return found


def ensure_all_counties(
    raw_sr16: Path = RAW_DIR / "sr16", layers: tuple[str, ...] = SR16_LAYERS, workers: int = 4
) -> dict[str, dict[str, Path]]:
    """The paths of `layers` in every county, `{county: {layer: path}}`. Files already on disk are kept."""
    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(lambda county: ensure_county_layers(county, raw_sr16, layers), SR16_COUNTIES)
        return dict(zip(SR16_COUNTIES, found, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4, help="counties at a time")
    started = time.time()
    found = ensure_all_counties(workers=parser.parse_args().workers)
    size = sum(path.stat().st_size for layers in found.values() for path in layers.values())
    print(f"[sr16] {len(found)} counties x {len(SR16_LAYERS)} layers, {size / 1e9:.2f} GB, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
