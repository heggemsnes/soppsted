"""Download layers of NIBIO SR16 (16x16 m Norwegian forest rasters) with HTTP Range requests.

The county ZIPs hold 23 rasters and are several GB, so only the `.tif` layers asked for are streamed out of them.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx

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
        r = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def close(self) -> None:
        self.client.close()


def ensure_county_layers(county_code: str, raw_sr16: Path, layers: tuple[str, ...]) -> dict[str, Path]:
    """Ensure the SR16 GeoTIFFs `layers` for `county_code` exist locally (reusing cached zips or streaming via Range)."""
    sub_dir = raw_sr16 / ("oslo" if county_code == "03" and (raw_sr16 / "oslo").exists() else f"county_{county_code}")
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Check if all needed layers are already extracted locally
    found: dict[str, Path] = {}
    for layer in layers:
        hits = list(sub_dir.glob(f"*_{layer}.tif"))
        if hits:
            found[layer] = hits[0]
    if len(found) == len(layers):
        return found

    # Check if full zip already exists on disk (e.g. oslo_sr16.zip / akershus_sr16.zip)
    name_map = {"03": "oslo_sr16.zip", "32": "akershus_sr16.zip"}
    local_zip = raw_sr16 / name_map.get(county_code, f"{county_code}_sr16.zip")
    if local_zip.exists() and local_zip.stat().st_size > 1_000_000:
        with zipfile.ZipFile(local_zip, "r") as zf:
            for member in zf.namelist():
                for layer in layers:
                    if member.endswith(f"_{layer}.tif"):
                        target = sub_dir / Path(member).name
                        if not target.exists():
                            zf.extract(member, sub_dir)
                        found[layer] = target
        return found

    # Otherwise stream ONLY the needed `.tif` files directly via HTTP Range!
    url = SR16_URL_TEMPLATE.format(county=county_code)
    print(f"[sr16] Streaming only {len(layers)} needed layers for county {county_code} via HTTP Range ...")
    rf = _HTTPRangeFile(url)
    try:
        with zipfile.ZipFile(rf, "r") as zf:
            for info in zf.infolist():
                for layer in layers:
                    if info.filename.endswith(f"_{layer}.tif"):
                        target = sub_dir / Path(info.filename).name
                        if not target.exists():
                            print(f"[sr16]   extracting {target.name} ({info.compress_size / 1e6:.1f} MB) ...")
                            with zf.open(info) as src, target.open("wb") as dst:
                                while True:
                                    chunk = src.read(1024 * 1024)
                                    if not chunk:
                                        break
                                    dst.write(chunk)
                        found[layer] = target
    finally:
        rf.close()
    return found


