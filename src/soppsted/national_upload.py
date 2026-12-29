"""Upload the national artifacts to Cloudflare R2 and check that they are served correctly.

Needs `rclone` and R2_BUCKET, R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY (either in the
environment or in `${SOPPSTED_R2_ENV:-~/.config/soppsted/r2.env}`). Credentials are passed as
environment variables, never on the command line.

The weather grids (`timing_*.bin`) are always read whole, so they are stored gzipped, with `Content-Encoding: gzip`, and
browsers unpack them on the way in. That takes a season from 8.2 to 1.8 MB. The PMTiles archives are read in ranges, and
must stay as they are: a range of a gzipped file is of no use to anyone.

    python -m soppsted.national_upload [--verify-only] [--live-only | --daily-only | --habitat-only | --model-only]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from soppsted.config import OUTPUT_DIR
from soppsted.national_tiles import ARCHIVES, HABITAT_ARCHIVES
from soppsted.national_timing_export import BASE_URL, DAILY_YEARS

OUT_DIR = OUTPUT_DIR / "norway"
ENV_FILE = Path(os.environ.get("SOPPSTED_R2_ENV", str(Path.home() / ".config" / "soppsted" / "r2.env")))
TRAILS = "trails.pmtiles"
TILE_FILES = tuple(f"{name}.pmtiles" for name in ARCHIVES)
HABITAT_FILES = tuple(f"{name}.pmtiles" for name in HABITAT_ARCHIVES)
LIVE_FILES = ("timing_live.bin", "norway_manifest.json")
DAILY_FILES = tuple(f"timing_{year}.bin" for year in DAILY_YEARS)
REPORT = "backtest_report_v3.json"
# The manifest goes last, so it never names a file or a date that is not there yet. The bucket also keeps
# `timing_model.json` and `backtest_report_v2.json` from v2, for anyone who reads them. They are never sent again.
DATA_FILES = (
    "timing_autumn_2024.bin", "timing_autumn_2025.bin", *DAILY_FILES, "weather_cell_normals.json", REPORT, *LIVE_FILES,
)
ORIGIN = "https://example.com"


def is_gzipped(name: str) -> bool:
    """Whether a file is stored gzipped in the bucket."""
    return name.startswith("timing_") and name.endswith(".bin")


def _settings() -> dict[str, str]:
    keys = ("R2_BUCKET", "R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    if all(os.environ.get(k) for k in keys):
        return {k: os.environ[k] for k in keys}
    lines = (line.strip().removeprefix("export ") for line in ENV_FILE.read_text().splitlines())
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    return {key: value.strip().strip("\"'") for key, value in pairs}


def _rclone(settings: dict[str, str], *args: str) -> str:
    env = os.environ | {
        "RCLONE_CONFIG_R2_TYPE": "s3", "RCLONE_CONFIG_R2_PROVIDER": "Cloudflare",
        "RCLONE_CONFIG_R2_REGION": "auto", "RCLONE_CONFIG_R2_NO_CHECK_BUCKET": "true",
        "RCLONE_CONFIG_R2_ENDPOINT": settings["R2_ENDPOINT"],
        "RCLONE_CONFIG_R2_ACCESS_KEY_ID": settings["R2_ACCESS_KEY_ID"],
        "RCLONE_CONFIG_R2_SECRET_ACCESS_KEY": settings["R2_SECRET_ACCESS_KEY"],
    }
    return subprocess.run(["rclone", *args], env=env, check=True, capture_output=True, text=True).stdout


def bucket_listing(settings: dict[str, str]) -> dict[str, int]:
    return {f["Path"]: f["Size"] for f in json.loads(_rclone(settings, "lsjson", f"r2:{settings['R2_BUCKET']}"))}


def send(settings: dict[str, str], name: str) -> None:
    max_age = 86400 if name.endswith(".pmtiles") or name in DAILY_FILES else 1800
    source, extra = OUT_DIR / name, ()
    with tempfile.TemporaryDirectory() as tmp:
        if is_gzipped(name):
            source = Path(tmp) / name
            # Without a time in the header, the same grid always gives the same bytes
            source.write_bytes(gzip.compress((OUT_DIR / name).read_bytes(), 9, mtime=0))
            extra = ("--header-upload", "Content-Encoding: gzip", "--header-upload", "Content-Type: application/octet-stream")
        _rclone(
            settings, "copyto", str(source), f"r2:{settings['R2_BUCKET']}/{name}",
            "--header-upload", f"Cache-Control: public, max-age={max_age}", *extra,
            "--s3-chunk-size", "32M", "--s3-upload-concurrency", "4", "--ignore-times",
        )
        print(f"[upload] {name}, {source.stat().st_size / 1e6:.2f} MB{' gzipped' if extra else ''}", flush=True)


def upload(
    live_only: bool = False, habitat_only: bool = False, daily_only: bool = False, model_only: bool = False
) -> None:
    settings = _settings()

    if habitat_only:
        tiles, data = HABITAT_FILES, (REPORT, "norway_manifest.json")
    elif model_only:
        tiles, data = HABITAT_FILES, DATA_FILES
    elif live_only:
        tiles, data = (), LIVE_FILES
    elif daily_only:
        tiles, data = (), (*DAILY_FILES, "norway_manifest.json")
    else:
        data = DATA_FILES
        tiles = TILE_FILES if TRAILS in bucket_listing(settings) else (*TILE_FILES, TRAILS)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: send(settings, name), (*tiles, *data[:-1])))
    send(settings, data[-1])


def _gunzip(data: bytes) -> bytes | None:
    try:
        return gzip.decompress(data)
    except (OSError, EOFError, zlib.error):
        return None


def check_public_file(client: httpx.Client, url: str, local: Path, params: dict[str, str] | None = None) -> tuple[list[str], str]:
    """What is wrong with how a file is served, and a line about it.

    A gzipped file is fetched whole, compared after unpacking. Of any other file, a range must give its first bytes.
    """
    headers = {"Origin": ORIGIN, "Accept-Encoding": "gzip" if is_gzipped(local.name) else "identity"}
    if not is_gzipped(local.name):
        headers["Range"] = "bytes=0-126"
    with client.stream("GET", url, params=params, headers=headers) as resp:
        sent = b"".join(resp.iter_raw())  # as it came over the wire, not unpacked
    checks = {"CORS *": resp.headers.get("access-control-allow-origin") == "*"}
    if is_gzipped(local.name):
        checks |= {
            "status 200": resp.status_code == 200,
            "gzip": resp.headers.get("content-encoding") == "gzip",
            "type": resp.headers.get("content-type") == "application/octet-stream",
            "bytes": _gunzip(sent) == local.read_bytes(),
        }
        size = f"{len(sent) / 1e6:.2f} MB gzipped, {local.stat().st_size / 1e6:.2f} MB unpacked"
    else:
        with local.open("rb") as f:
            first = f.read(127)
        checks |= {
            "status 206": resp.status_code == 206,
            "not compressed": "content-encoding" not in resp.headers,
            "size": resp.headers.get("content-range", "").endswith(f"/{local.stat().st_size}"),
            "bytes": sent == first,
        }
        size = f"{local.stat().st_size / 1e6:.2f} MB"
    return [k for k, ok in checks.items() if not ok], f"{local.name}: {resp.status_code}, {size}, {resp.headers.get('cache-control')}"


def verify() -> bool:
    """Compare the public files with the local ones, and check compression, range requests, CORS and caching."""
    settings = _settings()
    ok = True
    # The edge may keep the old timing grids at the plain address for up to a day. The web app never sees them,
    # since it asks for `?v=<generated_at>`, so an address that is new to the edge is what tells if the upload worked
    fresh = {"v": str(time.time_ns())}
    with httpx.Client(timeout=60.0) as client:
        for name in (*TILE_FILES, TRAILS, *DATA_FILES):
            failed, line = check_public_file(client, f"{BASE_URL}/{name}", OUT_DIR / name, fresh)
            ok &= not failed
            print(f"[verify] {'FAIL' if failed else 'ok  '} {line}, failed={failed}")
    listing = bucket_listing(settings)
    print(f"[verify] {len(listing)} files in the bucket, {sum(listing.values()) / 1e9:.3f} GB")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify-only", action="store_true")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--live-only", action="store_true", help="only the forecast and the manifest")
    only.add_argument("--daily-only", action="store_true", help="only the daily seasons and the manifest")
    only.add_argument("--habitat-only", action="store_true", help="only the habitat tiles, the report and the manifest")
    only.add_argument("--model-only", action="store_true", help="all that a new model changes: everything but the site archives")
    args = parser.parse_args()
    if not args.verify_only:
        upload(args.live_only, args.habitat_only, args.daily_only, args.model_only)
    if not verify():
        raise SystemExit("some files are not served correctly")


if __name__ == "__main__":
    main()
