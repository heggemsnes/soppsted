"""Upload the national artifacts to Cloudflare R2 and check that they are served correctly.

Needs `rclone` and R2_BUCKET, R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY (either in the
environment or in `${SOPPSTED_R2_ENV:-~/.config/soppsted/r2.env}`). Credentials are passed as
environment variables, never on the command line.

    python -m soppsted.national_upload [--verify-only] [--live-only | --daily-only | --habitat-only]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
# The manifest goes last, so it never names a file or a date that is not there yet
DATA_FILES = (
    "timing_autumn_2024.bin", "timing_autumn_2025.bin", *DAILY_FILES, "timing_model.json", "backtest_report_v2.json", *LIVE_FILES,
)
ORIGIN = "https://example.com"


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


def upload(live_only: bool = False, habitat_only: bool = False, daily_only: bool = False) -> None:
    settings = _settings()

    def send(name: str) -> None:
        max_age = 86400 if name.endswith(".pmtiles") or name in DAILY_FILES else 1800
        _rclone(
            settings, "copyto", str(OUT_DIR / name), f"r2:{settings['R2_BUCKET']}/{name}",
            "--header-upload", f"Cache-Control: public, max-age={max_age}",
            "--s3-chunk-size", "32M", "--s3-upload-concurrency", "4", "--ignore-times",
        )
        print(f"[upload] {name}, {(OUT_DIR / name).stat().st_size / 1e6:.1f} MB", flush=True)

    if habitat_only:
        tiles, data = HABITAT_FILES, ("backtest_report_v2.json", "norway_manifest.json")
    elif live_only:
        tiles, data = (), LIVE_FILES
    elif daily_only:
        tiles, data = (), (*DAILY_FILES, "norway_manifest.json")
    else:
        data = DATA_FILES
        tiles = TILE_FILES if TRAILS in bucket_listing(settings) else (*TILE_FILES, TRAILS)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send, (*tiles, *data[:-1])))
    send(data[-1])


def verify() -> bool:
    """Compare the public files with the local ones: size, first bytes, range requests, CORS and caching."""
    settings = _settings()
    ok = True
    with httpx.Client(timeout=60.0) as client:
        for name in (*TILE_FILES, TRAILS, *DATA_FILES):
            local = OUT_DIR / name
            resp = client.get(f"{BASE_URL}/{name}", headers={"Range": "bytes=0-126", "Origin": ORIGIN})
            total = resp.headers.get("content-range", "/0").rsplit("/", 1)[1]
            with local.open("rb") as f:
                checks = {
                    "206": resp.status_code == 206,
                    "cors": resp.headers.get("access-control-allow-origin") in ("*", ORIGIN),
                    "size": total == str(local.stat().st_size),
                    "bytes": resp.content == f.read(127),
                }
            ok &= all(checks.values())
            print(f"[verify] {'ok  ' if all(checks.values()) else 'FAIL'} {name}: {resp.status_code}, {int(total) / 1e6:.2f} MB, "
                  f"cache-control={resp.headers.get('cache-control')}, failed={[k for k, v in checks.items() if not v]}")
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
    args = parser.parse_args()
    if not args.verify_only:
        upload(args.live_only, args.habitat_only, args.daily_only)
    if not verify():
        raise SystemExit("some files are not served correctly")


if __name__ == "__main__":
    main()
