"""The checks a new model must pass before its national files are released. Each one stops with an error if it fails.

    python -m soppsted.national_checks v2-parity     # the source mosaics reproduce the published v2 map
    python -m soppsted.national_checks v3-dry-run    # the v3 features and models are complete on three blocks
    python -m soppsted.national_checks habitat       # shares and regional means of the new habitat archives
    python -m soppsted.national_checks timing        # scale and exact bytes of the new timing grids, and live = hindcast
    python -m soppsted.national_checks remote        # the public files are the local ones

Results are saved in `outputs/norway_v3/checks/`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import io
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import httpx
import mercantile
import numpy as np
import pandas as pd
from PIL import Image
from pmtiles.reader import MmapSource, Reader

from soppsted import national_tiles as nt
from soppsted import national_timing_export as te
from soppsted import timing_v3 as tv
from soppsted.config import (
    DATA_END_YEAR,
    DATA_START_YEAR,
    MODELS_DIR,
    OUTPUT_DIR,
    TARGET_SPECIES,
)
from soppsted.national_upload import check_public_file
from soppsted.release_v3 import load_v3_bundle
from soppsted.sr16_stats import HABITAT_SR16_FEATURES, sr16_window_stats_points

BACKUP_DIR = OUTPUT_DIR / "norway_v2_backup"
CHECKS_DIR = nt.STAGING_DIR / "checks"
SLUGS = [sp.slug for sp in TARGET_SPECIES]

# v2 as it was published. Its depth-to-water calibration has a file of its own, so it can never end up in a v3 run
V2 = nt.Recipe(
    MODELS_DIR / "soppsted_v2_frozen.pkl", BACKUP_DIR / "weather_cell_normals.json",
    OUTPUT_DIR / "datasets_v2", nt.grid.CACHE_DIR / "dtw_calibration_v2.json",
)
PLACES = {
    "Bergen": (5.45, 60.36),
    "Stavanger": (5.85, 58.92),
    "Søndeled": (9.075, 58.80),
    "Oslomarka": (10.72, 60.02),
    "Lillehammer": (10.55, 61.13),
    "Østerdalen": (11.05, 61.57),
    "Trondheim": (10.25, 63.38),
    "Tromsø": (19.05, 69.63),
    "Alta": (23.35, 69.90),
}
PARITY_PLACES = ("Oslomarka", "Søndeled", "Bergen", "Trondheim", "Tromsø")
DRY_RUN_PLACES = ("Oslomarka", "Søndeled", "Tromsø")
REMOTE_PLACES = ("Oslomarka", "Søndeled", "Bergen", "Østerdalen", "Trondheim", "Tromsø", "Alta")
REGIONAL_SPECIES = ("kantarell", "steinsopp", "blomkalsopp", "furumatriske")

PARITY_MIN_SHARE = 0.99
SR16_TOLERANCE = 1e-5
N_SR16_POINTS = 4_000
# Share of the forest area in the top 10 % (byte 230 and up). The calibration itself is judged before the clear-cut
# penalty, where every species should have a tenth. The penalty then only takes area away, and not equally: forestry
# harvests productive, mature spruce first, so 5.9 % of the best ground for steinsopp was cut in the last ten years,
# against 4.0 % of all forest. Species of such forest therefore end below 9.6 %. That is the ecology and not a
# calibration error, so the floor after the penalty is lower instead of the quantiles being stretched to hide it.
TOP10_BEFORE_PENALTY = (0.098, 0.102)
TOP10_AFTER_PENALTY = (0.090, 0.101)
CLASS_BYTES = {"top25": 191, "top10": 230, "top5": 242}
SEASON_MEAN_TOLERANCE = 0.01
MAX_SHARE_AT_CAP = 0.01
IN_SEASON_LIVE_DAY = date(2026, 9, 10)


class CheckFailed(RuntimeError):
    pass


def _finish(name: str, result: dict, failures: list[str]) -> dict:
    result = {"check": name, "pass": not failures, "failures": failures, **result}
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKS_DIR / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    if failures:
        raise CheckFailed(f"{name}: " + "; ".join(failures))
    print(f"[check] {name}: passed", flush=True)
    return result


def _block_of(place: str) -> mercantile.Tile:
    return mercantile.tile(*PLACES[place], nt.BLOCK_ZOOM)


# --- v2 parity ----------------------------------------------------------------------------------


def v2_habitat_bytes(models: dict, features: pd.DataFrame, recent_cut: np.ndarray) -> np.ndarray:
    """(species, pixel) bytes by v2's own rule: whole percentiles among v2's background points."""
    logits, out = nt.predict_logits(models, features), []
    for sp, values in zip(TARGET_SPECIES, logits, strict=True):
        pct = np.searchsorted(models[sp.slug]["bg_logit_percentiles"], values, side="right").astype(np.float32)
        pct = np.where(recent_cut, pct * nt.RECENT_CUT_FACTOR, pct)
        out.append(np.clip(np.round(pct * 2.55), 1, 255).astype(np.uint8))
    return np.stack(out)


def _parity_of_block(place: str) -> dict:
    tile = _block_of(place)
    block = nt.block_features(tile, V2)
    found = v2_habitat_bytes(nt._shared(V2)["models"], block.table, block.recent_cut)
    images = [nt.archive_block(BACKUP_DIR / f"{name}.pmtiles", tile) for name in nt.HABITAT_ARCHIVES]
    published = np.concatenate([image[block.forest] for image in images], axis=1).T
    diff = np.abs(found.astype(np.int16) - published)
    near = diff <= 1
    site = {}
    for name, image in nt.site_values(block).items():
        off = np.abs(image[block.forest].astype(np.int16) - nt.archive_block(nt.OUT_DIR / f"{name}.pmtiles", tile)[block.forest])
        site[name] = [round(float(v), 6) for v in (off <= 1).mean(axis=0)]
    return {
        "place": place, "block": f"{tile.z}/{tile.x}/{tile.y}", "n_forest_pixels": int(block.forest.sum()),
        "share_within_1": float(near.mean()),
        "share_exact": float((diff == 0).mean()),
        "share_with_all_species_within_1": float(near.all(axis=0).mean()),
        "max_abs_diff": int(diff.max()),
        "per_species": dict(zip(SLUGS, near.mean(axis=1).round(6).tolist(), strict=True)),
        "site_share_within_1_rgba": site,
    }


def v2_parity(workers: int = 5) -> dict:
    nt.calibrate_dtw(V2)
    with ProcessPoolExecutor(workers) as pool:
        blocks = list(pool.map(_parity_of_block, PARITY_PLACES))
    failures = []
    for b in blocks:
        worst = min(b["per_species"], key=b["per_species"].get)
        print(f"[check] v2 parity {b['place']} {b['block']}: {b['n_forest_pixels']:,} px, within 1 byte {b['share_within_1']:.3%}, "
              f"exact {b['share_exact']:.3%}, worst species {worst} {b['per_species'][worst]:.3%}, all 16 at once "
              f"{b['share_with_all_species_within_1']:.3%}, largest difference {b['max_abs_diff']}", flush=True)
        print(f"        site rgba {b['site_share_within_1_rgba']}", flush=True)
        if b["per_species"][worst] < PARITY_MIN_SHARE:
            failures.append(f"{b['place']}: {worst} matches on {b['per_species'][worst]:.3%}")
    return _finish("v2-parity", {"min_share": PARITY_MIN_SHARE, "blocks": blocks}, failures)


# --- v3 dry run ---------------------------------------------------------------------------------


def _dry_run_of_block(place: str) -> dict:
    tile = _block_of(place)
    block = nt.block_features(tile, nt.V3)
    sr16, missing = nt.sr16_features(block.x, block.y)
    picks = np.sort(np.random.default_rng(3).choice(len(sr16), N_SR16_POINTS, replace=False))
    points, flags = sr16_window_stats_points(block.x[picks], block.y[picks], nt.MAP_YEAR)
    here = sr16.iloc[picks][HABITAT_SR16_FEATURES].to_numpy(np.float64)
    there = points[HABITAT_SR16_FEATURES].to_numpy(np.float64)
    if not np.array_equal(np.isnan(here), np.isnan(there)) or not np.array_equal(flags.dropped, missing[picks]):
        raise CheckFailed(f"{place}: SR16 is missing in different pixels in the grid and at the points")
    models = nt._shared(nt.V3)
    features = pd.concat([block.table, sr16], axis=1)
    primary = nt.predict_logits(models["models"], features[~missing])
    fallback = nt.predict_logits(models["fallback_models"], block.table)
    return {
        "place": place, "block": f"{tile.z}/{tile.x}/{tile.y}", "n_forest_pixels": len(sr16),
        "n_fallback_pixels": int(missing.sum()),
        "sr16_points_compared": len(picks),
        "sr16_max_abs_diff": float(np.nanmax(np.abs(here - there))),
        "sr16_nan_in_scored_pixels": int(sr16.loc[~missing, HABITAT_SR16_FEATURES].isna().to_numpy().sum()),
        "non_finite_a3": int((~np.isfinite(primary)).sum()), "non_finite_a1": int((~np.isfinite(fallback)).sum()),
        "a3_range": [float(primary.min()), float(primary.max())], "a1_range": [float(fallback.min()), float(fallback.max())],
        "nan_share_of_v2_features": {c: round(float(s), 4) for c, s in block.table.isna().mean().items() if s > 0},
    }


def v3_dry_run() -> dict:
    nt.calibrate_dtw(nt.V3)
    with ProcessPoolExecutor(len(DRY_RUN_PLACES)) as pool:
        blocks = list(pool.map(_dry_run_of_block, DRY_RUN_PLACES))
    failures = []
    for b in blocks:
        print(f"[check] dry run {json.dumps(b, ensure_ascii=False)}", flush=True)
        if b["sr16_max_abs_diff"] > SR16_TOLERANCE:
            failures.append(f"{b['place']}: SR16 differs by {b['sr16_max_abs_diff']}")
        if b["sr16_nan_in_scored_pixels"] or b["non_finite_a3"] or b["non_finite_a1"]:
            failures.append(f"{b['place']}: missing values")
        for arm in ("a3_range", "a1_range"):
            if b[arm][0] < nt.LOGIT_RANGE[0] or b[arm][1] >= nt.LOGIT_RANGE[1]:
                failures.append(f"{b['place']}: {arm} is outside the histogram")
    return _finish("v3-dry-run", {"blocks": blocks}, failures)


# --- Habitat archives ---------------------------------------------------------------------------


def _byte_histograms(xy: tuple[int, int], directory: Path) -> tuple[np.ndarray, int, int]:
    """(species, byte) area-weighted counts of one block, its forest pixels, and pixels where habitat and forest differ."""
    tile = mercantile.Tile(*xy, nt.BLOCK_ZOOM)
    forest = nt.archive_block(nt.META_PATH, tile)[..., 3] > 0
    weights, out, wrong = nt.area_weights(tile, forest), [], 0
    for name in nt.HABITAT_ARCHIVES:
        image = nt.archive_block(directory / f"{name}.pmtiles", tile)
        wrong += int(((image > 0) != forest[..., None]).sum())
        out += [np.bincount(image[..., c][forest], weights=weights, minlength=256) for c in range(4)]
    return np.stack(out), int(forest.sum()), wrong


def national_shares(directory: Path, workers: int = 12) -> tuple[dict[str, dict[str, float]], int, int]:
    """Share of Norway's forest area at or above each class limit, per species."""
    blocks = [(t.x, t.y) for t in nt.published_blocks()]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(partial(_byte_histograms, directory=directory), blocks))
    total = sum(p[0] for p in parts)
    shares = {
        slug: {name: float(h[limit:].sum() / h.sum()) for name, limit in CLASS_BYTES.items()}
        for slug, h in zip(SLUGS, total, strict=True)
    }
    return shares, sum(p[1] for p in parts), sum(p[2] for p in parts)


def _before_penalty_of_block(xy: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Per species: the area at byte 230 and up without the clear-cut penalty, and the part of it on recent cuts.

    The last value of both is for all forest.
    """
    tile, quantiles = mercantile.Tile(*xy, nt.BLOCK_ZOOM), nt._quantiles()
    alpha = nt.archive_block(nt.META_PATH, tile)[..., 3]
    forest = alpha > 0
    weights, recent_cut = nt.area_weights(tile, forest), alpha[forest] == nt.ALPHA_RECENT_CUT
    with np.load(nt.logits_path(tile)) as z:
        logits, fallback = z["logits"], z["fallback"]
    never, top, top_cut = np.zeros_like(recent_cut), [], []
    for k, slug in enumerate(SLUGS):
        q = (np.array(quantiles[arm][slug]) for arm in ("A3", "A1"))
        best = nt.habitat_bytes(logits[k], fallback, never, *q) >= CLASS_BYTES["top10"]
        top.append(weights[best].sum())
        top_cut.append(weights[best & recent_cut].sum())
    return np.array([*top, weights.sum()]), np.array([*top_cut, weights[recent_cut].sum()])


def shares_before_penalty(workers: int = 12) -> tuple[dict[str, dict[str, float]], float]:
    """Top 10 % share before the penalty and how much of it is recently cut, per species. Then the latter for all forest."""
    blocks = [(t.x, t.y) for t in nt.published_blocks()]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_before_penalty_of_block, blocks))
    top, cut = sum(p[0] for p in parts), sum(p[1] for p in parts)
    shares = {
        slug: {"top10": float(top[k] / top[-1]), "recent_cut": float(cut[k] / top[k])} for k, slug in enumerate(SLUGS)
    }
    return shares, float(cut[-1] / top[-1])


def _read_tile(path: Path, z: int, x: int, y: int) -> np.ndarray:
    with path.open("rb") as f:
        return np.array(Image.open(io.BytesIO(Reader(MmapSource(f)).get(z, x, y))))


def regional_means(directory: Path) -> dict[str, dict]:
    """Mean byte over the forest of one z11 tile per place, and over the 4 x 4 pixels that cover it at z5."""
    out = {}
    for place, at in PLACES.items():
        t = mercantile.tile(*at, nt.MAX_ZOOM)
        up = 1 << (nt.MAX_ZOOM - nt.MIN_ZOOM)
        n = nt.TILE // up
        r, c = t.y % up * n, t.x % up * n
        forest = _read_tile(nt.META_PATH, t.z, t.x, t.y)[..., 3] > 0
        low_forest = _read_tile(nt.META_PATH, nt.MIN_ZOOM, t.x // up, t.y // up)[r:r + n, c:c + n, 3] > 0
        weight = nt._children(forest, up).sum(axis=-1)[low_forest]
        row = {}
        for slug in REGIONAL_SPECIES:
            k = SLUGS.index(slug)
            path = directory / f"{nt.HABITAT_ARCHIVES[k // 4]}.pmtiles"
            low = _read_tile(path, nt.MIN_ZOOM, t.x // up, t.y // up)[r:r + n, c:c + n, k % 4]
            row[slug] = {
                "z11": round(float(_read_tile(path, t.z, t.x, t.y)[..., k % 4][forest].mean()), 1),
                "z5": round(float(np.average(low[low_forest], weights=weight)), 1),
            }
        out[place] = row
    return out


def habitat(directory: Path = nt.STAGING_DIR) -> dict:
    """Needs the logits in `tile_cache/`, so it has to run before the cache is deleted."""
    shares, n_pixels, wrong = national_shares(directory)
    before, cut_share = shares_before_penalty()
    quantiles = json.loads(nt.QUANTILES_PATH.read_text())
    failures = []
    if wrong:
        failures.append(f"{wrong} pixels have habitat outside the forest, or forest without habitat")
    if n_pixels != quantiles["n_forest_pixels"]:
        failures.append("another number of forest pixels than was scored")
    print(f"[check] {n_pixels:,} forest pixels. Share of the forest area, weighted by cos2(latitude):")
    for slug, s in shares.items():
        print(f"        {slug:24s} top 25 % {s['top25']:.3%}  top 10 % {s['top10']:.3%}  top 5 % {s['top5']:.3%}  "
              f"top 10 % before the penalty {before[slug]['top10']:.3%}, of which recently cut {before[slug]['recent_cut']:.2%}")
        for when, share, (low, high) in (
            ("before", before[slug]["top10"], TOP10_BEFORE_PENALTY), ("after", s["top10"], TOP10_AFTER_PENALTY),
        ):
            if not low <= share <= high:
                failures.append(f"{slug}: {share:.3%} in the top 10 % {when} the clear-cut penalty")
    means = {"v3": regional_means(directory), "v2": regional_means(BACKUP_DIR)}
    for place, row in means["v3"].items():
        text = "  ".join(f"{s} {v['z5']}/{v['z11']} (v2 {means['v2'][place][s]['z11']})" for s, v in row.items())
        print(f"        {place:12s} z5/z11 {text}")
        # Averaging bytes at z5 rounds each pixel by at most a half
        failures += [f"{place} {s}: z5 and z11 differ" for s, v in row.items() if abs(v["z5"] - v["z11"]) > 0.6]
    fallback = {k: v for k, v in quantiles.items() if "fallback" in k}
    print(f"[check] {fallback}")
    result = {"n_forest_pixels": n_pixels, "shares": shares, "before_penalty": before, "recent_cut_share_of_forest": cut_share,
              "regional_means": means, **fallback}
    return _finish("habitat", result, failures)


# --- Timing grids -------------------------------------------------------------------------------


def _season_sums(year: int) -> np.ndarray:
    """(species, [sum, days at the cap, days]) over every cell, class and core-season day of a year."""
    bundle, out = load_v3_bundle(), np.zeros((len(TARGET_SPECIES), 3))
    weather = pd.read_parquet(
        te.WEATHER_PATH, columns=te.WEATHER_COLUMNS,
        filters=[("date", ">=", pd.Timestamp(year, 1, 1)), ("date", "<=", pd.Timestamp(year, 12, 31))],
    )
    doy = weather["date"].dt.dayofyear.to_numpy()
    for k, sp in enumerate(TARGET_SPECIES):
        core = weather[(doy >= sp.season_start_doy) & (doy <= sp.season_end_doy)]
        for mc in range(tv.N_CLASSES):
            mult = tv.predict_multipliers(bundle, core, k, None, mc)
            out[k] += mult.sum(), (mult >= tv.MULT_MAX - 1e-9).sum(), mult.size
    return out


def _grid_difference(entry: dict, directory: Path) -> tuple[str, int, int]:
    """(file, bytes compared, bytes that are not `round(multipliers x 40)`)"""
    dates = pd.to_datetime(entry["dates"])
    rows = pd.read_parquet(te.WEATHER_PATH, columns=te.WEATHER_COLUMNS, filters=[("date", "in", list(dates))])
    rows = rows.sort_values(["cell_id", "date"])
    stored = np.frombuffer((directory / entry["file"]).read_bytes(), np.uint8, offset=24)
    wanted = _multiplier_bytes(load_v3_bundle(), rows, len(dates))
    return entry["file"], wanted.size, int((stored[:wanted.size] != wanted.ravel()).sum())


def _multiplier_bytes(bundle: dict, rows: pd.DataFrame, n_days: int) -> np.ndarray:
    """[cell][species][class][day] as the grids store them. `rows` is sorted by cell and date."""
    mult = tv.multipliers(bundle, rows).reshape(len(TARGET_SPECIES), tv.N_CLASSES, -1, n_days)
    return np.round(mult.transpose(2, 0, 1, 3) * 40).astype(np.uint8)


def live_against_hindcast(bundle: dict, today: date, first: date) -> dict:
    """Byte differences between the live path, with weather fetched now, and the hindcast table on the same days."""
    history = pd.read_parquet(te.WEATHER_PATH, columns=te.WEATHER_COLUMNS, filters=[("date", ">=", pd.Timestamp(first))])
    live = te.live_weather(today, bundle["weather_normals"], keep_from=first)
    days = sorted(set(history["date"]) & set(live["date"]))
    both = [
        _multiplier_bytes(bundle, t[t["date"].isin(days)].sort_values(["cell_id", "date"]), len(days)).astype(np.int16)
        for t in (live, history)
    ]
    diff = np.abs(both[0] - both[1])
    return {
        "today": str(today), "first": str(days[0].date()), "last": str(days[-1].date()), "n_days": len(days),
        "n_values": int(diff.size), "n_above_zero": int((both[1] > 0).sum()),
        "max_abs_byte_diff": int(diff.max()), "n_differ": int((diff > 0).sum()), "n_above_1": int((diff > 1).sum()),
    }


def timing(directory: Path = nt.STAGING_DIR) -> dict:
    bundle, failures = load_v3_bundle(), []
    with ProcessPoolExecutor(5) as pool:
        sums = sum(pool.map(_season_sums, range(DATA_START_YEAR, DATA_END_YEAR + 1)))
    season = {
        slug: {"season_mean": float(s[0] / s[2]), "share_at_cap": float(s[1] / s[2])} for slug, s in zip(SLUGS, sums, strict=True)
    }
    total = sums.sum(axis=0)
    overall = {"season_mean": float(total[0] / total[2]), "share_at_cap": float(total[1] / total[2])}
    for name, s in {**season, "overall": overall}.items():
        print(f"[check] {name:24s} season mean {s['season_mean']:.5f}, at 5.5 {s['share_at_cap']:.4%}")
        if abs(s["season_mean"] - 1.0) > SEASON_MEAN_TOLERANCE or s["share_at_cap"] >= MAX_SHARE_AT_CAP:
            failures.append(f"{name}: season mean {s['season_mean']:.4f}, {s['share_at_cap']:.3%} at the cap")

    manifest = json.loads((directory / te.MANIFEST.name).read_text())
    entries = [*manifest["daily_seasons"].values(), *(v for k, v in manifest["timelines"].items() if k != "live_9d")]
    with ProcessPoolExecutor(4) as pool:
        grids = list(pool.map(partial(_grid_difference, directory=directory), entries))
    for file, n, n_wrong in grids:
        print(f"[check] {file}: {n_wrong} of {n:,} bytes differ from round(multipliers x 40)")
        if n_wrong:
            failures.append(f"{file}: {n_wrong} bytes differ")

    last = date.today()
    live = [
        live_against_hindcast(bundle, IN_SEASON_LIVE_DAY, IN_SEASON_LIVE_DAY),
        live_against_hindcast(bundle, last, last - timedelta(days=60)),
    ]
    for run in live:
        print(f"[check] live against hindcast {run}")
        if run["max_abs_byte_diff"] > 1:
            failures.append(f"live from {run['today']}: {run['n_above_1']} values differ by more than 1 byte")
    result = {"overall": overall, "per_species": season, "grids": [list(g) for g in grids], "live": live}
    return _finish("timing", result, failures)


# --- Public files -------------------------------------------------------------------------------


def _remote_reader(client: httpx.Client, url: str) -> Reader:
    def get(offset: int, length: int) -> bytes:
        resp = client.get(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
        if resp.status_code != 206:
            raise CheckFailed(f"{url}: status {resp.status_code}")
        return resp.content

    return Reader(get)


def remote(directory: Path = nt.OUT_DIR, base: str = te.BASE_URL) -> dict:
    archives = [f"{name}.pmtiles" for name in nt.HABITAT_ARCHIVES]
    timing_files = sorted(p.name for p in directory.glob("timing_*.bin"))
    documents = ["backtest_report_v3.json", "weather_cell_normals.json", "norway_manifest.json"]
    if len(timing_files) != 8:
        raise CheckFailed(f"expected 8 timing grids, found {timing_files}")
    failures, tiles, whole = [], 0, {}
    fresh = {"v": str(time.time_ns())}  # the edge keeps the old file at the plain address for up to a day
    with httpx.Client(timeout=120.0) as client:
        for name in (*archives, *timing_files, *documents):
            failed, line = check_public_file(client, f"{base}/{name}", directory / name, fresh)
            print(f"[check] {line}")
            failures += [f"{name}: {what}" for what in failed]
        for name in archives:
            there = _remote_reader(client, f"{base}/{name}")
            with (directory / name).open("rb") as f:
                here = Reader(MmapSource(f))
                for place in REMOTE_PLACES:
                    t = mercantile.tile(*PLACES[place], nt.MAX_ZOOM)
                    wanted = here.get(t.z, t.x, t.y)
                    if wanted is None or there.get(t.z, t.x, t.y) != wanted:
                        failures.append(f"{name}: the tile at {place} differs")
                    tiles += 1
        for name in (*timing_files, *documents):
            local = (directory / name).read_bytes()
            resp = client.get(f"{base}/{name}", params=fresh)
            whole[name] = resp.status_code == 200 and resp.content == local
            if not whole[name]:
                failures.append(f"{name}: the whole file differs")
    print(f"[check] {tiles} tiles and {len(whole)} whole files compared")
    hashes = {n: hashlib.sha256((directory / n).read_bytes()).hexdigest() for n in (*archives, *timing_files, *documents)}
    return _finish("remote", {"tiles_compared": tiles, "whole_files": whole, "sha256": hashes}, failures)


CHECKS: dict[str, Callable[[], dict]] = {
    "v2-parity": v2_parity, "v3-dry-run": v3_dry_run, "habitat": habitat, "timing": timing, "remote": remote,
}


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=CHECKS)
    args = parser.parse_args(argv)
    started = time.time()
    CHECKS[args.check]()
    print(f"[check] {args.check} took {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
