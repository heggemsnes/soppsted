"""Observations from GBIF: finds of the target species, a background of other soil fungi, and host trees.

1. Terrestrial soil-dwelling macrofungi TGB ONLY (Boletales, Russulales, Cantharellales, Agaricales)
   — excludes wood-decay polypores (*Fomitopsis*, *Phellopilus*).
2. Month-by-month stratified sampling across Jun-Nov (2017-2025) so late autumn is as well
   represented as summer. GBIF returns records by date, so one capped query per year would lose Sep-Nov.
3. ALL of mainland Norway, fetched as two sectors that are cached separately: `south` (to 64.2 N) and
   `north` (64.2-71.3 N: Nord-Trøndelag, Nordland, Troms, Finnmark). See `extend_gbif_north`.
4. Observer capping (max 10/species/year, max 25/bg/year) so top-10 mycologists cannot dominate.
5. Pseudo-checklist construction (observer-day-2km visits with >=3 terrestrial species -> effort!).
6. Strictly isolated 2026 prospective holdout saved separately and NEVER touched during training!
7. Norwegian ectomycorrhizal host-tree occurrences (Eik, Bøk, Hassel, Bjørk, Gran, Furu) for AlphaEarth!
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from pyproj import Transformer

from soppsted.config import (
    DATA_END_YEAR,
    DATA_START_YEAR,
    HOST_TREE_GROUPS,
    NATIONAL_TRAIN_WKT,
    NORTH_SECTOR_LAT,
    PROSPECTIVE_YEAR,
    RAW_DIR,
    SOUTH_SECTOR_WKT,
    TARGET_SPECIES,
    TERRESTRIAL_BG_ORDERS,
)

GBIF_URL = "https://api.gbif.org/v1/occurrence/search"
BG_MONTHS = (6, 7, 8, 9, 10, 11)
_QUALITY_PARAMS = {"country": "NO", "hasCoordinate": "true", "hasGeospatialIssue": "false"}
SOUTH_PARAMS = {**_QUALITY_PARAMS, "geometry": SOUTH_SECTOR_WKT}
NORTH_PARAMS = {
    **_QUALITY_PARAMS,
    "geometry": NATIONAL_TRAIN_WKT,
    "decimalLatitude": f"{NORTH_SECTOR_LAT[0]},{NORTH_SECTOR_LAT[1]}",
}
_TO_UTM33 = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)


def _get_page(client: httpx.Client, params: dict) -> dict:
    for attempt in range(10):
        resp = client.get(GBIF_URL, params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = float(resp.headers.get("Retry-After", 1.5 * (attempt + 1)))
            time.sleep(min(wait, 12.0))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"GBIF API failed after retries for {params}")


def _fetch_paginated(
    client: httpx.Client,
    params: dict,
    max_records: int = 3000,
) -> list[dict]:
    records: list[dict] = []
    offset = 0
    page_size = 300
    while offset < max_records:
        payload = _get_page(client, {**params, "limit": min(page_size, max_records - offset), "offset": offset})
        batch = payload.get("results", [])
        if not batch:
            break
        records.extend(batch)
        if payload.get("endOfRecords") or len(batch) < page_size:
            break
        offset += len(batch)
        time.sleep(0.18)
    return records


def _normalize_records(
    raw: list[dict],
    species_slug: str,
    max_uncertainty_m: float = 250.0,
    max_per_observer_year: int | None = 10,
) -> pd.DataFrame:
    rows = []
    for rec in raw:
        lat = rec.get("decimalLatitude")
        lon = rec.get("decimalLongitude")
        event_date = rec.get("eventDate")
        if lat is None or lon is None or not event_date:
            continue
        date_str = str(event_date)[:10]
        if len(date_str) != 10 or date_str[4] != "-" or date_str[7] != "-":
            continue
        unc = rec.get("coordinateUncertaintyInMeters")
        unc_val = float(unc) if unc is not None else 100.0
        if unc_val > max_uncertainty_m:
            continue
        obs_by = str(rec.get("recordedBy") or "unknown").strip()[:80]
        rows.append({
            "obs_id": str(rec.get("key", "")),
            "species_slug": species_slug,
            "species_key": int(rec.get("speciesKey") or 0),
            "scientific_name": rec.get("species") or rec.get("scientificName", ""),
            "order_name": rec.get("order", ""),
            "event_date": date_str,
            "lat": float(lat),
            "lon": float(lon),
            "coord_uncertainty_m": unc_val,
            "recorded_by": obs_by,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    dt = pd.to_datetime(df["event_date"], errors="coerce")
    df = df[dt.notna()].copy()
    dt = dt[dt.notna()]
    df["year"] = dt.dt.year.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["doy"] = dt.dt.dayofyear.astype(int)
    df["dow"] = dt.dt.dayofweek.astype(int)

    xs, ys = _TO_UTM33.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    df["x_utm33"] = xs.astype(np.float64)
    df["y_utm33"] = ys.astype(np.float64)

    # Deduplicate same species + 64m cell + date (keeps sharpest GPS coordinate)
    df["cell_64m"] = (
        (df["x_utm33"] // 64).astype(int).astype(str)
        + "_"
        + (df["y_utm33"] // 64).astype(int).astype(str)
    )
    df = df.sort_values("coord_uncertainty_m").drop_duplicates(
        subset=["species_slug", "event_date", "cell_64m"], keep="first"
    )

    # Cap per observer per year so hyper-active collectors cannot dominate spatial/habitat weights
    if max_per_observer_year is not None:
        df = (
            df.sample(frac=1.0, random_state=42)
            .groupby(["recorded_by", "year"], group_keys=False)
            .head(max_per_observer_year)
            .reset_index(drop=True)
        )

    df["sample_weight"] = np.clip(1.0 / (1.0 + df["coord_uncertainty_m"] / 150.0), 0.35, 1.0)
    df["source"] = "gbif"
    df["obs_type"] = "gbif_presence"
    return df.reset_index(drop=True)


def _update_target_table(
    client: httpx.Client,
    path: Path,
    base_params: dict,
    years: Iterable[int],
    force: bool = False,
) -> None:
    """Fetch the target species missing from `path` and append them; cached rows stay as they are."""
    cached = pd.read_parquet(path) if path.exists() and not force else None
    have = set(cached["species_slug"]) if cached is not None else set()
    missing = [sp for sp in TARGET_SPECIES if sp.slug not in have]
    if not missing:
        print(f"[gbif_v2] Using cached {path.name}")
        return

    frames = [] if cached is None else [cached]
    for sp in missing:
        raw = []
        for yr in years:
            raw.extend(
                _fetch_paginated(
                    client,
                    {**base_params, "taxonKey": sp.gbif_taxon_key, "year": str(yr), "month": "5,11"},
                    max_records=1200,
                )
            )
        clean = _normalize_records(raw, sp.slug, max_uncertainty_m=250.0, max_per_observer_year=12)
        print(f"[gbif_v2] {sp.norwegian_name:20s} ({path.stem}): {len(raw):4d} raw -> {len(clean):4d} clean")
        frames.append(clean)
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)


def drop_target_species(bg: pd.DataFrame) -> pd.DataFrame:
    """Remove finds of current target species from a cached background table.

    The background excludes targets when it is fetched, but a species promoted to target later is
    still in the cached file. Without this its own finds would count as negatives.
    """
    keys = {sp.gbif_taxon_key for sp in TARGET_SPECIES}
    return bg[~bg["species_key"].isin(keys)].reset_index(drop=True)


def bg_month_cap(month: int) -> int:
    """Background records drawn per (year, month, order) in the southern sector."""
    return 60 if month in (6, 7, 11) else 120


def _count_by_year(client: httpx.Client, params: dict, years: Iterable[int]) -> dict[int, int]:
    years = list(years)
    payload = _get_page(client, {
        **params, "year": f"{years[0]},{years[-1]}", "limit": 0, "facet": "year", "facetLimit": 50,
    })
    facets = payload.get("facets") or []
    counts = {int(c["name"]): int(c["count"]) for c in (facets[0]["counts"] if facets else [])}
    return {y: counts.get(y, 0) for y in years}


def fetch_north_background(client: httpx.Client, years: Iterable[int], seed: int = 42) -> list[dict]:
    """Draw the northern background at the SAME sampling fraction as the southern one.

    Targets are fetched completely in both sectors, while the southern background is a sample
    (`bg_month_cap` records per year x month x order). Flat caps in the north would oversample the
    background there about fourfold, and the habitat models would learn "north = no mushrooms" from
    the sampling design. Each stratum therefore gets cap * (north count / south count) records,
    drawn at random from one page at a random offset.
    """
    rng = np.random.default_rng(seed)
    years = list(years)
    out: list[dict] = []
    for month in BG_MONTHS:
        for order_key in TERRESTRIAL_BG_ORDERS.values():
            stratum = {"orderKey": order_key, "month": str(month)}
            n_south = _count_by_year(client, {**SOUTH_PARAMS, **stratum}, years)
            n_north = _count_by_year(client, {**NORTH_PARAMS, **stratum}, years)
            for yr in years:
                if n_north[yr] == 0:
                    continue
                fraction = min(1.0, bg_month_cap(month) / max(n_south[yr], 1))
                expected = fraction * n_north[yr]
                # Random rounding keeps the expected fraction exact in strata that deserve < 1 record
                n_draw = int(expected) + int(rng.random() < expected % 1.0)
                if n_draw == 0:
                    continue
                page = 300
                offset = int(rng.integers(0, max(n_north[yr] - page, 0) + 1))
                batch = _get_page(
                    client, {**NORTH_PARAMS, **stratum, "year": str(yr), "limit": page, "offset": offset}
                ).get("results", [])
                pick = rng.permutation(len(batch))[:n_draw]
                out.extend(batch[i] for i in pick)
    return out


def _append_rows(path: Path, new: pd.DataFrame) -> int:
    """Append unseen observations to a cached table. Existing rows keep their values and order."""
    cached = pd.read_parquet(path)
    fresh = new[~new["obs_id"].isin(cached["obs_id"])] if len(new) else new
    if len(fresh):
        tmp = path.with_suffix(".part")
        pd.concat([cached, fresh], ignore_index=True).to_parquet(tmp, index=False)
        tmp.replace(path)
    return len(fresh)


def extend_gbif_north(paths: dict[str, Path]) -> None:
    """Fetch the northern sector for every table and append it to the cached southern rows.

    `north_sector_done.json` lists finished steps, since "no finds in the north" is a valid result.
    """
    done_path = paths["targets"].parent / "north_sector_done.json"
    done: set[str] = set(json.loads(done_path.read_text())) if done_path.exists() else set()

    def finish(step: str, table: str, rows: pd.DataFrame) -> None:
        n = _append_rows(paths[table], rows)
        done.add(step)
        done_path.write_text(json.dumps(sorted(done), indent=1))
        print(f"[gbif_v2] North {step:42s}: +{n:4d} rows")

    dev_years = range(DATA_START_YEAR, DATA_END_YEAR + 1)
    with httpx.Client(timeout=30.0) as client:
        for table, years in (("targets", f"{DATA_START_YEAR},{DATA_END_YEAR}"), ("prospective_2026", str(PROSPECTIVE_YEAR))):
            for sp in TARGET_SPECIES:
                step = f"{table}:{sp.slug}"
                if step in done:
                    continue
                raw = _fetch_paginated(
                    client, {**NORTH_PARAMS, "taxonKey": sp.gbif_taxon_key, "year": years, "month": "5,11"}
                )
                finish(step, table, _normalize_records(raw, sp.slug, max_uncertainty_m=250.0, max_per_observer_year=12))

        target_keys = {sp.gbif_taxon_key for sp in TARGET_SPECIES}
        for table, years in (("background", dev_years), ("bg_2026", [PROSPECTIVE_YEAR])):
            if table in done:
                continue
            raw = [r for r in fetch_north_background(client, years) if r.get("speciesKey") not in target_keys]
            finish(table, table, _normalize_records(raw, "background", max_uncertainty_m=200.0, max_per_observer_year=25))


def fetch_national_gbif_v2(force: bool = False) -> dict[str, Path]:
    """Fetch the southern sector (or reuse its cache), then append whatever is missing from the north."""
    out_dir = RAW_DIR / "gbif_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "targets": out_dir / "targets_2017_2025.parquet",
        "background": out_dir / "terrestrial_bg_2017_2025.parquet",
        "prospective_2026": out_dir / "targets_2026_FROZEN.parquet",
        "bg_2026": out_dir / "terrestrial_bg_2026_FROZEN.parquet",
        "host_trees": out_dir / "host_trees_norway.parquet",
    }

    base_params = SOUTH_PARAMS

    with httpx.Client(timeout=30.0) as client:
        # 1. Target species 2017-2025 (development window), fetched year by year
        # so we never hit pagination caps on abundant species
        _update_target_table(
            client, paths["targets"], base_params,
            years=range(DATA_START_YEAR, DATA_END_YEAR + 1), force=force,
        )

        # 2. Terrestrial soil-dwelling macrofungi Target-Group Background (Jun-Nov month-stratified!)
        # Sampling evenly across all 6 months x 4 soil orders x 9 years eliminates the Sep-Nov truncation bug!
        if not paths["background"].exists() or force:
            target_keys = {sp.gbif_taxon_key for sp in TARGET_SPECIES}
            bg_raw_all: list[dict] = []
            for yr in range(DATA_START_YEAR, DATA_END_YEAR + 1):
                yr_cnt = 0
                for month in BG_MONTHS:
                    # Order mix matching terrestrial ectomycorrhizal/soil macrofungi (zero polypores!)
                    for ord_name, ord_key in TERRESTRIAL_BG_ORDERS.items():
                        cap = bg_month_cap(month)
                        batch = _fetch_paginated(
                            client,
                            {**base_params, "orderKey": ord_key, "year": str(yr), "month": str(month)},
                            max_records=cap,
                        )
                        bg_raw_all.extend(batch)
                        yr_cnt += len(batch)
                print(f"[gbif_v2] Terrestrial BG {yr}: {yr_cnt:4d} raw (Jun-Nov stratified, 4 soil orders)")

            # Keep ALL records (including targets temporarily) to build observer-day pseudo-checklists!
            bg_clean = _normalize_records(
                [r for r in bg_raw_all if r.get("speciesKey") not in target_keys],
                "background",
                max_uncertainty_m=200.0,
                max_per_observer_year=25,
            )
            bg_clean.to_parquet(paths["background"], index=False)
            m_dist = bg_clean["month"].value_counts().sort_index().to_dict()
            print(f"[gbif_v2] Saved {len(bg_clean):,} clean terrestrial BG | month dist: {m_dist}")
        else:
            print(f"[gbif_v2] Using cached {paths['background'].name}")

        # 3. FROZEN 2026 prospective holdout (fetched once per species, quarantined until final evaluation!)
        _update_target_table(client, paths["prospective_2026"], base_params, years=[PROSPECTIVE_YEAR], force=force)

        if not paths["bg_2026"].exists() or force:
            # Matching 2026 terrestrial background for prospective spatial evaluation
            target_keys = {sp.gbif_taxon_key for sp in TARGET_SPECIES}
            bg26_raw = []
            for month in BG_MONTHS:
                for ord_key in TERRESTRIAL_BG_ORDERS.values():
                    cap = bg_month_cap(month)
                    bg26_raw.extend(
                        _fetch_paginated(
                            client,
                            {**base_params, "orderKey": ord_key, "year": str(PROSPECTIVE_YEAR), "month": str(month)},
                            max_records=cap,
                        )
                    )
            bg26_clean = _normalize_records(
                [r for r in bg26_raw if r.get("speciesKey") not in target_keys],
                "background",
                max_uncertainty_m=200.0,
                max_per_observer_year=25,
            )
            bg26_clean.to_parquet(paths["bg_2026"], index=False)
            print(f"[gbif_v2] Quarantined {len(bg26_clean):,} FROZEN 2026 terrestrial BG records.")
        else:
            print(f"[gbif_v2] Using cached {paths['bg_2026'].name}")

        # 4. Norwegian Ectomycorrhizal Host Trees (for AlphaEarth deciduous/conifer host classifier!)
        if not paths["host_trees"].exists() or force:
            tree_frames = []
            for slug, (label, keys) in HOST_TREE_GROUPS.items():
                t_raw = []
                for k in keys:
                    t_raw.extend(
                        _fetch_paginated(
                            client,
                            {**base_params, "taxonKey": k, "year": "2018,2025"},
                            max_records=600,
                        )
                    )
                df_t = _normalize_records(t_raw, slug, max_uncertainty_m=50.0, max_per_observer_year=8)
                # Cap at 450 spatially spread points per tree group for balanced training
                if len(df_t) > 450:
                    df_t = df_t.sample(n=450, random_state=42).reset_index(drop=True)
                print(f"[gbif_v2] Host tree {label:20s}: {len(df_t):4d} sharp-GPS (<50m) points")
                tree_frames.append(df_t)
            trees_df = pd.concat(tree_frames, ignore_index=True)
            trees_df.to_parquet(paths["host_trees"], index=False)
        else:
            print(f"[gbif_v2] Using cached {paths['host_trees'].name}")

    extend_gbif_north(paths)
    return paths
