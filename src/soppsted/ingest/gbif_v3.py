"""GBIF observations for v3: a full census of the background orders, and a local random draw from it.

v2 downloaded the first 60-120 records of each (year, month, order). GBIF returns records in index order, so those
were a contiguous run and mostly from the first days of the month. v3 downloads every stratum whole and draws locally:

1. Census of {south, north} x 2017-2026 x June-November x 4 orders = 480 strata, cached one file per stratum.
2. Cleaning, in this order: `_normalize_records`, rank, target species, taxonomy, forest domain, observer cap.
3. Draw per (year, month, order) with one inclusion probability for all latitudes, so the north and the south are
   sampled at the same rate by construction.

Targets are fetched whole, with the same server-side, rank and domain filters. `obs_id` is the GBIF key as in v2,
so enrichment caches keyed by it can be reused. `gbif_v2.py` stays as it was.

    python -m soppsted.ingest.gbif_v3            # fetch what is missing, then build outputs/datasets_v3/
    python -m soppsted.ingest.gbif_v3 --offline  # build from the cache only
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from PIL import Image
from pmtiles.reader import MmapSource, Reader

from soppsted.config import (
    DATA_END_YEAR,
    DATA_START_YEAR,
    OUTPUT_DIR,
    PROSPECTIVE_YEAR,
    RAW_DIR,
    TARGET_SPECIES,
    TERRESTRIAL_BG_ORDERS,
)
from soppsted.ingest.gbif_v2 import (
    BG_MONTHS,
    NORTH_PARAMS,
    SOUTH_PARAMS,
    _get_page,
    _normalize_records,
    bg_month_cap,
    drop_target_species,
)

CENSUS_DIR = RAW_DIR / "gbif_v3"
OUT_DIR = OUTPUT_DIR / "datasets_v3"
V2_DIR = OUTPUT_DIR / "datasets_v2"
SITE_META = OUTPUT_DIR / "norway" / "site_meta.pmtiles"

# eDNA soil samples (MATERIAL_SAMPLE) are not finds of fruit bodies. A list becomes a repeated parameter, meaning OR.
V3_QUALITY_PARAMS = {
    "basisOfRecord": ["HUMAN_OBSERVATION", "PRESERVED_SPECIMEN"],
    "occurrenceStatus": "PRESENT",
}
SECTORS: dict[str, dict] = {
    "south": {**SOUTH_PARAMS, **V3_QUALITY_PARAMS},
    "north": {**NORTH_PARAMS, **V3_QUALITY_PARAMS},
}
DEV_YEARS = tuple(range(DATA_START_YEAR, DATA_END_YEAR + 1))
ALL_YEARS = (*DEV_YEARS, PROSPECTIVE_YEAR)

PAGE_SIZE = 300
PAGE_DELAY_S = 0.4
COUNT_TOLERANCE = 0.005
MAX_ATTEMPTS = 4

CENSUS_COLUMNS = (
    "key", "speciesKey", "scientificName", "genus", "family", "order", "taxonRank", "eventDate", "lat", "lon",
    "coordinateUncertaintyInMeters", "recordedBy", "basisOfRecord", "datasetKey",
    "species",  # `_normalize_records` prefers this name over scientificName
)
RAW_NAMES = {"lat": "decimalLatitude", "lon": "decimalLongitude"}
TABLE_COLUMNS = (
    "obs_id", "species_slug", "species_key", "scientific_name", "order_name", "event_date", "lat", "lon",
    "coord_uncertainty_m", "recorded_by", "year", "month", "doy", "dow", "x_utm33", "y_utm33", "cell_64m",
    "sample_weight", "source", "obs_type",
)

BG_MAX_UNCERTAINTY_M = 200.0
BG_MAX_PER_OBSERVER_YEAR = 25
TARGET_MAX_UNCERTAINTY_M = 250.0
TARGET_MAX_PER_OBSERVER_YEAR = 12
DRAW_SEED = 20270101

BG_RANKS = {"SPECIES", "SUBSPECIES", "VARIETY", "FORM"}
UNITE_PATTERN = r"^SH\d"  # UNITE species hypotheses, named from DNA only
# Nearly everything else in these two orders in Norway decays wood, is corticioid or grows on cones: allowlists.
RUSSULALES_KEEP = {"Russula", "Lactarius", "Lactifluus", "Albatrellus", "Albatrellopsis", "Laeticutis"}
CANTHARELLALES_KEEP = {"Cantharellus", "Craterellus", "Pseudocraterellus", "Hydnum", "Clavulina"}
BOLETALES_DROP = {"Pseudomerulius", "Tapinella", "Coniophora", "Serpula", "Leucogyrophana", "Hydnomerulius",
                  "Penttilamyces", "Buchwaldoboletus", "Pseudoboletus"}
AGARICALES_DROP = {
    "Mycena", "Atheniella", "Hemimycena", "Resinomycena", "Roridomyces", "Panellus", "Xeromphalina", "Phloeomana",
    "Armillaria", "Flammulina", "Mucidula", "Hymenopellis", "Strobilurus", "Cylindrobasidium", "Pleurotus",
    "Hohenbuehelia", "Resupinatus", "Pluteus", "Volvopluteus", "Phyllotopsis", "Pleurocybella", "Tricholomopsis",
    "Megacollybia", "Porotheleum", "Chondrostereum", "Cheimonophyllum", "Cystostereum", "Schizophyllum", "Fistulina",
    "Merismodes", "Woldmaria", "Digitatispora", "Maireina", "Calyptella", "Crucibulum", "Cyathus", "Typhula",
    "Crepidotus", "Tubaria", "Flammulaster", "Phaeomarasmius", "Sarcomyxa", "Kuehneromyces", "Hypholoma", "Pholiota",
    "Gymnopilus", "Flammula", "Galerina", "Baeospora", "Mucronella", "Chrysomphalina", "Lichenomphalia", "Arrhenia",
    "Omphalina", "Sphagnurus", "Bogbodia", "Asterophora", "Collybia", "Dendrothele", "Granulobasidium", "Plicatura",
    "Pyrrhulomyces", "Coprinellus", "Apioperdon",
}

ZOOM, TILE = 11, 256
DOMAIN_REACH_PX = 2

FetchPage = Callable[[dict], dict]
ReadAlpha = Callable[[int, int], np.ndarray | None]


# --- Fetching -----------------------------------------------------------------------------------


def _slim(record: dict) -> dict:
    return {c: record.get(RAW_NAMES.get(c, c)) for c in CENSUS_COLUMNS}


def records_to_frame(records: list[dict]) -> pd.DataFrame:
    """One row per GBIF key, sorted by key so that nothing later depends on GBIF's order."""
    df = pd.DataFrame([_slim(r) for r in records], columns=list(CENSUS_COLUMNS))
    for col in ("key", "speciesKey"):
        df[col] = pd.array([None if r.get(col) is None else int(r[col]) for r in records], dtype="Int64")
    for col in ("lat", "lon", "coordinateUncertaintyInMeters"):
        df[col] = pd.to_numeric(df[col]).astype("float64")
    for col in set(CENSUS_COLUMNS) - {"key", "speciesKey", "lat", "lon", "coordinateUncertaintyInMeters"}:
        df[col] = df[col].astype("string")
    return df.drop_duplicates("key").sort_values("key").reset_index(drop=True)


def count_deviation(unique: int, reported: int) -> float:
    return abs(unique - reported) / max(reported, 1)


def fetch_all(fetch_page: FetchPage, params: dict, label: str, delay_s: float = PAGE_DELAY_S) -> tuple[pd.DataFrame, dict]:
    """Every record of a query. If paging drifted (unique keys differ from GBIF's count), it starts over."""
    log: list[dict] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        records: list[dict] = []
        while True:
            page = fetch_page({**params, "limit": PAGE_SIZE, "offset": len(records)})
            time.sleep(delay_s)
            batch = page.get("results", [])
            records.extend(batch)
            reported = int(page["count"])
            if not batch or page.get("endOfRecords"):
                break
        df = records_to_frame(records)
        deviation = count_deviation(len(df), reported)
        log.append({"reported": reported, "downloaded": len(records), "unique": len(df)})
        if deviation <= COUNT_TOLERANCE:
            if attempt > 1 or len(df) != reported:
                print(f"[gbif_v3] {label}: accepted on attempt {attempt}: {log}", flush=True)
            return df, {**log[-1], "attempts": attempt, "log": log, "fetched_at": datetime.now(UTC).isoformat()}
        print(f"[gbif_v3] {label}: {len(df)} unique keys against {reported} reported, retrying", flush=True)
        time.sleep(5.0 * attempt)
    raise RuntimeError(f"{label}: paging never came within {COUNT_TOLERANCE:.1%} of GBIF's count: {log}")


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _write_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(path)


def _cached_query(fetch_page: FetchPage | None, params: dict, path: Path, label: str) -> tuple[pd.DataFrame, dict]:
    """A complete query result with its count log, from disk if both are there."""
    log_path = path.with_suffix(".json")
    if path.exists() and log_path.exists():
        return pd.read_parquet(path), json.loads(log_path.read_text())
    if fetch_page is None:
        raise FileNotFoundError(f"{path} is not cached and --offline was given")
    df, log = fetch_all(fetch_page, params, label)
    _write_parquet(df, path)
    _write_json(log, log_path)
    return df, log


def stratum_id(sector: str, year: int, month: int, order: str) -> str:
    return f"{sector}_{year}_{month:02d}_{order}"


def fetch_census(fetch_page: FetchPage | None) -> tuple[pd.DataFrame, dict[str, dict]]:
    """All 480 strata, with a `sector` column. Also writes the `census_{sector}_{year}.parquet` files."""
    frames, logs = [], {}
    for sector, base in SECTORS.items():
        for year in ALL_YEARS:
            parts = []
            for month in BG_MONTHS:
                for order, order_key in TERRESTRIAL_BG_ORDERS.items():
                    name = stratum_id(sector, year, month, order)
                    params = {**base, "orderKey": order_key, "year": str(year), "month": str(month)}
                    part, logs[name] = _cached_query(fetch_page, params, CENSUS_DIR / "strata" / f"{name}.parquet", name)
                    parts.append(part)
            census = pd.concat(parts, ignore_index=True)
            path = CENSUS_DIR / f"census_{sector}_{year}.parquet"
            if not path.exists() or len(pd.read_parquet(path, columns=["key"])) != len(census):
                _write_parquet(census, path)
                print(f"[gbif_v3] {path.name}: {len(census):,} rows", flush=True)
            frames.append(census.assign(sector=sector))
    return _pool_sectors(frames), logs


def fetch_targets(fetch_page: FetchPage | None) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Every find of each target species 2017-2026, May to November as in v2."""
    tables, logs = {}, {}
    for sp in TARGET_SPECIES:
        frames = []
        for sector, base in SECTORS.items():
            name = f"targets_{sector}_{sp.slug}"
            params = {**base, "taxonKey": sp.gbif_taxon_key, "year": f"{ALL_YEARS[0]},{ALL_YEARS[-1]}", "month": "5,11"}
            df, logs[name] = _cached_query(fetch_page, params, CENSUS_DIR / "targets" / f"{name}.parquet", name)
            frames.append(df.assign(sector=sector))
        tables[sp.slug] = _pool_sectors(frames)
    return tables, logs


def _pool_sectors(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The sectors touch at 64.2 N. A record found in both belongs to the south."""
    pooled = pd.concat(frames, ignore_index=True)
    return pooled.drop_duplicates("key", keep="first").sort_values("key").reset_index(drop=True)


# --- Filters ------------------------------------------------------------------------------------


def _as_gbif_records(df: pd.DataFrame) -> list[dict]:
    """Back to GBIF's own field names, with None for missing values as `_normalize_records` expects."""
    plain = df[list(CENSUS_COLUMNS)].rename(columns=RAW_NAMES).astype(object)
    return plain.where(plain.notna(), None).to_dict("records")


def normalize(raw: pd.DataFrame, slug: str, max_uncertainty_m: float, max_per_observer_year: int | None) -> pd.DataFrame:
    """v2's `_normalize_records`, plus the census columns the v3 filters need."""
    df = _normalize_records(_as_gbif_records(raw), slug, max_uncertainty_m, max_per_observer_year)
    if df.empty:
        return pd.DataFrame(columns=[*TABLE_COLUMNS, "genus", "taxonRank", "full_name", "basisOfRecord", "sector"])
    extra = raw[["genus", "taxonRank", "scientificName", "basisOfRecord", "sector"]].rename(
        columns={"scientificName": "full_name"}
    )
    extra.index = raw["key"].astype("int64").astype(str)
    return df.join(extra, on="obs_id").sort_values("obs_id", key=lambda s: s.astype("int64")).reset_index(drop=True)


def rank_mask(ranks: pd.Series, names: pd.Series) -> pd.Series:
    """Species or lower, and not a UNITE pseudo-taxon."""
    return ranks.isin(BG_RANKS) & ~names.fillna("").str.match(UNITE_PATTERN)


def taxonomic_mask(orders: pd.Series, genera: pd.Series) -> pd.Series:
    """Soil-dwelling genera of the four background orders."""
    return (
        ((orders == "Russulales") & genera.isin(RUSSULALES_KEEP))
        | ((orders == "Cantharellales") & genera.isin(CANTHARELLALES_KEEP))
        | ((orders == "Boletales") & ~genera.isin(BOLETALES_DROP))
        | ((orders == "Agaricales") & ~genera.isin(AGARICALES_DROP))
    )


def pixel_of(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global z11 pixel (x, y) in Web Mercator."""
    side = TILE * 2**ZOOM
    sin_lat = np.sin(np.radians(np.asarray(lat, dtype=float)))
    x = (np.asarray(lon, dtype=float) / 360.0 + 0.5) * side
    y = (0.5 - np.arctanh(sin_lat) / (2 * np.pi)) * side
    return np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)


def near_forest(lon: np.ndarray, lat: np.ndarray, read_alpha: ReadAlpha, reach: int = DOMAIN_REACH_PX) -> np.ndarray:
    """True where the forest mask has a pixel within `reach` pixels in x and in y, across tile borders."""
    px, py = pixel_of(lon, lat)
    steps = np.arange(-reach, reach + 1)
    dx, dy = (g.ravel() for g in np.meshgrid(steps, steps))
    xs, ys = (px[:, None] + dx).ravel(), (py[:, None] + dy).ravel()
    record = np.repeat(np.arange(len(px)), len(dx))

    found = np.zeros(len(px), dtype=bool)
    pixels = pd.DataFrame({"x": xs, "y": ys, "record": record})
    for (tx, ty), group in pixels.groupby([xs // TILE, ys // TILE]):
        alpha = read_alpha(int(tx), int(ty))
        if alpha is not None:
            hit = alpha[group["y"].to_numpy() % TILE, group["x"].to_numpy() % TILE] > 0
            found[group["record"].to_numpy()[hit]] = True
    return found


def published_forest(lon: np.ndarray, lat: np.ndarray, path: Path = SITE_META) -> np.ndarray:
    """`near_forest` against the published map."""
    with path.open("rb") as f:
        reader = Reader(MmapSource(f))

        def read_alpha(tx: int, ty: int) -> np.ndarray | None:
            data = reader.get(ZOOM, tx, ty)
            return None if data is None else np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))[..., 3]

        return near_forest(lon, lat, read_alpha)


def cap_observers(df: pd.DataFrame, max_per_year: int) -> pd.DataFrame:
    """The same random cap as in `_normalize_records`."""
    kept = df.sample(frac=1.0, random_state=42).groupby(["recorded_by", "year"]).head(max_per_year)
    return kept.sort_values("obs_id", key=lambda s: s.astype("int64")).reset_index(drop=True)


InDomain = Callable[[np.ndarray, np.ndarray], np.ndarray]


def clean_background(raw: pd.DataFrame, in_domain: InDomain) -> tuple[pd.DataFrame, dict[str, int]]:
    """The six cleaning steps in their locked order, and the rows left after each."""
    steps = {"census": len(raw)}

    def keep(df: pd.DataFrame, step: str) -> pd.DataFrame:
        steps[step] = len(df)
        return df

    df = keep(normalize(raw, "background", BG_MAX_UNCERTAINTY_M, None), "normalized")
    df = keep(df[rank_mask(df["taxonRank"], df["full_name"])], "rank")
    df = keep(drop_target_species(df), "not_target")
    df = keep(df[taxonomic_mask(df["order_name"], df["genus"])], "taxonomy")
    df = keep(df[in_domain(df["lon"].to_numpy(), df["lat"].to_numpy())], "domain")
    df = keep(cap_observers(df, BG_MAX_PER_OBSERVER_YEAR), "observer_cap")
    return df, steps


def clean_targets(raw: pd.DataFrame, slug: str, in_domain: InDomain) -> tuple[pd.DataFrame, dict[str, int]]:
    """v2's rules, observer cap included, then the same rank and domain filters as the background."""
    df = normalize(raw, slug, TARGET_MAX_UNCERTAINTY_M, TARGET_MAX_PER_OBSERVER_YEAR)
    steps = {"fetched": len(raw), "normalized": len(df)}
    df = df[rank_mask(df["taxonRank"], df["full_name"])]
    steps["rank"] = len(df)
    df = df[in_domain(df["lon"].to_numpy(), df["lat"].to_numpy())]
    steps["domain"] = len(df)
    return df.reset_index(drop=True), steps


# --- Draw ---------------------------------------------------------------------------------------


def draw_background(eligible: pd.DataFrame, years: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A simple random sample per (year, month, order), and a table of what was drawn from what."""
    drawn, strata = [], []
    for year in years:
        for month in BG_MONTHS:
            for order, order_key in TERRESTRIAL_BG_ORDERS.items():
                of_stratum = (eligible["year"] == year) & (eligible["month"] == month) & (eligible["order_name"] == order)
                pool = eligible[of_stratum].drop_duplicates("obs_id")
                pool = pool.sort_values("obs_id", key=lambda s: s.astype("int64"))
                n_south = int((pool["sector"] == "south").sum())
                phi = min(1.0, bg_month_cap(month) / n_south) if n_south else 1.0
                rng = np.random.default_rng([DRAW_SEED, year, month, order_key])
                pick = pool.iloc[np.sort(rng.choice(len(pool), size=round(phi * len(pool)), replace=False))]
                drawn.append(pick.assign(inclusion_prob=phi))
                strata.append({
                    "year": year, "month": month, "order": order, "phi": phi,
                    "eligible_south": n_south, "eligible_north": len(pool) - n_south,
                    "drawn_south": int((pick["sector"] == "south").sum()),
                    "drawn_north": int((pick["sector"] == "north").sum()),
                })
    return pd.concat(drawn, ignore_index=True), pd.DataFrame(strata)


# --- Audit --------------------------------------------------------------------------------------


def first_week_shares(eligible: pd.DataFrame, drawn: pd.DataFrame) -> dict[str, dict]:
    """Share of records from day 1-7 per month, in the eligible census and in the sample.

    `census_phi_weighted` is what the draw aims at: strata are not drawn at equal rates.
    """
    phi = drawn.groupby(["year", "month", "order_name"])["inclusion_prob"].first().rename("phi")
    eligible = eligible.join(phi, on=["year", "month", "order_name"])
    out = {}
    for month in BG_MONTHS:
        pool, pick = eligible[eligible["month"] == month], drawn[drawn["month"] == month]
        early = pool["event_date"].str[8:].astype(int) <= 7
        census, sample = float(early.mean()), float((pick["event_date"].str[8:].astype(int) <= 7).mean())
        weights = pool["phi"].fillna(0.0)
        out[str(month)] = {
            "n_census": len(pool), "n_sample": len(pick), "census": census, "sample": sample,
            "difference": sample - census, "census_phi_weighted": float((early * weights).sum() / weights.sum()),
        }
    return out


def sampling_ratio(strata: pd.DataFrame) -> dict[str, float]:
    """North rate over south rate.

    `crude` pools all strata, so it also moves when the north has more of its records in strata with a high phi.
    `realized` compares each sector with its own expected draw, which isolates the sampling design.
    """
    south, north = strata["eligible_south"], strata["eligible_north"]
    rate = {s: strata[f"drawn_{s}"].sum() / strata[f"eligible_{s}"].sum() for s in ("south", "north")}
    versus_expected = {
        "south": strata["drawn_south"].sum() / (strata["phi"] * south).sum(),
        "north": strata["drawn_north"].sum() / (strata["phi"] * north).sum(),
    }
    return {
        "realized": float(versus_expected["north"] / versus_expected["south"]),
        "crude": float(rate["north"] / rate["south"]),
        "rate_south": float(rate["south"]), "rate_north": float(rate["north"]),
    }


def _reuse(table: pd.DataFrame, v2_name: str) -> dict[str, float]:
    """How many rows of a v3 table v2 has enriched already."""
    out: dict[str, float] = {}
    same_table, aef = V2_DIR / f"{v2_name}_enriched.parquet", V2_DIR / "aef_embeddings_by_obs.npz"
    if same_table.exists():
        known = set(pd.read_parquet(same_table, columns=["obs_id"])["obs_id"])
        out["pct_in_same_v2_table"] = 100.0 * float(table["obs_id"].isin(known).mean())
        out["pct_of_v2_table_kept"] = 100.0 * len(known & set(table["obs_id"])) / len(known)
    if aef.exists():
        with np.load(aef, allow_pickle=False) as cache:
            out["pct_in_embedding_cache"] = 100.0 * float(table["obs_id"].isin(set(cache["obs_id"])).mean())
    return out


# --- Build --------------------------------------------------------------------------------------


def build(census: pd.DataFrame, targets: dict[str, pd.DataFrame], logs: dict[str, dict]) -> dict:
    """Clean, draw, write the four tables and return the audit."""
    # The year of a record is its event date's, as in `_normalize_records`
    census_year = pd.to_numeric(census["eventDate"].str[:4], errors="coerce")
    audit: dict = {
        "created_at": datetime.now(UTC).isoformat(),
        "background": {}, "targets": {},
        "query_counts": logs,
    }
    periods = {
        "2017_2025": (DEV_YEARS, "terrestrial_bg_2017_2025", "terrestrial_bg_2017_2025"),
        "2026": ((PROSPECTIVE_YEAR,), "bg_2026", "bg_2026_FROZEN"),
    }
    for period, (years, name, v2_name) in periods.items():
        eligible, steps = clean_background(census[census_year.isin(years)], published_forest)
        eligible = eligible[eligible["month"].isin(BG_MONTHS)]
        drawn, strata = draw_background(eligible, years)
        _write_parquet(drawn[list(TABLE_COLUMNS)], OUT_DIR / f"{name}_raw.parquet")
        audit["background"][period] = {
            "attrition": {**steps, "drawn": len(drawn)},
            "first_week": first_week_shares(eligible, drawn),
            "north_south_ratio": sampling_ratio(strata),
            "rows_per_order": drawn["order_name"].value_counts().to_dict(),
            "rows_per_year": {str(y): int(n) for y, n in drawn["year"].value_counts().sort_index().items()},
            "basis_of_record": drawn["basisOfRecord"].value_counts().to_dict(),
            "v2_reuse": _reuse(drawn, v2_name),
            "strata": strata.to_dict("records"),
        }

    target_periods = {
        "2017_2025": (DEV_YEARS, "targets_2017_2025", "targets_2017_2025"),
        "2026": ((PROSPECTIVE_YEAR,), "prospective_2026", "prospective_2026_FROZEN"),
    }
    for period, (years, name, v2_name) in target_periods.items():
        frames, per_species = [], {}
        for slug, raw in targets.items():
            of_period = pd.to_numeric(raw["eventDate"].str[:4], errors="coerce").isin(years)
            df, per_species[slug] = clean_targets(raw[of_period], slug, published_forest)
            frames.append(df)
        table = pd.concat(frames, ignore_index=True)
        _write_parquet(table[list(TABLE_COLUMNS)], OUT_DIR / f"{name}_raw.parquet")
        audit["targets"][period] = {
            "attrition": pd.DataFrame(per_species).sum(axis=1).astype(int).to_dict(),
            "attrition_per_species": per_species,
            "basis_of_record": table["basisOfRecord"].value_counts().to_dict(),
            "v2_reuse": _reuse(table, v2_name),
        }
    _write_json(audit, OUT_DIR / "gbif_v3_audit.json")
    return audit


def fetch_national_gbif_v3(offline: bool = False) -> dict:
    """Fetch whatever is missing, one request at a time, then build the v3 tables."""
    if offline:
        (census, logs), (targets, target_logs) = fetch_census(None), fetch_targets(None)
    else:
        with httpx.Client(timeout=60.0, limits=httpx.Limits(max_connections=1)) as client:
            def fetch_page(params: dict) -> dict:
                for attempt in range(5):
                    try:
                        return _get_page(client, params)
                    except httpx.TransportError as error:  # `_get_page` retries on HTTP status only
                        print(f"[gbif_v3] {error!r}, trying again", flush=True)
                        time.sleep(5.0 * (attempt + 1))
                return _get_page(client, params)

            targets, target_logs = fetch_targets(fetch_page)
            census, logs = fetch_census(fetch_page)
    return build(census, targets, {**logs, **target_logs})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use cached queries only")
    audit = fetch_national_gbif_v3(offline=parser.parse_args().offline)
    for kind in ("background", "targets"):
        for period, part in audit[kind].items():
            print(f"[gbif_v3] {kind} {period}: {part['attrition']}")


if __name__ == "__main__":
    main()
