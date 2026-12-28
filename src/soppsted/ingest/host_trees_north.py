"""Host-tree points for the northern sector + the downy birch missing from the southern pull.

The first host-tree pull used GBIF key 5331886 for downy birch, which is Betula liaotungensis, so
Norway's dominant birch (B. pubescens, 9118014) was never sampled. These points live in their own
file; the cached southern trees and their AlphaEarth embeddings stay untouched.
"""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd

from soppsted.config import HOST_TREE_GROUPS, RAW_DIR
from soppsted.ingest.alphaearth import sample_alphaearth_points
from soppsted.ingest.gbif_v2 import (
    NORTH_PARAMS,
    SOUTH_PARAMS,
    _count_by_year,
    _get_page,
    _normalize_records,
)

TREES_EXTRA_PATH = RAW_DIR / "gbif_v2" / "host_trees_north.parquet"
EMB_EXTRA_PATH = RAW_DIR / "alphaearth" / "host_trees_north_embeddings.npy"
BETULA_PUBESCENS = 9118014
TREE_YEARS = range(2018, 2026)
MAX_PER_CLASS = 300


def _random_records(client: httpx.Client, params: dict, rng: np.random.Generator, per_year: int = 300) -> list[dict]:
    """One page at a random offset per year, so a single survey cannot fill the whole class."""
    raw: list[dict] = []
    for yr, n in _count_by_year(client, params, TREE_YEARS).items():
        if n:
            offset = int(rng.integers(0, max(n - per_year, 0) + 1))
            raw += _get_page(client, {**params, "year": str(yr), "limit": per_year, "offset": offset})["results"]
    return raw


def fetch_extra_host_trees(force: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (trees, 64-d embeddings), downloading each only once."""
    if not TREES_EXTRA_PATH.exists() or force:
        rng = np.random.default_rng(42)
        jobs = [
            (slug, key, NORTH_PARAMS)
            for slug in ("bjork", "gran", "furu", "hassel")  # oak and beech do not grow wild in the north
            for key in HOST_TREE_GROUPS[slug][1]
        ] + [("bjork", BETULA_PUBESCENS, SOUTH_PARAMS)]
        frames = []
        with httpx.Client(timeout=30.0) as client:
            for slug, key, sector in jobs:
                params = {**sector, "taxonKey": key, "coordinateUncertaintyInMeters": "0,50"}
                df = _normalize_records(
                    _random_records(client, params, rng), slug, max_uncertainty_m=50.0, max_per_observer_year=8
                )
                df = df.sample(n=min(len(df), MAX_PER_CLASS), random_state=42) if len(df) else df
                print(f"[host_trees] {slug} {key} {'north' if sector is NORTH_PARAMS else 'south'}: {len(df)}")
                frames.append(df)
        pd.concat(frames, ignore_index=True).to_parquet(TREES_EXTRA_PATH, index=False)
        EMB_EXTRA_PATH.unlink(missing_ok=True)
    trees = pd.read_parquet(TREES_EXTRA_PATH)
    if not EMB_EXTRA_PATH.exists():
        np.save(EMB_EXTRA_PATH, sample_alphaearth_points(
            trees["lon"].to_numpy(), trees["lat"].to_numpy(), trees["year"].to_numpy()
        ))
    return trees, np.load(EMB_EXTRA_PATH)
