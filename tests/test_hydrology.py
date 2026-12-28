"""The soil-water model, and small rules the rest of the pipeline relies on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from soppsted.config import TARGET_SPECIES
from soppsted.hydrology import astronomic_photoperiod_and_ra, run_soil_bucket_series
from soppsted.ingest.gbif_v2 import drop_target_species
from soppsted.ingest.weather_national import snap_utm_1km
from soppsted.national_tiles import pack_habitat_groups


def test_soil_bucket_physics() -> None:
    # 60 days: 20 days dry warm summer, then 10 days heavy rain, then 30 days freezing snow
    rr = np.array([0.0] * 20 + [12.0] * 10 + [5.0] * 30, dtype=np.float32)
    tm = np.array([20.0] * 20 + [14.0] * 10 + [-4.0] * 30, dtype=np.float32)
    _, _, ra = astronomic_photoperiod_and_ra(np.full(60, 58.76), np.arange(180, 240))
    res = run_soil_bucket_series(rr, tm, ra)

    # Humus must dry substantially during 20-day warm drought, recharge on rain, and accumulate snow on freeze
    assert res["humus_pct"][19] < 35.0, f"Expected dry humus after 20d drought, got {res['humus_pct'][19]}"
    assert res["humus_pct"][29] > 90.0, f"Expected saturated humus after 120mm rain, got {res['humus_pct'][29]}"
    assert res["snow_swe"][-1] > 100.0, f"Expected snowpack under -4C, got {res['snow_swe'][-1]}"

    # Latitude photoperiod check: Tromsø (69.6N) has longer June days than Søndeled (58.8N)
    dl_sond, _, _ = astronomic_photoperiod_and_ra(np.array([58.76]), np.array([172]))
    dl_trom, _, _ = astronomic_photoperiod_and_ra(np.array([69.65]), np.array([172]))
    assert dl_trom[0] > dl_sond[0] + 4.0


def test_habitat_groups_pack_any_species_count() -> None:
    for n, n_groups in ((1, 1), (4, 1), (5, 2), (8, 2), (16, 4), (17, 5)):
        grids = [np.full((2, 3), i + 1, dtype=np.uint8) for i in range(n)]
        groups = pack_habitat_groups(grids)
        assert len(groups) == n_groups and all(g.shape == (2, 3, 4) for g in groups)
        flat = np.concatenate([g[0, 0] for g in groups])
        assert flat.tolist() == [*range(1, n + 1), *[0] * (n_groups * 4 - n)]


def test_target_finds_never_count_as_background() -> None:
    keys = [TARGET_SPECIES[0].gbif_taxon_key, 1, TARGET_SPECIES[-1].gbif_taxon_key, 2]
    assert drop_target_species(pd.DataFrame({"species_key": keys}))["species_key"].tolist() == [1, 2]


def test_weather_is_asked_for_by_the_kilometre() -> None:
    assert snap_utm_1km(157521.4, 6528601.9) == (158000, 6529000)
