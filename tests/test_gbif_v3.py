"""The v3 census: paging, filter rules, forest domain and pooled draw, and the invariants of the generated tables.

Tests of generated data are skipped until `python -m soppsted.ingest.gbif_v3` has run.
"""

from __future__ import annotations

import json

import httpx
import numpy as np
import pandas as pd
import pytest

from soppsted.config import TARGET_SPECIES, TERRESTRIAL_BG_ORDERS
from soppsted.ingest import gbif_v3 as v3
from soppsted.ingest.gbif_v2 import BG_MONTHS, bg_month_cap

BACKGROUNDS = {"2017_2025": "terrestrial_bg_2017_2025", "2026": "bg_2026"}
TARGETS = {"2017_2025": "targets_2017_2025", "2026": "prospective_2026"}
AUDIT = v3.OUT_DIR / "gbif_v3_audit.json"

needs_output = pytest.mark.skipif(not AUDIT.exists(), reason="the v3 census has not been built")
needs_map = pytest.mark.skipif(not v3.SITE_META.exists(), reason="the published map is not on disk")


def gbif_record(key: int, **changes: object) -> dict:
    return {
        "key": key, "speciesKey": 1, "scientificName": "Russula emetica (Schaeff.) Pers.", "species": "Russula emetica",
        "genus": "Russula", "family": "Russulaceae", "order": "Russulales", "taxonRank": "SPECIES",
        "eventDate": "2022-09-02", "decimalLatitude": 59.5 + key * 0.01, "decimalLongitude": 11.4,
        "coordinateUncertaintyInMeters": 10.0, "recordedBy": f"observer {key}", "basisOfRecord": "HUMAN_OBSERVATION",
        "datasetKey": "d", **changes,
    }


def eligible_rows(n_south: int, n_north: int, month: int = 9, order: str = "Russulales", start: int = 0) -> pd.DataFrame:
    n = n_south + n_north
    return pd.DataFrame({
        "obs_id": [str(start + i) for i in range(n)], "year": 2022, "month": month, "order_name": order,
        "event_date": [f"2022-{month:02d}-{i % 30 + 1:02d}" for i in range(n)],
        "sector": ["south"] * n_south + ["north"] * n_north,
    })


# --- Fetching -----------------------------------------------------------------------------------


def test_repeated_parameters_reach_gbif() -> None:
    for sector in v3.SECTORS.values():
        url = httpx.Request("GET", "https://example.org", params=sector).url
        assert url.params.get_list("basisOfRecord") == ["HUMAN_OBSERVATION", "PRESERVED_SPECIMEN"]
        assert url.params["occurrenceStatus"] == "PRESENT"
        assert url.params["country"] == "NO"


def fake_gbif(records: list[dict], count: int | None = None):
    def fetch_page(params: dict) -> dict:
        end = params["offset"] + params["limit"]
        return {"results": records[params["offset"]:end], "count": count or len(records), "endOfRecords": end >= len(records)}

    return fetch_page


def test_fetch_all_pages_to_the_end() -> None:
    df, log = v3.fetch_all(fake_gbif([gbif_record(k) for k in range(700)]), {}, "x", delay_s=0)
    assert len(df) == 700 and df["key"].is_monotonic_increasing
    assert log["attempts"] == 1 and log["reported"] == 700


def test_fetch_all_starts_over_when_paging_drifts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v3.time, "sleep", lambda _: None)
    good = [gbif_record(k) for k in range(400)]
    drifted = good[:300] + good[:100]  # the last page repeats the first
    calls = iter([drifted, drifted, good, good])
    df, log = v3.fetch_all(lambda p: fake_gbif(next(calls))(p), {}, "x", delay_s=0)
    assert len(df) == 400 and log["attempts"] == 2
    assert log["log"][0]["unique"] == 300

    with pytest.raises(RuntimeError, match="paging never came within"):
        v3.fetch_all(fake_gbif(drifted), {}, "x", delay_s=0)


def test_count_tolerance_is_half_a_percent() -> None:
    assert v3.count_deviation(995, 1000) <= v3.COUNT_TOLERANCE < v3.count_deviation(994, 1000)
    assert v3.count_deviation(0, 0) == 0


def test_cached_query_is_not_fetched_again(tmp_path) -> None:
    path = tmp_path / "strata" / "a.parquet"
    first, _ = v3._cached_query(fake_gbif([gbif_record(1), gbif_record(2)]), {}, path, "a")
    second, log = v3._cached_query(None, {}, path, "a")
    pd.testing.assert_frame_equal(first, second)
    assert log["unique"] == 2
    with pytest.raises(FileNotFoundError):
        v3._cached_query(None, {}, tmp_path / "b.parquet", "b")


# --- Filters ------------------------------------------------------------------------------------


def test_normalize_matches_v2_and_survives_missing_values() -> None:
    records = [
        gbif_record(1), gbif_record(2, coordinateUncertaintyInMeters=None, recordedBy=None, speciesKey=None),
        gbif_record(3, coordinateUncertaintyInMeters=500.0), gbif_record(4, eventDate="2022-09"),
    ]
    raw = v3.records_to_frame(records).assign(sector="south")
    ours = v3.normalize(raw, "background", 200.0, None)
    v2 = v3._normalize_records(records, "background", 200.0, None).sort_values("obs_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(ours[list(v3.TABLE_COLUMNS)], v2[list(v3.TABLE_COLUMNS)], check_dtype=False)
    assert ours["obs_id"].tolist() == ["1", "2"]
    assert ours.loc[1, "recorded_by"] == "unknown" and ours.loc[1, "coord_uncertainty_m"] == 100.0


def test_rank_filter_drops_genera_and_unite_pseudo_taxa() -> None:
    ranks = pd.Series(["SPECIES", "SUBSPECIES", "VARIETY", "FORM", "GENUS", "UNRANKED", None, "SPECIES", "SPECIES"])
    names = pd.Series(["Russula emetica"] * 7 + ["SH1234567.08FU", "Shiitake SH1"])
    assert v3.rank_mask(ranks, names).tolist() == [True] * 4 + [False] * 4 + [True]


@pytest.mark.parametrize(
    ("order", "genus", "kept"),
    [
        ("Russulales", "Russula", True), ("Russulales", "Stereum", False), ("Russulales", None, False),
        ("Cantharellales", "Clavulina", True), ("Cantharellales", "Sistotrema", False),
        ("Boletales", "Suillus", True), ("Boletales", "Serpula", False),
        ("Agaricales", "Cortinarius", True), ("Agaricales", "Hygrocybe", True), ("Agaricales", "Mycena", False),
        ("Agaricales", "Coprinellus", False), ("Polyporales", "Fomitopsis", False),
    ],
)
def test_taxonomic_filter(order: str, genus: str | None, kept: bool) -> None:
    assert bool(v3.taxonomic_mask(pd.Series([order]), pd.Series([genus])).iloc[0]) is kept


def lonlat_of_pixel(px: int, py: int) -> tuple[float, float]:
    """The centre of a global z11 pixel."""
    side = v3.TILE * 2**v3.ZOOM
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (py + 0.5) / side))))
    return (px + 0.5) / side * 360 - 180, float(lat)


def test_domain_filter_reaches_two_pixels_across_tile_borders() -> None:
    # The only forest pixel is the top left one of tile (1084, 594), so its neighbours are in three other tiles
    forest = np.zeros((256, 256), dtype=np.uint8)
    forest[0, 0] = 128  # clear-cuts are forest too
    x0, y0 = 1084 * 256, 594 * 256
    offsets = [(0, 0), (-2, 0), (0, -2), (-2, -2), (2, 2), (-3, 0), (0, -3), (3, 0), (0, 3), (-3, -3)]
    lon, lat = np.array([lonlat_of_pixel(x0 + dx, y0 + dy) for dx, dy in offsets]).T
    px, py = v3.pixel_of(lon, lat)
    assert list(zip(px - x0, py - y0)) == offsets
    found = v3.near_forest(lon, lat, lambda tx, ty: forest if (tx, ty) == (1084, 594) else None)
    assert found.tolist() == [True] * 5 + [False] * 5


@needs_map
def test_domain_filter_on_the_published_map() -> None:
    nordmarka, skagerrak = (10.65, 60.05), (9.5, 58.2)
    lon, lat = np.array([nordmarka, skagerrak]).T
    assert v3.published_forest(lon, lat).tolist() == [True, False]


def test_background_is_cleaned_in_the_locked_order() -> None:
    target = TARGET_SPECIES[0]
    raw = v3.records_to_frame([
        *[gbif_record(k, recordedBy="eager", decimalLatitude=59 + k * 0.01) for k in range(1, 31)],
        gbif_record(40, coordinateUncertaintyInMeters=201.0), gbif_record(41, taxonRank="GENUS"),
        gbif_record(42, scientificName="SH1234567.08FU"), gbif_record(43, speciesKey=target.gbif_taxon_key),
        gbif_record(44, genus="Stereum"), gbif_record(45, decimalLatitude=70.0),
    ]).assign(sector="south")
    df, steps = v3.clean_background(raw, lambda lon, lat: lat < 69)
    assert list(steps) == ["census", "normalized", "rank", "not_target", "taxonomy", "domain", "observer_cap"]
    assert list(steps.values()) == [36, 35, 33, 32, 31, 30, 25]
    assert len(df) == 25


# --- Draw ---------------------------------------------------------------------------------------


def test_draw_is_deterministic_and_ignores_input_order() -> None:
    pool = eligible_rows(500, 80)
    a, _ = v3.draw_background(pool, [2022])
    b, _ = v3.draw_background(pool.sample(frac=1.0, random_state=1), [2022])
    assert a["obs_id"].tolist() == b["obs_id"].tolist()
    assert a["obs_id"].is_unique and len(a) == round(120 / 500 * 580)

    rng = np.random.default_rng([20270101, 2022, 9, TERRESTRIAL_BG_ORDERS["Russulales"]])
    assert a["obs_id"].astype(int).tolist() == sorted(rng.choice(580, size=round(120 / 500 * 580), replace=False))


def test_draw_handles_small_and_empty_southern_strata() -> None:
    pool = pd.concat([
        eligible_rows(20, 5, month=6), eligible_rows(0, 7, month=7, start=1000), eligible_rows(120, 0, start=2000),
    ])
    drawn, strata = v3.draw_background(pool, [2022])
    assert len(drawn) == len(pool)  # nothing exceeds its cap, so phi is 1
    assert (strata["phi"] == 1.0).all() and len(strata) == len(BG_MONTHS) * len(TERRESTRIAL_BG_ORDERS)


def test_north_and_south_are_drawn_at_the_same_rate() -> None:
    pools = [
        eligible_rows(3000, 900, month=m, order=o, start=10_000 * i)
        for i, (m, o) in enumerate((m, o) for m in BG_MONTHS for o in TERRESTRIAL_BG_ORDERS)
    ]
    _, strata = v3.draw_background(pd.concat(pools), [2022])
    ratio = v3.sampling_ratio(strata)
    assert ratio["realized"] == pytest.approx(1.0, abs=0.1)
    assert ratio["crude"] == pytest.approx(1.0, abs=0.1)


def test_sampling_ratio_separates_design_from_composition() -> None:
    # Both strata are drawn at exactly phi in both sectors, but the north is mostly in the one with phi = 1
    strata = pd.DataFrame({
        "phi": [1.0, 0.1], "eligible_south": [100, 1000], "eligible_north": [90, 10],
        "drawn_south": [100, 100], "drawn_north": [90, 1],
    })
    ratio = v3.sampling_ratio(strata)
    assert ratio["realized"] == pytest.approx(1.0)
    assert ratio["crude"] > 4


# --- Generated tables ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def audit() -> dict:
    return json.loads(AUDIT.read_text())


@pytest.fixture(scope="module")
def source_records() -> pd.DataFrame:
    """Everything fetched, by obs_id, for the columns the tables themselves do not carry."""
    files = [*v3.CENSUS_DIR.glob("census_*.parquet"), *(v3.CENSUS_DIR / "targets").glob("*.parquet")]
    columns = ["key", "basisOfRecord", "taxonRank", "scientificName", "genus", "order"]
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files]).drop_duplicates("key")
    return df.set_index(df["key"].astype("int64").astype(str))


def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(v3.OUT_DIR / f"{name}_raw.parquet")


@needs_output
def test_every_stratum_was_fetched_whole(audit: dict) -> None:
    logs = audit["query_counts"]
    strata = [k for k in logs if not k.startswith("targets_")]
    assert len(strata) == 480 and len(logs) - len(strata) == 2 * len(TARGET_SPECIES)
    for name, log in logs.items():
        assert v3.count_deviation(log["unique"], log["reported"]) <= v3.COUNT_TOLERANCE, name


@needs_output
@pytest.mark.parametrize("name", [*BACKGROUNDS.values(), *TARGETS.values()])
def test_tables_have_the_v2_schema_and_only_real_finds(name: str, source_records: pd.DataFrame) -> None:
    df = table(name)
    assert tuple(df.columns) == v3.TABLE_COLUMNS
    assert df["obs_id"].str.fullmatch(r"\d+").all()
    assert not df.duplicated(["obs_id", "species_slug"]).any()
    assert df["year"].isin([2026] if "2026" in name else range(2017, 2026)).all()

    source = source_records.loc[df["obs_id"]]
    assert set(source["basisOfRecord"]) <= {"HUMAN_OBSERVATION", "PRESERVED_SPECIMEN"}
    assert not source["scientificName"].str.match(r"^SH\d").any()
    assert source["taxonRank"].isin(v3.BG_RANKS).all()


@needs_output
@needs_map
@pytest.mark.parametrize("name", [*BACKGROUNDS.values(), *TARGETS.values()])
def test_tables_are_inside_the_forest_domain(name: str) -> None:
    df = table(name)
    assert v3.published_forest(df["lon"].to_numpy(), df["lat"].to_numpy()).all()


@needs_output
@pytest.mark.parametrize("name", BACKGROUNDS.values())
def test_background_has_soil_fungi_but_no_targets(name: str, source_records: pd.DataFrame) -> None:
    df = table(name)
    assert not df["species_key"].isin([sp.gbif_taxon_key for sp in TARGET_SPECIES]).any()
    source = source_records.loc[df["obs_id"]]
    assert v3.taxonomic_mask(source["order"], source["genus"]).all()
    assert df.groupby(["recorded_by", "year"]).size().max() <= v3.BG_MAX_PER_OBSERVER_YEAR


@needs_output
@pytest.mark.parametrize("name", TARGETS.values())
def test_all_targets_are_present(name: str) -> None:
    assert set(table(name)["species_slug"]) == {sp.slug for sp in TARGET_SPECIES}


@needs_output
@pytest.mark.parametrize("period", BACKGROUNDS)
def test_sample_has_the_same_first_week_share_as_the_census(period: str, audit: dict) -> None:
    shares = audit["background"][period]["first_week"]
    assert set(shares) == {str(m) for m in BG_MONTHS}
    assert {m: s["difference"] for m, s in shares.items() if abs(s["difference"]) > 0.03} == {}


@needs_output
@pytest.mark.parametrize("period", BACKGROUNDS)
def test_north_and_south_parity_of_the_draw(period: str, audit: dict) -> None:
    part = audit["background"][period]
    assert 0.9 <= part["north_south_ratio"]["realized"] <= 1.1
    for s in part["strata"]:
        expected = min(1.0, bg_month_cap(s["month"]) / s["eligible_south"]) if s["eligible_south"] else 1.0
        assert s["phi"] == pytest.approx(expected)
        assert s["drawn_south"] + s["drawn_north"] == round(s["phi"] * (s["eligible_south"] + s["eligible_north"]))


@needs_output
@pytest.mark.parametrize("period", BACKGROUNDS)
def test_audit_agrees_with_the_tables(period: str, audit: dict) -> None:
    assert audit["background"][period]["attrition"]["drawn"] == len(table(BACKGROUNDS[period]))
    targets = table(TARGETS[period])
    assert audit["targets"][period]["attrition"]["domain"] == len(targets)
    per_species = {k: v["domain"] for k, v in audit["targets"][period]["attrition_per_species"].items()}
    assert per_species == targets["species_slug"].value_counts().to_dict()
