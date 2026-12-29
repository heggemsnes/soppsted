"""The enriched v3 datasets.

Tests of the built files are skipped until `python -m soppsted.enrich_v3` has run.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soppsted import enrich_v3 as ev
from soppsted.config import OUTPUT_DIR, TARGET_SPECIES
from soppsted.hydrology import NORMAL_REF_YEARS, V3_WEATHER_COLUMNS
from soppsted.ingest.alphaearth import HOST_MODEL_PATH, transform_embeddings_to_features
from soppsted.model_v2 import HABITAT_ALPHAEARTH_HOST_FEATURES, HABITAT_V2_FEATURES, TIMING_V2_FEATURES
from soppsted.timing_v3 import TIMING_SEASON_FEATURES, TIMING_WEATHER_V3_FEATURES, WeatherTable

PUBLISHED_NORMALS = OUTPUT_DIR / "norway" / "weather_cell_normals.json"

needs_output = pytest.mark.skipif(not ev.AUDIT_PATH.exists(), reason="the v3 datasets have not been enriched")
needs_v2 = pytest.mark.skipif(
    not (ev.V2_DIR / "targets_2017_2025_enriched.parquet").exists(), reason="the v2 datasets are not on disk"
)
needs_wrong_tile_list = pytest.mark.skipif(
    not ev.WRONG_TILE_PATH.exists(), reason="the list of wrong tiles is not on disk"
)
needs_published = pytest.mark.skipif(not PUBLISHED_NORMALS.exists(), reason="the published normals are not on disk")


# --- Rules, on made-up rows -----------------------------------------------------------------------


def _points(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "obs_id": [str(100 + i) for i in range(n)],
        "x_utm33": 250_000.0 + 10 * np.arange(n), "y_utm33": 6_650_000.0 + 10 * np.arange(n), "year": 2020,
    })


def test_v2_values_are_reused_only_for_the_same_place_and_year() -> None:
    rows = _points(5)
    v2 = rows.iloc[:4].copy()
    v2.loc[1, "x_utm33"] += 0.01
    v2.loc[2, "year"] = 2021
    v2.loc[3, "y_utm33"] += 0.0005
    assert ev.reusable_from_v2(rows, v2.set_index("obs_id")).tolist() == [True, False, False, True, False]


def _overlapping_tiles() -> pd.DataFrame:
    """Two neighbours whose lon/lat boxes overlap between 10.4 and 10.6 E, in a different order in 2022."""
    west = {"wgs84_west": 9.0, "wgs84_east": 10.6, "utm_west": 380_000.0, "utm_east": 580_000.0}
    east = {"wgs84_west": 10.4, "wgs84_east": 12.0, "utm_west": 580_000.0, "utm_east": 780_000.0}
    order = {2018: [west, east], 2022: [east, west], 2024: [west, east]}
    return pd.DataFrame([
        {"year": year, "crs": "EPSG:32632", "wgs84_south": 59.0, "wgs84_north": 61.0,
         "utm_south": 6_500_000.0, "utm_north": 6_800_000.0, **tile}
        for year, tiles in order.items() for tile in tiles
    ])


def test_a_point_v2_may_have_read_from_a_neighbouring_tile_is_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ev, "_ensure_index", _overlapping_tiles)
    monkeypatch.setattr(ev, "WRONG_TILE_PATH", tmp_path / "listed.parquet")
    # The squares meet at about 10.43 E, so 10.42 is in the western one and 10.5 in the eastern one
    rows = pd.DataFrame({
        "obs_id": list("abcdef"), "lat": 60.0,
        "lon": [10.0, 10.5, 10.5, 10.42, 10.42, 11.0],
        "year": [2018, 2019, 2021, 2017, 2023, 2026],
    })
    assert ev.wrong_tile_in_v2(rows).tolist() == [False, True, False, False, True, False]

    # A listed observation is included whatever the index says
    pd.DataFrame({"obs_id": ["a"]}).to_parquet(ev.WRONG_TILE_PATH)
    assert ev.wrong_tile_in_v2(rows).tolist() == [True, True, False, False, True, False]


def test_only_embeddings_from_the_right_tile_are_copied_from_v2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    ids = ["100", "101", "900", "901", "999"]  # 9xx are not in v3, and 999 is not in v2's datasets either
    old = np.arange(1, 6, dtype=np.float32)[:, None] * np.ones((5, 64), dtype=np.float32)
    np.savez(v2_dir / "aef_embeddings_by_obs.npz", obs_id=np.array(ids), embedding=old)
    before = (v2_dir / "aef_embeddings_by_obs.npz").read_bytes()
    monkeypatch.setattr(ev, "V2_DIR", v2_dir)
    monkeypatch.setattr(ev, "EMBEDDING_STORE", tmp_path / "store.npz")
    monkeypatch.setattr(ev, "AEF_CHECKPOINT", tmp_path / "ckpt.npz")
    monkeypatch.setattr(ev, "_by_embedding_tile", lambda r: np.arange(len(r))[::-1])
    monkeypatch.setattr(ev, "wrong_tile_in_v2", lambda r: r["obs_id"].isin(["101", "901"]).to_numpy())
    monkeypatch.setattr(
        ev, "sample_alphaearth_points", lambda lon, lat, year, max_workers: np.repeat(lon[:, None], 64, axis=1)
    )
    rows = _points(3).assign(lon=[50.0, 51.0, 52.0], lat=60.0, _table=ev.TABLES[0])
    v2 = pd.concat([rows.iloc[:2], rows.iloc[:2].assign(obs_id=["900", "901"], lon=[60.0, 61.0])]).set_index("obs_id")
    out, audit = ev.embeddings_for(rows, np.array([True, True, False]), np.array([False, True, False]), v2)
    assert out[:, 0].tolist() == [1, 51, 52]
    with np.load(ev.EMBEDDING_STORE) as z:
        assert dict(zip(z["obs_id"].tolist(), z["embedding"][:, 0].tolist(), strict=True)) == {
            "100": 1, "101": 51, "900": 3, "901": 61, "999": 5, "102": 52,
        }
    assert audit["all_tables"]["changed"] == 1 and audit["v2_rows_outside_v3"]["changed"] == 1
    assert audit["v2_store_rows_unchecked"] == 1
    assert (v2_dir / "aef_embeddings_by_obs.npz").read_bytes() == before


def test_embedding_changes_are_counted() -> None:
    old = np.array([[1, 0], [1, 0], [np.nan, np.nan], [1, 0]], dtype=np.float32)
    new = np.array([[1, 0], [0, 1], [np.nan, np.nan], [2, 0]], dtype=np.float32)
    out = ev.embedding_changes(old, new)
    assert (out["sampled_again"], out["changed"], out["same_as_v2"], out["missing"]) == (4, 2, 2, 1)
    assert out["cosine_of_changed"]["min"] == 0.0 and out["cosine_of_changed"]["max"] == 1.0
    assert ev.embedding_changes(old[:0], new[:0])["cosine_of_changed"] is None


@pytest.mark.parametrize("name", ["ckpt.npz", "ckpt.npy"])
def test_sampling_continues_after_a_failure(tmp_path: Path, name: str) -> None:
    rows, path = _points(7), tmp_path / name
    asked: list[str] = []

    def sample(part: pd.DataFrame) -> np.ndarray:
        if len(asked) == 4:
            raise OSError("network down")
        asked.extend(part["obs_id"])
        return np.column_stack([part["x_utm33"], np.full(len(part), np.nan)])

    with pytest.raises(OSError):
        ev.sample_with_checkpoint(rows, path, 2, sample, batch=2)
    first = list(asked)
    asked.append("resumed")
    out = ev.sample_with_checkpoint(rows, path, 2, sample, batch=2)
    assert first == ["100", "101", "102", "103"] and asked[5:] == ["104", "105", "106"]
    assert np.array_equal(out[:, 0], rows["x_utm33"].to_numpy(np.float32)) and np.isnan(out[:, 1]).all()

    # Everything is known now, in any order. A point that has moved is a new point
    count = len(asked)
    back = ev.sample_with_checkpoint(rows.iloc[::-1], path, 2, sample, batch=2)
    assert np.array_equal(back, out[::-1], equal_nan=True) and len(asked) == count
    moved = rows.assign(x_utm33=rows["x_utm33"].where(rows.index != 2, 0.0))
    assert ev.sample_with_checkpoint(moved, path, 2, sample, batch=2)[2, 0] == 0.0
    assert asked[count:] == ["102"]


def test_only_points_at_sea_or_outside_the_rasters_are_dropped() -> None:
    rows = pd.DataFrame({
        "aef_pc1": [0.1, np.nan, np.nan, 0.1, 0.1, 0.1],
        "dtm_elev": [50.0, 50.0, 0.0, 0.0, np.nan, 50.0],
        "humus_14d": [60.0, 60.0, 60.0, 60.0, 60.0, np.nan],
    })
    assert ev.inside_coverage(rows).tolist() == [True, True, False, True, False, False]


def test_a_clearcut_after_the_find_is_not_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    soil = ["ngu_kalk", "soil_group", "soil_thin_rock", "soil_moraine", "soil_sand_gravel", "soil_marine_clay",
            "soil_peat_bog", "soil_infiltration"]
    terrain = [c for c in ev.SPATIAL_COLUMNS if c.startswith(("dtm_", "naturskog_"))]
    monkeypatch.setattr(ev, "sample_geology_and_losmasser_points", lambda x, y: pd.DataFrame(1.0, range(len(x)), soil))
    monkeypatch.setattr(
        ev, "sample_national_dtm_and_naturskog",
        lambda x, y: pd.DataFrame(1.0, range(len(x)), terrain).assign(naturskog_hogst_year=[2015, 2020, 2021, np.nan]),
    )
    out = ev.derive_spatial_columns(_points(4), np.array([0.0, 99.0, np.nan, 400.0]))
    assert out["had_clearcut_before_obs"].tolist() == [1, 1, 0, 0]
    assert out["years_since_clearcut"].tolist() == [5, 0, 80, 80]
    assert out["log1p_dtw"].iloc[1] == pytest.approx(np.log(100.0)) and out["log1p_dtw"].isna().tolist() == [False, False, True, False]
    assert out["moisture_class"].tolist() == [3, 2, 0, 0]  # a missing DTW counts as 250 cm


def test_feature_list_is_the_blueprint() -> None:
    assert len(ev.HABITAT_V3_FEATURES) == len(set(ev.HABITAT_V3_FEATURES)) == 52
    assert not {"host_gran", "host_furu", "host_barskog"} & set(ev.HABITAT_V3_FEATURES)
    assert len(TIMING_WEATHER_V3_FEATURES) == 28


# --- The built files ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def audit() -> dict:
    return json.loads(ev.AUDIT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return {t: pd.read_parquet(ev.V3_DIR / f"{t}_enriched.parquet") for t in ev.TABLES}


@pytest.fixture(scope="module")
def weather() -> pd.DataFrame:
    return pd.read_parquet(ev.WEATHER_PATH, columns=["cell_id", "date", "cell_gdd_normal", "cell_annual_rr_normal",
                                                     *[c for c in ev.TIMING_WEATHER_TABLE_COLUMNS]])


@pytest.fixture(scope="module")
def normals() -> dict:
    with ev.NORMALS_PATH.open("rb") as f:
        return pickle.load(f)


@needs_output
def test_tables_have_every_raw_row_except_the_dropped_ones(tables: dict[str, pd.DataFrame], audit: dict) -> None:
    for t, d in tables.items():
        raw = pd.read_parquet(ev.V3_DIR / f"{t}_raw.parquet")
        kept = raw[~raw["obs_id"].isin(audit["tables"][t]["dropped_outside_coverage"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(d[raw.columns], kept)
        assert ev.inside_coverage(d).all()


@needs_output
def test_tables_have_the_columns_of_every_arm(tables: dict[str, pd.DataFrame]) -> None:
    columns = {*ev.HABITAT_V3_FEATURES, *HABITAT_V2_FEATURES, *TIMING_V2_FEATURES, *TIMING_SEASON_FEATURES,
               *TIMING_WEATHER_V3_FEATURES, *V3_WEATHER_COLUMNS, *ev.SR16_FLAG_COLUMNS, "cell_id", "wx_alt"}
    first = list(tables["targets_2017_2025"].columns)
    for d in tables.values():
        assert columns - {"species_idx"} <= set(d.columns)  # `prepare_finds` adds the species number
        assert list(d.columns) == first and not any(c.startswith("_") for c in first)
    slugs = {s.slug for s in TARGET_SPECIES}
    assert set(tables["targets_2017_2025"]["species_slug"]) == slugs


@needs_output
def test_timing_columns_have_no_gaps(tables: dict[str, pd.DataFrame], weather: pd.DataFrame) -> None:
    columns = [*ev.TIMING_WEATHER_TABLE_COLUMNS, "moisture_class"]
    for d in tables.values():
        assert np.isfinite(d[columns].to_numpy(dtype=np.float64)).all()
    assert weather["cell_id"].nunique() == ev.N_WEATHER_CELLS
    assert not any(ev.season_nan_counts(weather).values())
    WeatherTable.from_frame(weather, ["humus_14d"])  # raises if a cell lacks a day


@needs_output
def test_weather_in_the_tables_is_that_of_the_cell_and_day(tables: dict[str, pd.DataFrame], weather: pd.DataFrame) -> None:
    lookup = weather.set_index(["cell_id", "date"])
    for d in tables.values():
        rows = d.sample(min(300, len(d)), random_state=0)
        days = pd.MultiIndex.from_arrays([rows["cell_id"], pd.to_datetime(rows["event_date"])])
        for c in ev.TIMING_WEATHER_TABLE_COLUMNS:
            assert np.array_equal(lookup[c].loc[days].to_numpy(), rows[c].to_numpy()), c
        lapse = rows["tm_14d"] - 0.0065 * (rows["dtm_elev"] - rows["wx_alt"])
        assert np.allclose(rows["tm_lapse_14d"], lapse, atol=1e-4)


@needs_output
def test_sr16_is_complete_where_it_is_not_flagged(tables: dict[str, pd.DataFrame], audit: dict) -> None:
    for t, d in tables.items():
        flags = d[list(ev.SR16_FLAG_COLUMNS)]
        assert (flags.dtypes == bool).all()
        assert (d["sr16_dropped"] == (d["sr16_no_forest_336m"] | d["sr16_harvest_masked_336m"])).all()
        assert not d.loc[~d["sr16_dropped"], ev.HABITAT_SR16_FEATURES].isna().any(axis=None)
        assert d["sr16_dropped"].mean() < 0.05
        assert audit["tables"][t]["sr16"]["overall"]["sr16_dropped"] == d["sr16_dropped"].sum()


@needs_output
@needs_v2
def test_v2_sidecars_have_one_row_per_v2_row() -> None:
    for table, name in ev.V2_SR16_SIDECARS.items():
        sidecar = pd.read_parquet(ev.V3_DIR / f"{name}.parquet")
        v2 = pd.read_parquet(ev.V2_DIR / f"{table}_enriched.parquet", columns=["obs_id", "year"])
        pd.testing.assert_frame_equal(sidecar[["obs_id", "year"]], v2)
        assert set(sidecar.columns) == {"obs_id", "year", *ev.HABITAT_SR16_FEATURES, *ev.SR16_FLAG_COLUMNS}
        assert not sidecar.loc[~sidecar["sr16_dropped"], ev.HABITAT_SR16_FEATURES].isna().any(axis=None)


@needs_output
@needs_v2
def test_reused_rows_are_identical_to_v2(tables: dict[str, pd.DataFrame], audit: dict) -> None:
    v2, n, n_embedding = ev.load_v2_rows(), 0, 0
    for t, d in tables.items():
        reused = d[ev.reusable_from_v2(d, v2)]
        old = v2.loc[reused["obs_id"]]
        assert not any(ev.max_abs_diff(reused, old, list(ev.SPATIAL_COLUMNS)).values()), t
        assert np.array_equal(reused["cell_id"], old["cell_id"])
        right = ~ev.wrong_tile_in_v2(reused)
        assert max(ev.max_abs_diff(reused[right], old[right], HABITAT_ALPHAEARTH_HOST_FEATURES).values()) < 1e-5
        n, n_embedding = n + len(reused), n_embedding + int(right.sum())
    assert n == audit["reused_vs_v2"]["n_rows"] and n > 25_000
    assert n_embedding == audit["reused_vs_v2"]["n_rows_with_v2_embedding"] and n_embedding > 24_000


def _embeddings(path: Path, obs_ids: pd.Series) -> np.ndarray:
    with np.load(path) as z:
        position = pd.Index(z["obs_id"]).get_indexer(obs_ids)
        assert (position >= 0).all()
        return z["embedding"][position]


@needs_output
@needs_v2
@needs_wrong_tile_list
def test_rows_from_a_wrong_tile_were_sampled_again(
    tables: dict[str, pd.DataFrame], audit: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    listed = pd.read_parquet(ev.WRONG_TILE_PATH)
    assert len(listed) == listed["obs_id"].nunique() == 662
    checkpoint = ev._load_array(ev.AEF_CHECKPOINT)
    sampled = pd.Series(range(len(checkpoint)), index=checkpoint["obs_id"])
    with HOST_MODEL_PATH.open("rb") as f:
        bundle = pickle.load(f)
    v2 = ev.load_v2_rows()
    monkeypatch.setattr(ev, "WRONG_TILE_PATH", tmp_path / "no_list")  # the rule must find them without the list
    for t, d in tables.items():
        rows = d[d["obs_id"].isin(listed.loc[listed["table"] == t, "obs_id"])]
        assert len(rows) == (listed["table"] == t).sum() == audit["v2_wrong_tile_resampled"]["by_table"][t]["changed"]
        assert ev.wrong_tile_in_v2(rows).all()

        new, old = (_embeddings(p, rows["obs_id"]) for p in (ev.EMBEDDING_STORE, ev.V2_DIR / "aef_embeddings_by_obs.npz"))
        assert np.array_equal(new, checkpoint["value"][sampled[rows["obs_id"]]]) and not np.isnan(new).any()
        assert (new != old).any(axis=1).all()
        # The table has the features of the new embedding, not of v2's
        features = transform_embeddings_to_features(new, bundle)[HABITAT_ALPHAEARTH_HOST_FEATURES].to_numpy()
        assert np.allclose(rows[HABITAT_ALPHAEARTH_HOST_FEATURES].to_numpy(), features, atol=1e-5)
        assert (np.abs(features - v2.loc[rows["obs_id"], HABITAT_ALPHAEARTH_HOST_FEATURES].to_numpy()) > 1e-4).any(axis=1).all()


@needs_output
def test_every_row_has_alphaearth(tables: dict[str, pd.DataFrame]) -> None:
    for d in tables.values():
        assert not d[HABITAT_ALPHAEARTH_HOST_FEATURES].isna().any(axis=None)


@needs_output
@needs_v2
def test_v2_files_and_the_host_classifier_are_untouched(audit: dict) -> None:
    for name, digest in audit["v2_sha256"].items():
        assert hashlib.sha256((OUTPUT_DIR / name).read_bytes()).hexdigest() == digest, name


@needs_output
def test_embedding_store_covers_every_observation(tables: dict[str, pd.DataFrame]) -> None:
    with np.load(ev.EMBEDDING_STORE) as z:
        ids, embedding = pd.Index(z["obs_id"]), z["embedding"]
    assert ids.is_unique and embedding.shape == (len(ids), 64)
    for d in tables.values():
        position = ids.get_indexer(d["obs_id"])
        assert (position >= 0).all()
        assert np.array_equal(np.isnan(embedding[position]).any(axis=1), d["aef_pc1"].isna())


@needs_output
@needs_published
def test_cell_normals_json_has_the_published_schema(normals: dict, weather: pd.DataFrame) -> None:
    new = json.loads(ev.NORMALS_JSON_PATH.read_text(encoding="utf-8"))
    old = json.loads(PUBLISHED_NORMALS.read_text(encoding="utf-8"))
    assert list(new) == list(old) and new["crs"] == old["crs"] and new["n_cells"] == old["n_cells"] == len(new["cells"])
    assert new["period"] == [f"{NORMAL_REF_YEARS[0]}-01-01", f"{NORMAL_REF_YEARS[1]}-12-31"]
    in_table = weather.groupby("cell_id")["cell_gdd_normal"].first()
    for a, b in zip(new["cells"], old["cells"], strict=True):
        assert [(k, type(v)) for k, v in a.items()] == [(k, type(v)) for k, v in b.items()]
        assert all(a[k] == b[k] for k in ("cell_id", "x_utm33", "y_utm33", "lat", "lon", "alt_m"))
        frozen = normals[a["cell_id"]]
        assert a["humus_14d_mean"] == pytest.approx(frozen["humus_14d_mean"], abs=1e-5)
        assert a["cell_gdd_normal"] == pytest.approx(frozen["cell_gdd_normal"], rel=1e-6)
        assert in_table[a["cell_id"]] == np.float32(frozen["cell_gdd_normal"])
