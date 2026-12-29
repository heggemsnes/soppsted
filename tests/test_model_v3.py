"""Habitat v3: folds, features, gate logic and the saved report.

Tests of real rows and outputs are skipped when they are not on disk.
"""

from __future__ import annotations

import json
import pickle
import zlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from soppsted import model_v3 as m
from soppsted.config import TARGET_SPECIES
from soppsted.model_v2 import _block_ids

needs_data = pytest.mark.skipif(
    not (m.V3_DIR / "targets_2017_2025_enriched.parquet").exists()
    or not (m.V2_DIR / "targets_2017_2025_enriched.parquet").exists(),
    reason="the v2 and v3 datasets are not on disk",
)
needs_report = pytest.mark.skipif(not m.REPORT_PATH.exists(), reason="the arms have not been evaluated")
needs_arms = pytest.mark.skipif(not m.ARMS_PATH.exists(), reason="the arms have not been fitted")


# --- Features and folds ---------------------------------------------------------------------------


def test_feature_counts() -> None:
    assert {a: len(f) for a, f in m.ARM_FEATURES.items()} == {"A0": 39, "A1": 39, "A2": 55, "A3": 52}
    assert len(m.HABITAT_SR16_FEATURES) == 16
    assert m.HABITAT_AEF_V3_FEATURES == [
        "host_eik", "host_bok", "host_hassel", "host_bjork", "host_edellauv", *[f"aef_pc{i}" for i in range(1, 11)]
    ]
    for features in m.ARM_FEATURES.values():
        assert len(set(features)) == len(features)
    assert not {"host_gran", "host_furu", "host_barskog"} & set(m.ARM_FEATURES["A3"])


def test_folds_are_a_hash_of_the_key_alone() -> None:
    keys = np.array(["12_330", "-3_328", "Ola Nordmann|Kåre Ås"])
    expected = [zlib.crc32(k.encode()) % 5 for k in keys]
    assert m.crc32_folds(keys).tolist() == expected
    assert m.crc32_folds(keys[::-1]).tolist() == expected[::-1]
    assert m.crc32_folds(np.array(["12_330"])).tolist() == [2]  # pinned: another hash would move records between arms


def test_block_ids_round_down_west_of_the_meridian() -> None:
    rows = pd.DataFrame({"x_utm33": [-1.0, 19_999.0, 20_000.0], "y_utm33": [6_640_000.0, 6_659_999.0, 6_660_000.0]})
    assert _block_ids(rows, m.BLOCK_M).tolist() == ["-1_332", "0_332", "1_333"]


def test_missing_sr16_is_refused() -> None:
    rows = pd.DataFrame(1.0, index=range(3), columns=m.HABITAT_SR16_FEATURES)
    m.assert_sr16_complete(rows)
    rows.loc[1, "sr16_age_336m"] = np.nan
    with pytest.raises(ValueError, match="sr16_age_336m"):
        m.assert_sr16_complete(rows)


@needs_data
def test_primary_rows_have_sr16_and_the_same_folds_in_v2_and_v3() -> None:
    v2, v3 = m.load_rows("v2"), m.load_rows("v3")
    assert not v3["sr16_dropped"].any()
    assert not v3[m.HABITAT_SR16_FEATURES].isna().any().any()
    for fold, key in (("spatial_fold", "block"), ("observer_fold", "recorded_by")):
        by_key = pd.concat([v2, v3]).groupby(key)[fold].nunique()
        assert (by_key == 1).all()
        assert set(v3[fold]) == set(range(m.N_FOLDS))


@needs_data
def test_no_split_tests_on_what_any_arm_trained_on() -> None:
    v2, v3 = m.load_rows("v2"), m.load_rows("v3")
    group = {"spatial_cv": "block", "observer_cv": "recorded_by", "loyo": "year"}
    for name, splits in m.validation_splits().items():
        scored = np.zeros(len(v3), dtype=int)
        for is_train, is_scored in splits:
            held_out = v3[is_scored(v3)]
            scored += is_scored(v3)
            for source in (v2, v3):
                train = source[is_train(source)]
                assert not set(train["obs_id"]) & set(held_out["obs_id"])
                if name in group:
                    assert not set(train[group[name]]) & set(held_out[group[name]])
        assert scored.max() == 1
        if name in group:
            assert scored.min() == 1


# --- AUC, bootstrap and fallback ------------------------------------------------------------------


def test_weighted_auc_equals_auc_of_the_resampled_rows() -> None:
    rng = np.random.default_rng(1)
    block = rng.integers(12, size=400)
    y = rng.integers(2, size=400)
    scores = np.round(rng.normal(size=400) + 0.5 * y, 1)  # many ties
    counts = m.draw_block_counts(12, n_boot=20)
    assert (counts.sum(axis=1) == 12).all()
    for auc, drawn in zip(m.weighted_aucs(y, scores, block, counts), counts):
        rows = np.repeat(np.arange(400), drawn[block])
        assert auc == pytest.approx(roc_auc_score(y[rows], scores[rows]))


def test_comparison_is_paired_across_arms() -> None:
    rng = np.random.default_rng(2)
    species = list(m.SPECIES[:3])
    rows = pd.DataFrame({
        "species": rng.choice([*species, m.BACKGROUND], size=600), "block": rng.integers(30, size=600).astype(str)
    })
    noise = {s: rng.normal(size=600) + (rows["species"] == s) for s in species}
    better = {s: v + 0.5 * (rows["species"] == s) for s, v in noise.items()}
    result = m.evaluate(
        rows, {"A0": {s: v.to_numpy() for s, v in noise.items()}, "A3": {s: v.to_numpy() for s, v in better.items()}},
        np.ones(600, dtype=bool), n_boot=200,
    )
    same = result.compare("A0", "A0")
    assert same["median_diff"] == 0 and same["ci95"] == [0, 0] and same["n_species_positive"] == 0
    gain = result.compare("A3", "A0")
    assert gain["ci95"][0] > 0 and gain["n_species_positive"] == 3
    assert gain["median_diff"] == pytest.approx(np.median([d["diff"] for d in gain["per_species"].values()]))


def test_fallback_keeps_the_percentile() -> None:
    ref_fallback = np.linspace(-4, 0, 5001)
    ref_primary = 3 * ref_fallback - 2  # the same order on another scale
    primary = np.array([1.0, np.nan, np.nan, np.nan])
    fallback = np.array([0.0, -2.0, -3.0, 9.0])
    out = m.quantile_mapped_fallback(primary, fallback, np.isnan(primary), ref_primary, ref_fallback)
    assert out == pytest.approx([1.0, -8.0, -11.0, -2.0], abs=1e-6)


# --- Gates ----------------------------------------------------------------------------------------


def _result(diff: float, low: float | None = None, n_positive: int = 14) -> dict:
    return {
        "median_diff": diff, "ci95": [diff - 0.004 if low is None else low, diff + 0.004],
        "n_species_positive": n_positive, "n_species": 16,
    }


def _evidence(**changes: dict) -> dict:
    """Everything passes, except for what is changed. Keys are `validation__A3_A0`."""
    evidence = {
        "spatial_cv": {
            "A3-A0": _result(0.030), "A3-A1": _result(0.015), "A1-A0": _result(0.015), "A3-A2": _result(0.0)
        },
        "agder_zero_shot": {"A3-A0": _result(0.0)}, "north_zero_shot": {"A3-A0": _result(0.0)},
        "observer_cv": {"A3-A0": _result(0.02)}, "loyo": {"A3-A0": _result(0.02)},
        "home_turf_valid_sr16": {"A3-A0": _result(0.0)}, "home_turf_full": {"A3-A0": _result(0.0)},
    }
    for key, value in changes.items():
        validation, pair = key.split("__")
        evidence[validation][pair.replace("_", "-")] = value
    return evidence


@pytest.mark.parametrize(
    ("changes", "action", "arm"),
    [
        ({}, "REBUILD_WITH_A3", "A3"),
        ({"spatial_cv__A3_A2": _result(-0.002)}, "REBUILD_WITH_A3", "A3"),
        ({"spatial_cv__A3_A2": _result(-0.0021)}, "REBUILD_WITH_A2", "A2"),
        # H1: each of the three conditions
        ({"spatial_cv__A3_A0": _result(0.0149)}, "KEEP_V2_HABITAT", None),
        ({"spatial_cv__A3_A0": _result(0.030, low=0.0)}, "KEEP_V2_HABITAT", None),
        ({"spatial_cv__A3_A0": _result(0.030, n_positive=11)}, "KEEP_V2_HABITAT", None),
        # H2
        ({"spatial_cv__A3_A1": _result(0.0079)}, "REBUILD_WITH_A1", "A1"),
        ({"spatial_cv__A3_A1": _result(0.010, low=-0.001)}, "REBUILD_WITH_A1", "A1"),
        ({"spatial_cv__A3_A1": _result(0.0), "spatial_cv__A1_A0": _result(0.0079)}, "HUMAN_REVIEW", None),
        ({"spatial_cv__A3_A1": _result(0.0), "spatial_cv__A1_A0": _result(0.02, low=0.0)}, "HUMAN_REVIEW", None),
        # H3 and H4
        ({"agder_zero_shot__A3_A0": _result(-0.0051)}, "HUMAN_REVIEW", None),
        ({"north_zero_shot__A3_A0": _result(-0.0051)}, "HUMAN_REVIEW", None),
        ({"observer_cv__A3_A0": _result(0.0049)}, "HUMAN_REVIEW", None),
        ({"loyo__A3_A0": _result(0.0049)}, "HUMAN_REVIEW", None),
        ({"home_turf_valid_sr16__A3_A0": _result(-0.0051)}, "HUMAN_REVIEW", None),
        ({"home_turf_full__A3_A0": _result(-0.0051)}, "HUMAN_REVIEW", None),
        # A number that could not be computed never passes
        ({"loyo__A3_A0": _result(float("nan"))}, "HUMAN_REVIEW", None),
    ],
)
def test_decision_table(changes: dict, action: str, arm: str | None) -> None:
    gates = m.decide_gates(_evidence(**changes))
    assert (gates["recommended_action"], gates["recommended_arm"]) == (action, arm)


def test_h1_wins_over_the_a1_row_and_says_so() -> None:
    gates = m.decide_gates(_evidence(spatial_cv__A3_A0=_result(0.012), spatial_cv__A3_A1=_result(0.002)))
    assert gates["recommended_action"] == "KEEP_V2_HABITAT"
    assert gates["a1_row_also_matches"]


@pytest.mark.parametrize(
    ("median", "worst", "needed"), [(0.0, -0.02, False), (-0.010, 0.0, False), (-0.011, 0.0, True), (0.01, -0.021, True)]
)
def test_2026_asks_for_review(median: float, worst: float, needed: bool) -> None:
    comparison = {"median_diff": median, "ci95": [0, 0], "per_species": {"kantarell": {"diff": worst, "ci95": [0, 0]}}}
    assert m.review_2026(comparison)["review_needed"] is needed


# --- Saved outputs --------------------------------------------------------------------------------


@needs_report
def test_report_is_complete_and_follows_from_its_own_numbers() -> None:
    report = json.loads(m.REPORT_PATH.read_text(encoding="utf-8"))
    assert report["protocol"]["n_boot"] == 2_000
    assert {a: len(v["features"]) for a, v in report["arms"].items()} == {"A0": 39, "A1": 39, "A2": 55, "A3": 52}
    assert set(report["species"]) == {s.slug for s in TARGET_SPECIES}
    gate_names = (
        "H1", "H2", "H3_agder", "H3_north", "H3_observer", "H3_loyo", "H4_valid_sr16", "H4_full_with_a1_fallback",
        "H5_selected_arm", "H6_2026_review_needed", "recommended_action",
    )
    assert set(gate_names) <= set(report["gates"])

    again = m.decide_gates({name: v["comparisons"] for name, v in report["validations"].items()})
    assert again == {k: v for k, v in report["gates"].items() if not k.startswith("H6")}

    pairs = {f"{a}-{b}" for a, b in m.COMPARISONS}
    for name, validation in report["validations"].items():
        assert pairs <= set(validation["comparisons"]), name
        for c in validation["comparisons"].values():  # A0 is v2_frozen refitted, so that CI is exactly [0, 0]
            assert c["ci95"][0] <= c["ci95"][1], name
    for entry in report["species"].values():
        for name in ("spatial_cv", "loyo", "observer_cv", "home_turf_valid_sr16", "home_turf_full", "holdout_2026"):
            assert all(0 <= entry[name]["arms"][a]["auc"] <= 1 for a in m.ARMS)
        assert set(entry["between_target_auc"]) == set(m.ARMS)


@needs_arms
def test_saved_arms_can_score() -> None:
    with m.ARMS_PATH.open("rb") as f:
        bundle = pickle.load(f)
    assert set(bundle["arms"]) == {"A1", "A2", "A3"}
    for arm, by_species in bundle["arms"].items():
        assert set(by_species) == set(m.SPECIES)
        for entry in by_species.values():
            assert entry["features"] == m.ARM_FEATURES[arm] == list(entry["model"].feature_names_in_)
            assert (np.diff(entry["bg_logit_percentiles"]) >= 0).all()
