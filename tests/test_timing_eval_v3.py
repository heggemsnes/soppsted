"""Gate logic, the live-against-hindcast check and the shape of the v3 timing report."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from test_timing_v3 import bundle, features, finds, normals, raw_weather, weather  # noqa: F401 (fixtures)

from soppsted import timing_eval_v3 as te
from soppsted import timing_v3 as tv
from soppsted.config import TARGET_SPECIES

SLUGS = [sp.slug for sp in TARGET_SPECIES]
T0 = {"pass": True}


# --- Synthetic summaries --------------------------------------------------------------------------


def _entry(value: float, half_width: float = 0.005, pooled: float | None = None) -> dict:
    pooled = value if pooled is None else pooled
    return {
        "median_species": value, "median_species_ci95": [value - half_width, value + half_width],
        "pooled": pooled, "pooled_ci95": [pooled - half_width, pooled + half_width],
    }


def _summary(phenology: float, full: float, v2: float, half_width: float = 0.005) -> dict:
    level = {"phenology_only": phenology, "full_model": full, "v2_recipe": v2}
    return {
        "arms": {a: _entry(v, half_width) for a, v in level.items()},
        "differences": {f"{a} - {b}": _entry(level[a] - level[b], half_width) for a, b in te.COMPARISONS},
    }


def _distribution(mean: float = 1.0, at_max: float = 0.001, odd: float | None = None) -> dict:
    per_species = {slug: {"season_mean": mean, "share_at_max": at_max} for slug in SLUGS}
    if odd is not None:
        per_species["blomkalsopp"] = {"season_mean": odd, "share_at_max": at_max}
    return {"overall": te._overall(per_species), "per_species": per_species}


PARITY = {"max_abs_byte_diff": 0}
GOOD_WEEK = _summary(0.70, 0.72, 0.68)
GOOD_YEAR = _summary(0.50, 0.54, 0.53)


def _gates(week: dict = GOOD_WEEK, year: dict = GOOD_YEAR, dist: dict | None = None, parity: dict = PARITY, t0: dict = T0):
    return te.evaluate_gates(t0, week, year, dist or _distribution(), parity)


# --- Decision table -------------------------------------------------------------------------------


def test_all_gates_pass() -> None:
    g = _gates()
    assert all(g[k]["pass"] for k in ("T0", "T1", "T2", "T3", "T4"))
    assert g["recommended_action"] == "ship_v3_timing"
    assert g["T3"]["can_claim_year_skill_on_metode"] is True


def test_t0_failure_keeps_v2_whatever_the_rest_says() -> None:
    g = _gates(t0={"pass": False})
    assert g["recommended_action"] == "keep_v2_timing"


def test_t1_failure_falls_back_to_lambda_zero() -> None:
    g = _gates(week=_summary(0.72, 0.71, 0.68))
    assert not g["T1"]["pass"] and g["T2"]["pass"]
    assert g["lambda_zero_fallback"]["T2"]["pass"]
    assert g["recommended_action"] == "ship_v3_timing_lambda_zero"
    # Phenology alone sits at 0.50 between years, so the full model's year skill must not be claimed for it
    assert g["T3"]["can_claim_year_skill_on_metode"] is True
    assert g["lambda_zero_fallback"]["T3"]["can_claim_year_skill_on_metode"] is False


def test_t1_failure_without_a_phenology_gain_keeps_v2() -> None:
    g = _gates(week=_summary(0.69, 0.68, 0.68))
    assert not g["T1"]["pass"]
    assert g["recommended_action"] == "keep_v2_timing"


def test_t1_failure_with_bad_multipliers_is_held() -> None:
    g = _gates(week=_summary(0.72, 0.71, 0.68), parity={"max_abs_byte_diff": 2})
    assert g["recommended_action"] == "hold_for_human_review"


@pytest.mark.parametrize("week", [
    _summary(0.70, 0.70, 0.681),  # gain 0.019
    _summary(0.70, 0.71, 0.68, half_width=0.031),  # gain 0.03, but the interval reaches 0
])
def test_t2_failure_keeps_v2(week: dict) -> None:
    g = _gates(week=week)
    assert g["T1"]["pass"] and not g["T2"]["pass"]
    assert g["recommended_action"] == "keep_v2_timing"


@pytest.mark.parametrize("year", [_summary(0.50, 0.53, 0.54), _summary(0.55, 0.54, 0.53)])
def test_t3_failure_against_either_arm_is_held(year: dict) -> None:
    g = _gates(year=year)
    assert not g["T3"]["pass"]
    assert g["recommended_action"] == "hold_for_human_review"


def test_year_claim_needs_the_interval_above_chance() -> None:
    g = _gates(year=_summary(0.50, 0.504, 0.50))
    assert g["T3"]["pass"] and g["recommended_action"] == "ship_v3_timing"
    assert g["T3"]["can_claim_year_skill_on_metode"] is False


@pytest.mark.parametrize(("dist", "parity", "failing"), [
    (_distribution(mean=1.02), PARITY, "season_mean"),
    (_distribution(odd=0.98), PARITY, "season_mean"),  # one species is enough
    (_distribution(at_max=0.01), PARITY, "share_at_ceiling"),
    (_distribution(), {"max_abs_byte_diff": 2}, "live_vs_hindcast"),
])
def test_t4_failures(dist: dict, parity: dict, failing: str) -> None:
    g = _gates(dist=dist, parity=parity)
    assert [k for k, ok in g["T4"]["checks"].items() if not ok] == [failing]
    assert g["recommended_action"] == "hold_for_human_review"


def test_margins() -> None:
    assert te.gate_t1(_summary(0.70, 0.6975, 0.6))["pass"]
    assert not te.gate_t1(_summary(0.70, 0.6965, 0.6))["pass"]
    assert te.gate_t3(_summary(0.5, 0.5, 0.5045))["pass"]
    assert not te.gate_t3(_summary(0.5, 0.5, 0.5055))["pass"]
    assert te.gate_t4(_distribution(), {"max_abs_byte_diff": 1})["pass"]
    # The median decides, and the pooled number says so when it disagrees
    week = _summary(0.70, 0.72, 0.68)
    week["differences"]["full_model - v2_recipe"] = _entry(0.03, pooled=0.01)
    t2 = te.gate_t2(week)
    assert t2["pass"] and not t2["pooled"]["pass"]


# --- Evaluation sets ------------------------------------------------------------------------------


def test_every_arm_scores_the_same_sets(finds: pd.DataFrame, weather: tv.WeatherTable) -> None:  # noqa: F811
    seen: dict[str, list[pd.DataFrame]] = {a: [] for a in te.ARMS}

    def spy(arm: str) -> tv.Fitter:
        def fit(train: pd.DataFrame, _: tv.WeatherTable, years: list[int]) -> tv.Scorer:
            assert set(train["year"]) <= set(years)

            def score(__: pd.DataFrame, sets: pd.DataFrame) -> dict[str, np.ndarray]:
                assert not set(sets.loc[sets["label"] == 1, "year"]) & set(years)
                seen[arm].append(sets)
                return {arm: sets["day"].to_numpy(float)}

            return score

        return fit

    fitters = [spy(a) for a in te.ARMS]
    tv.loyo_records(finds, weather, fitters)
    year = te.summarise(tv.balanced_year_records(finds, weather, [*fitters, te._year_only]), ["year_only"], n_boot=20)
    for other in te.ARMS[1:]:
        assert len(seen[other]) == len(seen[te.ARMS[0]]) == 9 * 2 + 36
        for a, b in zip(seen[te.ARMS[0]], seen[other]):
            pd.testing.assert_frame_equal(a, b)
    te.check_year_only_control(year)
    year["arms"]["year_only"]["pooled"] = 0.501
    with pytest.raises(AssertionError, match="exactly 0.5"):
        te.check_year_only_control(year)


def test_summary_leaves_out_species_with_few_finds(finds: pd.DataFrame, weather: tv.WeatherTable) -> None:  # noqa: F811
    few = finds[(finds["species_idx"] != 2) | (finds.groupby("species_idx").cumcount() < 5)].reset_index(drop=True)
    flat = te._already_fitted(lambda _, sets: {a: np.zeros(len(sets)) for a in te.ARMS})
    week, _ = tv.loyo_records(few, weather, [flat])
    got = te.summarise(week, min_finds=10, n_boot=20)
    assert SLUGS[2] in got["left_out_species"] and got["n_finds_per_species"][SLUGS[2]] == 5
    assert got["arms"]["full_model"]["per_species"][SLUGS[2]] is None
    assert list(got["differences"]) == [f"{a} - {b}" for a, b in te.COMPARISONS]


# --- Multipliers ----------------------------------------------------------------------------------


def test_bundle_scorer_matches_a_fresh_fit(finds: pd.DataFrame, weather: tv.WeatherTable, bundle: dict) -> None:  # noqa: F811
    sets = tv.build_matched_sets(finds, weather, tv.DEV_YEARS, tv.EVAL_SALT)
    got = te.bundle_scorer(bundle, weather)(finds, sets)
    want = tv.fit_v3_arms(finds, weather, tv.DEV_YEARS)(finds, sets)
    for arm in ("phenology_only", "full_model"):
        np.testing.assert_allclose(got[arm], want[arm], rtol=1e-9)


def test_live_series_gives_the_same_bytes(bundle: dict, features: pd.DataFrame) -> None:  # noqa: F811
    got = te.live_parity(bundle, features)
    assert got["max_abs_byte_diff"] <= 1
    assert got["n_values"] == 16 * 4 * 5 * 62
    # The check must be able to fail: normals from another climate give other numbers
    moved = {
        c: n | {"cell_gdd_normal": n["cell_gdd_normal"] * 1.5, "tm_14d_mean": n["tm_14d_mean"] + 4.0}
        for c, n in bundle["weather_normals"].items()
    }
    assert te.live_parity(bundle | {"weather_normals": moved}, features)["max_abs_byte_diff"] > 1


def test_bytes_round_like_the_grid() -> None:
    np.testing.assert_array_equal(te.to_bytes(np.array([0.0, 0.012, 0.013, 1.0, 5.5])), [0, 0, 1, 40, 220])


# --- The report and the bundle on disk ------------------------------------------------------------


@pytest.fixture(scope="module")
def report() -> dict:
    if not te.REPORT_PATH.exists():
        pytest.skip("no timing report, run `python -m soppsted.timing_eval_v3`")
    return json.loads(te.REPORT_PATH.read_text(encoding="utf-8"))


def _check_summary(summary: dict, arms: set[str]) -> None:
    assert set(summary["arms"]) == arms
    assert set(summary["differences"]) == {f"{a} - {b}" for a, b in te.COMPARISONS}
    assert summary["n_boot"] == 2000
    for entry in [*summary["arms"].values(), *summary["differences"].values()]:
        assert set(entry["per_species"]) == set(SLUGS)
        for s in te.STATISTICS:
            low, high = entry[f"{s}_ci95"]
            assert low <= high and np.isfinite(entry[s])


def test_report_is_complete(report: dict) -> None:
    timing, arms = report["timing"], set(te.ARMS)
    _check_summary(timing["loyo"]["week"], arms)
    assert set(timing["loyo"]["week"]["arms"]["full_model"]["per_year"]) == {str(y) for y in tv.DEV_YEARS}
    _check_summary(timing["loyo"]["year_raw"], arms | {"later_year_wins"})
    assert timing["loyo"]["year_raw"]["trend_baseline"]["later_year_wins_v2_dataset"] == 0.556
    _check_summary(timing["l2yo"]["year_balanced"], arms | {"year_only"})
    te.check_year_only_control(timing["l2yo"]["year_balanced"])
    _check_summary(timing["north_zero_shot"]["week"], arms)
    _check_summary(timing["north_zero_shot"]["year_balanced"], arms | {"year_only"})
    _check_summary(timing["holdout_2026"]["week"], arms)
    assert timing["holdout_2026"]["year_concordance"] is None
    assert set(timing["lambda"]["per_species"]) == set(SLUGS)
    for version in ("v3", "v2"):
        assert set(timing["multipliers_v3_vs_v2"][version]["per_species"]) == set(SLUGS)


def test_reported_gates_follow_from_the_reported_numbers(report: dict) -> None:
    timing, gates = report["timing"], report["gates"]
    multipliers = timing["multipliers_v3_vs_v2"]
    again = te.evaluate_gates(
        gates["T0"], timing["loyo"]["week"], timing["l2yo"]["year_balanced"], multipliers["v3"],
        multipliers["live_vs_hindcast"],
    )
    assert json.loads(json.dumps(again)) == gates
    assert multipliers["live_vs_hindcast"]["n_cells"] == 626


def test_bundle_on_disk(report: dict) -> None:
    if not te.BUNDLE_PATH.exists():
        pytest.skip("no timing bundle")
    with te.BUNDLE_PATH.open("rb") as f:
        saved = pickle.load(f)
    assert saved["timing_baseline"].shape == (16, 626, 4) and np.isfinite(saved["timing_baseline"]).all()
    assert np.all(np.abs(saved["timing_baseline"] - saved["timing_baseline_national"][:, None, None]) <= np.log(3) + 1e-6)
    assert len(saved["weather_normals"]) == 626
    lam = saved["timing_lambda"]
    if report["gates"]["recommended_action"] == "ship_v3_timing_lambda_zero":
        assert not lam.any()
    elif report["gates"]["T1"]["pass"]:
        np.testing.assert_allclose(lam, [report["timing"]["lambda"]["per_species"][s]["lambda"] for s in SLUGS])
