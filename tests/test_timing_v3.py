"""The v3 timing model: simulations with a known truth, causal weather columns, frozen normals and calibration."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from soppsted import timing_v3 as tv
from soppsted.config import TARGET_SPECIES
from soppsted.hydrology import V3_WEATHER_COLUMNS, bucket_state, compute_hydrology_features, fit_cell_weather_normals

N_CELLS = 5
YEARS = tv.DEV_YEARS
MODEL_COLUMNS = [c for c in tv.TIMING_WEATHER_COLUMNS if c != "doy"]


# --- Fixtures -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_weather() -> pd.DataFrame:
    """Nordic-looking daily weather since November 2015, with a snowpack and autumn frost."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2015-11-01", "2026-12-20", freq="D")
    n = len(dates)
    frames = []
    for cell in range(N_CELLS):
        noise = np.convolve(rng.normal(size=n + 9), np.ones(10) / np.sqrt(10), mode="valid") * 2.5
        tm = 5.0 - cell - 10.5 * np.cos(2 * np.pi * (dates.day_of_year.to_numpy() - 20) / 365.25) + noise
        rr = np.where(rng.random(n) < 0.45, rng.gamma(0.8, 8.0, n), 0.0)
        frames.append(pd.DataFrame({
            "cell_id": cell + 10, "date": dates, "lat": 58.5 + 2.7 * cell,
            "rr": rr.astype(np.float32), "tm": tm.astype(np.float32),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def normals(raw_weather: pd.DataFrame) -> dict:
    return fit_cell_weather_normals(raw_weather)


@pytest.fixture(scope="module")
def features(raw_weather: pd.DataFrame, normals: dict) -> pd.DataFrame:
    return compute_hydrology_features(raw_weather, normals=normals)


@pytest.fixture(scope="module")
def weather(features: pd.DataFrame) -> tv.WeatherTable:
    return tv.WeatherTable.from_frame(features)


@pytest.fixture(scope="module")
def finds() -> pd.DataFrame:
    """Finds of three species, more of them every year."""
    rng = np.random.default_rng(3)
    n = 900
    year = rng.choice(YEARS, n, p=np.arange(1, 10) / 45)
    k = rng.integers(0, 3, n)
    doy = rng.integers(tv.SEASON_START[k], tv.SEASON_END[k] + 1)
    date = pd.to_datetime(pd.Series(year).astype(str) + "-01-01") + pd.to_timedelta(doy - 1, unit="D")
    return tv.prepare_finds(pd.DataFrame({
        "obs_id": [f"gbif:{i}" for i in range(n)],
        "species_slug": [TARGET_SPECIES[i].slug for i in k],
        "cell_id": rng.integers(10, 10 + N_CELLS, n),
        "moisture_class": rng.integers(0, 4, n),
        "event_date": date.dt.strftime("%Y-%m-%d"),
        "x_utm33": rng.uniform(0, 400_000, n), "y_utm33": rng.uniform(6_500_000, 6_900_000, n),
    }))


@pytest.fixture(scope="module")
def bundle(finds: pd.DataFrame, weather: tv.WeatherTable, normals: dict) -> dict:
    return tv.fit_timing_bundle(finds, weather, normals)


# --- T0: simulations with a known truth -----------------------------------------------------------


def _draw_cases(eta: np.ndarray, set_size: int, rng: np.random.Generator) -> np.ndarray:
    """One case per set, with softmax probabilities (the Gumbel trick)."""
    pick = (eta + rng.gumbel(size=len(eta))).reshape(-1, set_size).argmax(axis=1)
    y = np.zeros(len(eta), dtype=np.int8)
    y[np.arange(len(pick)) * set_size + pick] = 1
    return y


def test_t0_recovers_a_known_function() -> None:
    """The mandatory gate. 0.1 is a rate at which 240 trees converge, so this tests the objective, not shrinkage."""
    n_sets, size = 22_000, 21
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n_sets * size, 8)) + 0.7 * np.repeat(rng.normal(size=(n_sets, 8)), size, axis=0)
    truth = 0.8 * np.sin(x[:, 0]) + 0.4 * x[:, 1] + 0.5 * np.maximum(x[:, 2], 0) * (x[:, 3] > 0) - 0.15 * x[:, 4] ** 2
    set_id = np.repeat(np.arange(n_sets), size)
    frame = pd.DataFrame(x.astype(np.float32), columns=[f"x{i}" for i in range(8)])
    label = _draw_cases(truth, size, rng)

    started = time.perf_counter()
    model = tv.ConditionalPoissonHGB(tv.SEASON_PARAMS | {"learning_rate": 0.1}).fit(frame, label, set_id)
    seconds = time.perf_counter() - started
    fitted = model.linear_predictor(frame)

    def centred(v: np.ndarray) -> np.ndarray:
        v = v.reshape(n_sets, size)
        return (v - v.mean(axis=1, keepdims=True)).ravel()

    a, b = centred(truth), centred(fitted)
    slope, corr = float(a @ b / (b @ b)), float(np.corrcoef(a, b)[0, 1])
    # The same question without the truth: how much must the fit be stretched to explain newly drawn cases?
    fresh = tv.MatchedSetLikelihood(set_id, _draw_cases(truth, size, rng))
    fresh_slope = tv.maximise_lambda(np.zeros(len(fitted)), fitted, fresh, upper=3.0)
    print(f"\n[T0] slope {slope:.3f}, on fresh cases {fresh_slope:.3f}, correlation {corr:.4f}, fit {seconds:.1f} s")

    assert model.max_iters_ == [40, 80, 120, 160, 200, 240]
    assert np.all(np.diff(model.log_likelihood_) > 0)
    assert 0.95 <= slope <= 1.05
    assert 0.95 <= fresh_slope <= 1.05
    assert corr >= 0.95


def test_t0_year_effects_absorb_a_reporting_trend() -> None:
    n_sets, n_years, n_species = 22_000, 9, 16
    rng = np.random.default_rng(1)
    species = np.repeat(rng.integers(0, n_species, n_sets), n_years)
    year = np.tile(np.arange(n_years), n_sets)
    # Weather that drifts with the years, and a number of reports that grows five-fold: the two are confounded
    level = 0.5 * rng.normal(size=(n_species, n_years)) + np.linspace(-0.6, 0.6, n_years)
    x = level[species, year] + rng.normal(size=len(year))
    reporting = np.linspace(0.0, 1.6, n_years) + 0.2 * rng.normal(size=(n_species, n_years))
    label = _draw_cases(0.5 * x + reporting[species, year], n_years, rng)
    set_id = np.repeat(np.arange(n_sets), n_years)
    frame = pd.DataFrame({"x": x.astype(np.float32)})

    def slope(nuisance: tuple[np.ndarray, np.ndarray] | None) -> float:
        model = tv.ConditionalPoissonHGB(tv.SEASON_PARAMS).fit(frame, label, set_id, nuisance=nuisance)
        assert np.all(np.diff(model.log_likelihood_) > 0)
        core = np.abs(x) < 2.5
        return float(np.polyfit(x[core], model.linear_predictor(frame)[core], 1)[0])

    without, with_effects = slope(None), slope((species, year))
    print(f"\n[T0] slope with truth 0.5: {without:.3f} without year effects, {with_effects:.3f} with")
    assert without > 0.58
    assert 0.45 <= with_effects <= 0.55


def test_warm_start_continues_from_its_own_predictions() -> None:
    """Fails with the stock regressor, which moves the bin edges when the weights change."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30_000, 3))
    y = rng.poisson(np.exp(np.sin(x[:, 0])) * 0.1).astype(float)

    def start_error(cls: type) -> float:
        model = cls(loss="poisson", warm_start=True, early_stopping=False, max_iter=40, max_depth=3, random_state=0)
        before = np.log(model.fit(x, y).predict(x))
        model.set_params(max_iter=80).fit(x, y, sample_weight=np.exp(-x[:, 0]))
        binned = model._bin_mapper.transform(x)
        start = np.full(len(x), model._baseline_prediction[0, 0])
        for (tree,) in model._predictors[:40]:
            start += tree.predict_binned(binned, model._bin_mapper.missing_values_bin_idx_, 4)
        return float(np.abs(start - before).max())

    assert start_error(tv._FixedBinsRegressor) < 1e-9
    assert start_error(tv.HistGradientBoostingRegressor) > 0.05


def test_poisson_gradient_is_the_softmax_residual() -> None:
    rng = np.random.default_rng(2)
    size = np.array([3, 5, 2, 4])
    set_id = np.repeat(np.arange(4), size)
    label = np.zeros(14)
    label[[0, 3, 8, 10]] = 1
    like = tv.MatchedSetLikelihood(set_id, label)
    f, offset = rng.normal(size=(2, 14))
    e = np.exp(like.intercepts(f + offset) + offset)
    softmax = np.concatenate([np.exp(v) / np.exp(v).sum() for v in np.split(f + offset, np.cumsum(size)[:-1])])
    np.testing.assert_allclose(e * (np.exp(f) - label / e), softmax - label, atol=1e-12)
    assert like.log_likelihood(f + offset) == pytest.approx(np.log(softmax[label == 1]).sum())


# --- Lambda ---------------------------------------------------------------------------------------


def test_lambda_finds_the_weather_strength() -> None:
    rng = np.random.default_rng(5)
    n_sets, size = 6_000, 21
    set_id = np.repeat(np.arange(n_sets), size)
    season, signal, noise = rng.normal(size=(3, n_sets * size))
    like = tv.MatchedSetLikelihood(set_id, _draw_cases(season + 0.7 * signal, size, rng))
    assert tv.maximise_lambda(season, signal, like) == pytest.approx(0.7, abs=0.05)
    assert tv.maximise_lambda(season, noise, like) < 0.05
    assert tv.maximise_lambda(season, -signal, like) == 0.0
    assert tv.maximise_lambda(season, signal / 10.0, like) == tv.LAMBDA_SEARCH_MAX


def test_lambda_shrinks_towards_the_pool() -> None:
    got = tv.shrink_lambda(np.array([1.5, 0.0, 1.5]), np.array([500, 1500, 1_000_000]), 0.8)
    np.testing.assert_allclose(got, [1.15, 0.2, 1.25])
    assert tv.year_folds(YEARS) == [[2017, 2020, 2023], [2018, 2021, 2024], [2019, 2022, 2025]]


# --- Weather columns ------------------------------------------------------------------------------


def test_feature_lists_match_the_blueprint() -> None:
    assert len(tv.TIMING_WEATHER_V3_FEATURES) == len(set(tv.TIMING_WEATHER_V3_FEATURES)) == 28
    assert tv.TIMING_SEASON_FEATURES == ["species_idx", *tv.TIMING_PHENO_FEATURES]
    assert set(V3_WEATHER_COLUMNS) < set(tv.TIMING_WEATHER_V3_FEATURES)
    assert not any(f.startswith(("prev_yr", "tm_lapse", "tm_min_lapse")) for f in tv.TIMING_WEATHER_V3_FEATURES)


def test_new_columns_follow_their_definitions(features: pd.DataFrame) -> None:
    g = features[features["cell_id"] == 11].reset_index(drop=True)
    tm, liq, root = (g[c].to_numpy(dtype=np.float64) for c in ("tm", "liq_in", "root_pct"))

    def trigger(t: int) -> float:
        return max(0.0, tm[t - 28:t - 14].mean() - tm[t - 6:t + 1].mean()) * g["humus_14d"][t]

    for day in ("2019-06-20", "2021-09-14", "2024-11-02"):
        t = int(g.index[g["date"] == day][0])
        year = g["date"].dt.year == int(day[:4])
        june = int(g.index[year & (g["date"].dt.strftime("%m-%d") == "06-01")][0])
        aet, pet = g["aet_bucket"][t - 18:t - 5].sum(), g["pet_oudin"][t - 18:t - 5].sum()
        want = {
            "liq_26d": liq[t - 25:t + 1].sum(),
            "cool_trigger": trigger(t),
            "cool_trigger_lag_7_21": np.mean([trigger(s) for s in range(t - 21, t - 6)]),
            "host_c_6_18d": aet / pet,
            "root_min_since_jun1": root[june:t + 1].min(),
        }
        for column, value in want.items():
            assert g[column][t] == pytest.approx(value, rel=1e-4, abs=1e-4), (day, column)

    # Season windows: the running total against the same calendar days of the ten reference years
    def total(year: int, month_day: str) -> float:
        inside = (g["date"] >= f"{year}-06-01") & (g["date"] <= f"{year}-{month_day}")
        return float(liq[inside].sum())

    for month_day, until in (("06-20", "06-20"), ("10-05", "07-31")):
        ref = np.array([total(y, until) for y in range(2016, 2026)])
        want_z = (total(2022, until) - ref.mean()) / max(ref.std(ddof=1), 10.0)
        assert g.loc[g["date"] == f"2022-{month_day}", "jj_liq_z"].item() == pytest.approx(want_z, abs=1e-4)


def test_weather_columns_are_causal(raw_weather: pd.DataFrame, normals: dict, features: pd.DataFrame) -> None:
    for last_known in ("2023-05-20", "2023-08-12", "2023-10-10"):
        changed = raw_weather.copy()
        future = changed["date"] > last_known
        changed.loc[future, "rr"] = changed.loc[future, "rr"] * 3.0 + 20.0
        changed.loc[future, "tm"] -= 9.0
        again = compute_hydrology_features(changed, normals=normals)
        past = (features["date"] <= last_known).to_numpy()
        pd.testing.assert_frame_equal(again.loc[past, MODEL_COLUMNS], features.loc[past, MODEL_COLUMNS], check_exact=True)
        moved = (again.loc[~past, list(V3_WEATHER_COLUMNS)] != features.loc[~past, list(V3_WEATHER_COLUMNS)]).any()
        assert moved.all()


def test_anomalies_are_zero_before_their_window(features: pd.DataFrame) -> None:
    f = features[features["date"] >= "2016-01-01"]
    month = f["date"].dt.month
    for columns, first_month in ((["mjj_tm_z", "mjj_wb_z"], 5), (["jj_liq_z"], 6), (["aug_liq_z"], 8)):
        assert (f.loc[month < first_month, columns] == 0.0).all(axis=None)
        assert (f.loc[month == first_month, columns] != 0.0).any(axis=None)
    before_june = f[month < 6]
    np.testing.assert_array_equal(before_june["root_min_since_jun1"], before_june["root_pct"].astype(np.float32))
    assert f[MODEL_COLUMNS].notna().all(axis=None)


def test_short_live_series_equals_the_full_history(
    raw_weather: pd.DataFrame, normals: dict, features: pd.DataFrame
) -> None:
    last = pd.Timestamp("2026-10-27")
    first = last - pd.Timedelta(days=180)
    window = raw_weather[raw_weather["date"].between(first, last)]
    live = compute_hydrology_features(window, normals, bucket_state(features, first - pd.Timedelta(days=1)))
    autumn = live["date"] >= "2026-08-01"
    full = features[features["date"].between("2026-08-01", last)]
    np.testing.assert_allclose(live.loc[autumn, MODEL_COLUMNS], full[MODEL_COLUMNS], rtol=1e-6, atol=1e-6)

    # A stale state would be silently wrong, and so would normals that lack a cell
    with pytest.raises(ValueError, match="the state is from"):
        compute_hydrology_features(window, normals, bucket_state(features, first - pd.Timedelta(days=9)))
    with pytest.raises(KeyError):
        compute_hydrology_features(window, {10: normals[10]})


def test_normals_are_frozen_and_named_like_the_export(
    raw_weather: pd.DataFrame, normals: dict, features: pd.DataFrame
) -> None:
    changed = raw_weather.copy()
    changed.loc[changed["date"] >= "2026-01-01", ["rr", "tm"]] += 5.0
    for cell, again in fit_cell_weather_normals(changed).items():
        assert again.keys() == normals[cell].keys()
        assert all(np.array_equal(again[k], normals[cell][k]) for k in again)
    # `weather_cell_normals.json` layout. Columns it has no normals for are missing, never silently wrong
    scalars = [{"cell_id": c} | {k: v for k, v in n.items() if np.isscalar(v)} for c, n in normals.items()]
    from_json = compute_hydrology_features(raw_weather, normals={"cells": scalars})
    same = ["humus_14d_z", "root_28d_z", "tm_14d_z", "gdd_rel_normal", "liq_60d_z"]
    pd.testing.assert_frame_equal(from_json[same], features[same], check_exact=True)
    assert from_json.loc[from_json["date"] == "2024-09-01", "mjj_tm_z"].isna().all()
    with pytest.raises(ValueError, match="does not cover"):
        fit_cell_weather_normals(raw_weather[raw_weather["date"] >= "2017-01-01"])


# --- Matched sets ---------------------------------------------------------------------------------


def test_matched_sets(finds: pd.DataFrame, weather: tv.WeatherTable) -> None:
    sets = tv.build_matched_sets(finds, weather, YEARS)
    assert sets.groupby("set_id")["label"].agg(["sum", "first"]).eq(1).all(axis=None)
    week, year = sets[~sets["year_set"]], sets[sets["year_set"]]
    assert (week.groupby("set_id").size() == 21).all() and not week.duplicated(["set_id", "day"]).any()
    assert (year.groupby("set_id")["year"].apply(lambda y: sorted(y) == list(YEARS))).all()
    k = week["species_idx"].to_numpy()
    doy = week["day"].to_numpy() - tv._jan1(week["year"].to_numpy()) + 1
    assert (week["year"] == week["find_year"]).all()
    assert np.all((doy >= tv.SEASON_START[k] - 14) & (doy <= tv.SEASON_END[k] + 14))
    doy = year["day"].to_numpy() - tv._jan1(year["year"].to_numpy()) + 1
    np.testing.assert_array_equal(doy, finds["doy"].to_numpy()[year["find"]])

    # A find's draw depends on nothing but the find, and evaluation uses another stream
    alone = tv.build_matched_sets(finds.iloc[[40]].reset_index(drop=True), weather, YEARS, kinds=("week",))
    np.testing.assert_array_equal(alone["day"], week.loc[week["find"] == 40, "day"])
    other = tv.build_matched_sets(finds.iloc[[40]].reset_index(drop=True), weather, YEARS, tv.EVAL_SALT, ("week",))
    assert set(other["day"]) != set(alone["day"])

    some = [2018, 2021, 2024]
    rebuilt = tv.build_matched_sets(finds[finds["year"].isin(some)].reset_index(drop=True), weather, some)
    same = ["set_id", "year_set", "label", "species_idx", "cell_id", "day"]
    pd.testing.assert_frame_equal(tv.restrict_sets(sets, some)[same], rebuilt[same])


def test_finds_outside_the_extended_season_are_dropped(finds: pd.DataFrame) -> None:
    row = finds.iloc[[0]].assign(species_slug="kantarell")
    dates = ["2020-05-29", "2020-05-30", "2020-11-24", "2020-11-25"]  # day 150, 151, 329 and 330 of a leap year
    got = tv.prepare_finds(pd.concat([row.assign(event_date=d) for d in dates]))
    assert got["doy"].tolist() == [151, 329]


# --- Calibration to "x normal" --------------------------------------------------------------------


def test_mean_multiplier_is_one_in_season(bundle: dict, features: pd.DataFrame, weather: tv.WeatherTable) -> None:
    assert bundle["timing_baseline"].shape == (len(TARGET_SPECIES), N_CELLS, 4)
    f = features[features["year"].between(2017, 2025)].reset_index(drop=True)
    for k in (0, 1, 15):
        season = f[f["doy"].between(tv.SEASON_START[k], tv.SEASON_END[k])].reset_index(drop=True)
        for mc in range(4):
            mult = tv.predict_multipliers(bundle, season, k, None, mc)
            assert mult.min() >= 0.0 and mult.max() <= tv.MULT_MAX
            mean = pd.Series(mult).groupby(season["cell_id"]).mean().to_numpy()
            free = np.abs(bundle["timing_baseline"][k, :, mc] - bundle["timing_baseline_national"][k]) < np.log(3) - 1e-6
            assert free.any()
            np.testing.assert_allclose(mean[free], 1.0, atol=1e-4)

    few = features[features["date"].isin(pd.to_datetime(["2024-09-01", "2026-01-15"]))].reset_index(drop=True)
    grid = tv.multipliers(bundle, few)
    assert grid.shape == (len(TARGET_SPECIES), 4, len(few))
    k, mc = np.arange(len(few)) % 3, np.arange(len(few)) % 4
    mixed = tv.predict_multipliers(bundle, few, k, few["cell_id"].to_numpy() - 10, mc)
    np.testing.assert_allclose(mixed, grid[k, mc, np.arange(len(few))], rtol=1e-5)
    assert grid[:, :, (few["date"] == "2026-01-15").to_numpy()].max() < 0.05


def test_baseline_clamp_holds_an_alpine_cell_back() -> None:
    rng = np.random.default_rng(4)
    lowland = np.exp(rng.normal(0.4, 0.5, size=(20, 900)))
    alpine = np.where(rng.random((1, 900)) < 0.02, 0.3, 0.001)
    intensity = np.vstack([lowland, alpine])
    national = tv.solve_baseline(intensity.reshape(1, -1), -30.0, 30.0)[0]
    b = tv.solve_baseline(intensity, national - tv.BASELINE_CLAMP, national + tv.BASELINE_CLAMP)
    mean = np.minimum(intensity * np.exp(-b)[:, None], tv.MULT_MAX).mean(axis=1)
    np.testing.assert_allclose(mean[:20], 1.0, atol=1e-4)
    assert b[20] == pytest.approx(national - np.log(3.0), abs=1e-9)
    assert mean[20] < 0.05


# --- Evaluation -----------------------------------------------------------------------------------


def _arms(score: dict) -> tv.Fitter:
    """A fitter that has learned nothing: each arm is a fixed function of the rows."""
    return lambda finds, weather, years: lambda f, sets: {arm: fn(sets) for arm, fn in score.items()}


def test_year_only_score_gets_exactly_half_when_balanced(finds: pd.DataFrame, weather: tv.WeatherTable) -> None:
    arms = {"year_only": lambda s: s["year"].to_numpy(float), "constant": lambda s: np.zeros(len(s))}
    balanced = tv.balanced_year_records(finds, weather, [_arms(arms)])
    assert balanced["pair"].nunique() == 36
    got = tv.summarise_concordance(balanced, list(arms), n_boot=50)["arms"]
    assert got["year_only"]["pooled"] == 0.5 and got["year_only"]["median_species"] == 0.5
    assert got["year_only"]["pooled_ci95"] == [0.5, 0.5]
    assert got["constant"]["pooled"] == 0.5

    with pytest.raises(ValueError, match="cannot be called"):
        tv.balanced_year_records(finds, weather, [_arms({"year": arms["constant"]})])

    # The raw number is what the balancing is for: with more finds every year, "later wins" looks like skill
    _, raw = tv.loyo_records(finds, weather, [_arms(arms)])
    assert raw["later_year_wins"].mean() > 0.6


def test_week_concordance_and_paired_intervals(finds: pd.DataFrame, weather: tv.WeatherTable) -> None:
    rng = np.random.default_rng(0)
    arms = {
        "perfect": lambda s: s["label"].to_numpy(float),
        "noise": lambda s: rng.normal(size=len(s)),
        "tied": lambda s: np.zeros(len(s)),
    }
    week, _ = tv.loyo_records(finds, weather, [_arms(arms)])
    assert len(week) == len(finds)
    got = tv.summarise_concordance(week, list(arms))
    assert got["arms"]["perfect"]["pooled"] == 1.0 and got["arms"]["tied"]["pooled"] == 0.5
    assert got["arms"]["noise"]["pooled"] == pytest.approx(week["noise"].mean())
    low, high = got["arms"]["noise"]["pooled_ci95"]
    assert low < 0.5 < high and high - low < 0.08
    assert got["arms"]["perfect"]["per_species"]["steinsopp"] == 1.0
    assert got["arms"]["perfect"]["per_species"]["blomkalsopp"] is None
    assert set(got["arms"]["noise"]["per_year"]) == {str(y) for y in YEARS}
    # Paired: against a constant arm, the difference varies exactly as much as the arm itself
    np.testing.assert_allclose(got["differences"]["noise - tied"]["pooled_ci95"], [low - 0.5, high - 0.5])


def test_real_arms_run_end_to_end(finds: pd.DataFrame, weather: tv.WeatherTable, bundle: dict) -> None:
    assert bundle["timing_lambda"].shape == (len(TARGET_SPECIES),)
    assert np.all((bundle["timing_lambda"] >= 0) & (bundle["timing_lambda"] <= tv.LAMBDA_MAX))
    train, test = finds[finds["year"] < 2025], finds[finds["year"] == 2025]
    records = tv.week_holdout_records(train, YEARS[:-1], test, weather, [tv.fit_v3_arms])
    assert len(records) == len(test)
    assert records[["phenology_only", "full_model"]].apply(lambda c: c.between(0, 1).all()).all()
