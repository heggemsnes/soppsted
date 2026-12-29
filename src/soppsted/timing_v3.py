"""Soppsted v3 timing: when each species fruits, learned from matched sets of days.

- Every find gives two sets. The week set compares the find day with 20 other days of the same season in the same
  weather cell. The year set compares it with the same day of the year in the other training years.
- The objective is a composite conditional likelihood, one softmax per set. Anything constant within a set (place,
  observer, habitat) cancels. Year sets carry nuisance species-by-year effects that absorb how much was reported.
- Two stages: `g_season` from the calendar and the season's progress, then `g_weather` with stage 1 as a fixed offset.
  `g = g_season + lambda_k * g_weather`, where lambda_k is estimated out of fold and may be zero.
- The multiplier is `exp(g - b[species, cell, moisture class]) * gate`, with `b` solved so that 1.0 is an average
  in-season day at that place.

Everything is at weather cell level. Weather tables must come from `compute_hydrology_features(..., normals=...)`.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingRegressor

from soppsted.config import DATA_END_YEAR, DATA_START_YEAR, TARGET_SPECIES
from soppsted.hydrology import physiological_season_gate
from soppsted.model_v2 import (
    LAPSE_SOURCES,
    SPECIES_TO_IDX,
    TIMING_PHENO_FEATURES,
    TIMING_V2_FEATURES,
    _block_ids,
    _build_case_crossover_timing_dataset,
    _fit_unweighted_gbdt,
    _logit,
)

TIMING_SEASON_FEATURES = ["species_idx", *TIMING_PHENO_FEATURES]

TIMING_WEATHER_V3_FEATURES = [
    "species_idx", "moisture_class",
    "rr_7d", "rr_lag14_28", "liq_26d", "liq_60d_z", "humus_7d", "humus_14d", "humus_min_14d", "humus_change_14d",
    "root_28d", "humus_14d_z", "root_28d_z", "wb_28d",
    "tm_7d", "tm_21d", "tm_min_7d", "tm_14d_z", "frost_days_14d", "tm_drop_7v21",
    "cool_trigger", "cool_trigger_lag_7_21", "host_c_6_18d",
    "mjj_tm_z", "mjj_wb_z", "jj_liq_z", "aug_liq_z", "root_min_since_jun1",
]

_FIND_FEATURES = ("species_idx", "moisture_class")
_GATE_COLUMNS = ("tm_14d", "frost_days_14d", "snow_swe", "doy")
TIMING_WEATHER_COLUMNS = sorted(
    (set(TIMING_SEASON_FEATURES) | set(TIMING_WEATHER_V3_FEATURES) | set(_GATE_COLUMNS)) - set(_FIND_FEATURES)
)

# Pre-registered, not tuned
SEASON_PARAMS = {
    "learning_rate": 0.05, "max_depth": 3, "max_leaf_nodes": 8, "min_samples_leaf": 400, "l2_regularization": 10.0,
}
WEATHER_PARAMS = {
    "learning_rate": 0.03, "max_depth": 3, "max_leaf_nodes": 8, "min_samples_leaf": 800, "l2_regularization": 20.0,
    "max_features": 0.6,
}
N_ROUNDS = 6
TREES_PER_ROUND = 40
GAMMA_SWEEPS = 5
LAMBDA_FOLDS = 3
LAMBDA_SEARCH_MAX = 1.5
LAMBDA_MAX = 1.25
LAMBDA_SHRINK_FINDS = 500.0

SEED = 20270101
EVAL_SALT = 1  # evaluation sets are drawn from their own stream, so they never coincide with the training sets
N_WEEK_REFERENTS = 20
SEASON_MARGIN_DAYS = 14
DEV_YEARS = tuple(range(DATA_START_YEAR, DATA_END_YEAR + 1))

N_SPECIES = len(TARGET_SPECIES)
N_CLASSES = 4
MULT_MAX = 5.5
MULT_SCALE = 40.0  # the timing grids hold the multiplier x 40 in one byte
BASELINE_CLAMP = float(np.log(3.0))

SEASON_START = np.array([s.season_start_doy for s in TARGET_SPECIES])
SEASON_END = np.array([s.season_end_doy for s in TARGET_SPECIES])


# --- Weather lookup and matched sets --------------------------------------------------------------


def _epoch_day(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(dates, dtype="datetime64[D]").astype(np.int64)


def _jan1(year: int | np.ndarray) -> np.ndarray:
    return (np.asarray(year, dtype=np.int64) - 1970).astype("datetime64[Y]").astype("datetime64[D]").astype(np.int64)


@dataclass(frozen=True)
class WeatherTable:
    """Daily features for every cell over one shared run of days, addressed by cell and day."""

    columns: dict[str, np.ndarray]  # float32, sorted by cell then day
    cell_ids: np.ndarray
    first_day: int  # days since 1970
    n_days: int

    @classmethod
    def from_frame(cls, weather: pd.DataFrame, columns: Iterable[str] = TIMING_WEATHER_COLUMNS) -> WeatherTable:
        day = _epoch_day(weather["date"])
        order = np.lexsort((day, weather["cell_id"].to_numpy()))
        cell_ids = np.unique(weather["cell_id"].to_numpy())
        first, n_days = int(day.min()), int(day.max() - day.min() + 1)
        if len(weather) != len(cell_ids) * n_days or not np.array_equal(
            day[order], np.tile(np.arange(first, first + n_days), len(cell_ids))
        ):
            raise ValueError("every weather cell must have the same days, without gaps or duplicates")
        return cls({c: weather[c].to_numpy(dtype=np.float32)[order] for c in columns}, cell_ids, first, n_days)

    def cell_positions(self, cell_id: np.ndarray) -> np.ndarray:
        cell_id = np.asarray(cell_id)
        pos = np.minimum(np.searchsorted(self.cell_ids, cell_id), len(self.cell_ids) - 1)
        if not np.array_equal(self.cell_ids[pos], cell_id):
            raise KeyError("unknown weather cell")
        return pos

    def covers(self, day: np.ndarray) -> np.ndarray:
        return (day >= self.first_day) & (day < self.first_day + self.n_days)

    def rows(self, cell_id: np.ndarray, day: np.ndarray) -> np.ndarray:
        if not self.covers(day).all():
            raise ValueError("day outside the weather table")
        return self.cell_positions(cell_id) * self.n_days + (day - self.first_day)


def _design(
    columns: dict[str, np.ndarray], features: list[str], species_idx: np.ndarray, moisture_class: np.ndarray
) -> pd.DataFrame:
    """Model input as float32. A missing value is an error: the models have never seen one."""
    x = np.empty((len(species_idx), len(features)), dtype=np.float32, order="F")
    for j, name in enumerate(features):
        x[:, j] = {"species_idx": species_idx, "moisture_class": moisture_class}[name] if name in _FIND_FEATURES else columns[name]
    if not np.isfinite(x).all():
        bad = [f for f, ok in zip(features, np.isfinite(x).all(axis=0)) if not ok]
        raise ValueError(f"missing values in {bad}")
    return pd.DataFrame(x, columns=features, copy=False)


def _design_for(sets: pd.DataFrame, weather: WeatherTable, features: list[str]) -> pd.DataFrame:
    row = weather.rows(sets["cell_id"].to_numpy(), sets["day"].to_numpy())
    columns = {f: weather.columns[f][row] for f in features if f not in _FIND_FEATURES}
    return _design(columns, features, sets["species_idx"].to_numpy(), sets["moisture_class"].to_numpy())


def prepare_finds(targets: pd.DataFrame) -> pd.DataFrame:
    """Target finds inside their extended season, with the keys the timing code uses.

    Needs `obs_id`, `species_slug`, `cell_id`, `moisture_class`, `event_date`, `x_utm33`, `y_utm33`.
    """
    out = targets.reset_index(drop=True).copy()
    out["species_idx"] = out["species_slug"].map(SPECIES_TO_IDX).astype(np.int64)
    date = pd.to_datetime(out["event_date"])
    out["day"] = _epoch_day(date)
    out["year"], out["doy"] = date.dt.year.astype(np.int64), date.dt.day_of_year.astype(np.int64)
    out["block20"] = _block_ids(out, 20000)
    k = out["species_idx"].to_numpy()
    keep = out["doy"].between(SEASON_START[k] - SEASON_MARGIN_DAYS, SEASON_END[k] + SEASON_MARGIN_DAYS)
    print(f"[timing_v3] {len(out):,} finds, dropped {int((~keep).sum()):,} outside the extended season")
    return out[keep].reset_index(drop=True)


def _find_rng(obs_id: object, rng_salt: int | None) -> np.random.Generator:
    key = [SEED, zlib.crc32(str(obs_id).encode()) & 0xFFFFFFFF]
    return np.random.default_rng(key if rng_salt is None else [*key, rng_salt])


def build_matched_sets(
    finds: pd.DataFrame,
    weather: WeatherTable,
    years: Sequence[int],
    rng_salt: int | None = None,
    kinds: Sequence[str] = ("week", "year"),
) -> pd.DataFrame:
    """One row per day in every matched set, the find day first. `finds` comes from `prepare_finds`.

    `years` are the years of the split: finds from other years are an error, and year sets hold only these. The draw
    depends on the find alone, so a find has the same week set whatever else is in the table.
    """
    if not finds["year"].isin(years).all():
        raise ValueError("finds from outside the years of the split")
    jan1 = {y: int(_jan1(y)) for y in years}
    parts: list[np.ndarray] = []
    position, kind = [], []
    for i, (obs_id, k, year, doy, day) in enumerate(
        finds[["obs_id", "species_idx", "year", "doy", "day"]].itertuples(index=False)
    ):
        if "week" in kinds:
            season = jan1[year] - 1 + np.arange(SEASON_START[k] - SEASON_MARGIN_DAYS, SEASON_END[k] + SEASON_MARGIN_DAYS + 1)
            others = season[(season != day) & weather.covers(season)]
            if len(others):
                drawn = _find_rng(obs_id, rng_salt).choice(others, min(N_WEEK_REFERENTS, len(others)), replace=False)
                parts.append(np.concatenate([[day], drawn]))
                position.append(i)
                kind.append(0)
        if "year" in kinds:
            # Same day number, so 29 February never comes up: every season starts after it and ends before day 366
            same_day = np.array([jan1[y] + doy - 1 for y in years if y != year], dtype=np.int64)
            same_day = same_day[weather.covers(same_day)]
            if len(same_day):
                parts.append(np.concatenate([[day], same_day]))
                position.append(i)
                kind.append(1)
    size = np.array([len(p) for p in parts])
    day = np.concatenate(parts)
    find = np.repeat(position, size)
    label = np.zeros(len(day), dtype=np.int8)
    label[np.cumsum(size) - size] = 1
    return pd.DataFrame({
        "set_id": np.repeat(np.arange(len(parts)), size),
        "year_set": np.repeat(np.array(kind) == 1, size),
        "find": find,
        "label": label,
        "species_idx": finds["species_idx"].to_numpy()[find],
        "moisture_class": finds["moisture_class"].to_numpy()[find],
        "cell_id": finds["cell_id"].to_numpy()[find],
        "find_year": finds["year"].to_numpy()[find],
        "year": day.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970,
        "day": day,
    })


def restrict_sets(sets: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """The sets that `build_matched_sets` would give for only the finds and days in `years`."""
    sub = sets[sets["find_year"].isin(years) & sets["year"].isin(years)]
    size = sub.groupby("set_id")["label"].transform("size")
    sub = sub[size > 1].reset_index(drop=True)
    sub["set_id"] = np.cumsum(sub["label"].to_numpy()) - 1  # the find day is first in its set
    return sub


# --- Conditional likelihood -----------------------------------------------------------------------


class MatchedSetLikelihood:
    """One softmax per set, with optional nuisance effects on some of the rows.

    `nuisance` is a group (species) and a level (year) per row, -1 where a row has no nuisance effect (week sets).
    """

    def __init__(self, set_id: np.ndarray, label: np.ndarray, nuisance: tuple[np.ndarray, np.ndarray] | None = None):
        set_id, label = np.asarray(set_id), np.asarray(label)
        self.starts = np.flatnonzero(np.r_[True, set_id[1:] != set_id[:-1]])
        self.row_set = np.repeat(np.arange(len(self.starts)), np.diff(np.r_[self.starts, len(set_id)]))
        self.case = np.flatnonzero(label == 1)
        if not np.array_equal(self.row_set[self.case], np.arange(len(self.starts))):
            raise ValueError("every set needs its rows together and exactly one case")
        self.n_rows = len(label)
        self.active = np.array([], dtype=np.int64)
        self.gamma = np.zeros((0, 0))
        if nuisance is not None:
            group, level = (np.asarray(a) for a in nuisance)
            self.active = np.flatnonzero(level >= 0)
            self.gamma = np.zeros((int(group.max()) + 1, max(int(level.max()), 0) + 1))
            self._code = group[self.active] * self.gamma.shape[1] + level[self.active]
            is_case = label[self.active] == 1
            self._observed = np.bincount(self._code[is_case], minlength=self.gamma.size).astype(np.float64)
            # Only these rows matter for gamma, and they form whole sets
            self._sub_starts = np.flatnonzero(np.r_[True, np.diff(self.row_set[self.active]) != 0])
            self._sub_set = np.repeat(
                np.arange(len(self._sub_starts)), np.diff(np.r_[self._sub_starts, len(self.active)])
            )

    @staticmethod
    def _log_norm(eta: np.ndarray, starts: np.ndarray, row_set: np.ndarray) -> np.ndarray:
        top = np.maximum.reduceat(eta, starts)
        return top + np.log(np.add.reduceat(np.exp(eta - top[row_set]), starts))

    def nuisance_effect(self) -> np.ndarray:
        out = np.zeros(self.n_rows)
        if len(self.active):
            out[self.active] = self.gamma.ravel()[self._code]
        return out

    def update_gamma(self, eta: np.ndarray, sweeps: int = GAMMA_SWEEPS, tol: float = 0.0) -> None:
        """Iterative scaling: gamma += log(observed / expected cases), centred within each group.

        Half a case is added to both sides, which leaves the solution where it is but keeps an empty year finite.
        """
        if not len(self.active):
            return
        eta = eta[self.active]
        for _ in range(sweeps):
            total = eta + self.gamma.ravel()[self._code]
            p = np.exp(total - self._log_norm(total, self._sub_starts, self._sub_set)[self._sub_set])
            expected = np.bincount(self._code, weights=p, minlength=self.gamma.size)
            step = np.log((self._observed + 0.5) / (expected + 0.5)).reshape(self.gamma.shape)
            step -= step.mean(axis=1, keepdims=True)
            self.gamma += step
            if np.abs(step).max() < tol:
                break

    def intercepts(self, eta: np.ndarray) -> np.ndarray:
        """Per row, the alpha that makes the set's expected number of cases exactly 1. `eta` includes gamma."""
        return -self._log_norm(eta, self.starts, self.row_set)[self.row_set]

    def log_likelihood(self, eta: np.ndarray) -> float:
        eta = eta + self.nuisance_effect()
        return float((eta + self.intercepts(eta))[self.case].sum())


class _FixedBinsRegressor(HistGradientBoostingRegressor):
    """Keeps the bin edges of the first fit when warm starting.

    scikit-learn (1.10) recomputes the edges from the sample weights on every `fit`, while the trees it already has
    still refer to the old bins. Our weights change each round, so later rounds would start from wrong predictions.
    """

    def _bin_data(self, X, sample_weight, is_training_data):  # noqa: ANN001, ANN202
        if not is_training_data:
            return super()._bin_data(X, sample_weight, is_training_data)
        if self.warm_start and self._is_fitted():
            self._bin_mapper = self._first_bin_mapper
        else:
            self._first_bin_mapper = self._bin_mapper.fit(X)
        return self._bin_mapper.transform(X)


class ConditionalPoissonHGB:
    """Boosted trees for the conditional likelihood, fitted as a Poisson model in rounds.

    With `E = exp(alpha + gamma + offset)`, the Poisson gradient for target `y / E` and weight `E` is
    `E * exp(f) - y`. When alpha is the set's exact intercept, that is the softmax probability minus `y`. Alpha and
    gamma are refreshed before each round; within a round the Poisson likelihood is a lower bound that touches the
    conditional likelihood at the start.
    """

    def __init__(self, params: dict, n_rounds: int = N_ROUNDS, trees_per_round: int = TREES_PER_ROUND, seed: int = 42):
        self.params, self.n_rounds, self.trees_per_round, self.seed = params, n_rounds, trees_per_round, seed

    def fit(
        self,
        x: pd.DataFrame,
        label: np.ndarray,
        set_id: np.ndarray,
        offset: np.ndarray | None = None,
        nuisance: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> ConditionalPoissonHGB:
        like = MatchedSetLikelihood(set_id, label, nuisance)
        offset = np.zeros(len(label)) if offset is None else np.asarray(offset, dtype=np.float64)
        y = np.asarray(label, dtype=np.float64)
        self.model_ = _FixedBinsRegressor(
            loss="poisson", warm_start=True, early_stopping=False, random_state=self.seed,
            categorical_features=[c for c in _FIND_FEATURES if c in x.columns] or None, **self.params,
        )
        self.log_likelihood_: list[float] = []  # before each round, and after the last
        self.max_iters_: list[int] = []
        f = np.zeros(len(y))
        for r in range(1, self.n_rounds + 1):
            like.update_gamma(f + offset)
            self.log_likelihood_.append(like.log_likelihood(f + offset))
            fixed = like.nuisance_effect() + offset
            e = np.exp(like.intercepts(f + fixed) + fixed)
            self.model_.set_params(max_iter=r * self.trees_per_round)
            self.model_.fit(x, y / e, sample_weight=e)
            self.max_iters_.append(self.model_.n_iter_)
            f = self.linear_predictor(x)
        like.update_gamma(f + offset)
        self.log_likelihood_.append(like.log_likelihood(f + offset))
        self.gamma_ = like.gamma
        return self

    def linear_predictor(self, x: pd.DataFrame) -> np.ndarray:
        """f(x). The Poisson model has a log link, so this is the log of its prediction."""
        return np.log(self.model_.predict(x))


# --- Two-stage model ------------------------------------------------------------------------------


def _nuisance(sets: pd.DataFrame, years: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    level = np.searchsorted(np.sort(np.asarray(years)), sets["year"].to_numpy())
    return sets["species_idx"].to_numpy(), np.where(sets["year_set"].to_numpy(), level, -1)


def _fit_stages(
    sets: pd.DataFrame, weather: WeatherTable, years: Sequence[int]
) -> tuple[ConditionalPoissonHGB, ConditionalPoissonHGB]:
    label, set_id, nuisance = sets["label"].to_numpy(), sets["set_id"].to_numpy(), _nuisance(sets, years)
    x_season = _design_for(sets, weather, TIMING_SEASON_FEATURES)
    season = ConditionalPoissonHGB(SEASON_PARAMS).fit(x_season, label, set_id, nuisance=nuisance)
    stage2 = ConditionalPoissonHGB(WEATHER_PARAMS).fit(
        _design_for(sets, weather, TIMING_WEATHER_V3_FEATURES), label, set_id,
        offset=season.linear_predictor(x_season), nuisance=nuisance,
    )
    return season, stage2


def maximise_lambda(
    g_season: np.ndarray, g_weather: np.ndarray, like: MatchedSetLikelihood, upper: float = LAMBDA_SEARCH_MAX
) -> float:
    """The lambda in [0, upper] with the highest conditional likelihood, gamma profiled out.

    The profile likelihood is concave in lambda, and with gamma at its optimum its slope is the find days'
    `g_weather` minus what the model expects. So the maximum is where that slope crosses zero.
    """

    def slope(lam: float) -> float:
        eta = g_season + lam * g_weather
        like.update_gamma(eta, sweeps=100, tol=1e-4)
        eta = eta + like.nuisance_effect()
        p = np.exp(eta + like.intercepts(eta))
        return float(g_weather[like.case].sum() - p @ g_weather)

    if slope(0.0) <= 0.0:
        return 0.0
    if slope(upper) >= 0.0:
        return upper
    return float(brentq(slope, 0.0, upper, xtol=1e-3))


def shrink_lambda(lambda_hat: np.ndarray, n_finds: np.ndarray, lambda_pool: float) -> np.ndarray:
    n = np.asarray(n_finds, dtype=np.float64)
    pulled = (n * lambda_hat + LAMBDA_SHRINK_FINDS * lambda_pool) / (n + LAMBDA_SHRINK_FINDS)
    return np.clip(pulled, 0.0, LAMBDA_MAX)


def year_folds(years: Sequence[int], n_folds: int = LAMBDA_FOLDS) -> list[list[int]]:
    """Every n-th year together, so each fold spans the whole period."""
    ordered = sorted(int(y) for y in years)
    return [ordered[i::n_folds] for i in range(n_folds)]


def _fit_lambda(sets: pd.DataFrame, weather: WeatherTable, years: Sequence[int]) -> dict:
    """Weather strength per species from predictions on years the stages have not seen.

    In a held-out fold the year sets hold only that fold's years, so no referent day was in training either.
    """
    parts = []
    for fold in year_folds(years):
        rest = [y for y in years if y not in fold]
        season, stage2 = _fit_stages(restrict_sets(sets, rest), weather, rest)
        held = restrict_sets(sets, fold)
        parts.append(held.assign(
            g_season=season.linear_predictor(_design_for(held, weather, TIMING_SEASON_FEATURES)),
            g_weather=stage2.linear_predictor(_design_for(held, weather, TIMING_WEATHER_V3_FEATURES)),
        ))
    oof = pd.concat(parts, ignore_index=True)
    oof["set_id"] = np.cumsum(oof["label"].to_numpy()) - 1

    def best(rows: pd.DataFrame) -> float:
        like = MatchedSetLikelihood(rows["set_id"].to_numpy(), rows["label"].to_numpy(), _nuisance(rows, years))
        return maximise_lambda(rows["g_season"].to_numpy(), rows["g_weather"].to_numpy(), like)

    pool = best(oof)
    n_finds = np.bincount(sets.loc[(sets["label"] == 1) & ~sets["year_set"], "species_idx"], minlength=N_SPECIES)
    raw = np.array([
        best(oof[oof["species_idx"] == k]) if (oof["species_idx"] == k).any() else pool for k in range(N_SPECIES)
    ])
    return {"pool": pool, "raw": raw, "n_finds": n_finds, "lambda": shrink_lambda(raw, n_finds, pool)}


def fit_timing(finds: pd.DataFrame, weather: WeatherTable, years: Sequence[int] = DEV_YEARS) -> dict:
    """Both stages and lambda. The result can rank days; `fit_timing_bundle` adds the "x normal" baseline."""
    sets = build_matched_sets(finds, weather, years)
    season, stage2 = _fit_stages(sets, weather, years)
    detail = _fit_lambda(sets, weather, years)
    return {
        "timing_season_model": season,
        "timing_weather_model": stage2,
        "timing_lambda": detail["lambda"],
        "timing_lambda_detail": {k: detail[k] for k in ("pool", "raw", "n_finds")},
        "timing_years": sorted(int(y) for y in years),
    }


def _season_score(model: dict, columns: dict[str, np.ndarray], species_idx: np.ndarray) -> np.ndarray:
    # Stage 1 does not know the moisture class
    return model["timing_season_model"].linear_predictor(
        _design(columns, TIMING_SEASON_FEATURES, species_idx, np.zeros(len(species_idx)))
    )


def _weather_score(
    model: dict, columns: dict[str, np.ndarray], species_idx: np.ndarray, moisture_class: np.ndarray
) -> np.ndarray:
    """`lambda_k * g_weather`, what stage 2 adds to the season score."""
    x = _design(columns, TIMING_WEATHER_V3_FEATURES, species_idx, moisture_class)
    return model["timing_lambda"][species_idx] * model["timing_weather_model"].linear_predictor(x)


# --- "x normal" -----------------------------------------------------------------------------------


def _gate(columns: dict[str, np.ndarray], species_idx: np.ndarray) -> np.ndarray:
    # The gate works on arrays for the season bounds too, so mixed species need no loop
    return physiological_season_gate(
        columns["tm_14d"], columns["frost_days_14d"], columns["snow_swe"], columns["doy"],
        SEASON_START[species_idx], SEASON_END[species_idx],
    ).astype(np.float64)


def solve_baseline(intensity: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """b in [low, high] where the mean over the last axis of `min(intensity * exp(-b), MULT_MAX)` is 1.

    The mean falls as b grows. Where 1 is out of reach inside the bracket, bisection ends at the nearest end.
    """
    low, high = (np.broadcast_to(np.asarray(v, dtype=np.float64), intensity.shape[:-1]).copy() for v in (low, high))
    for _ in range(50):
        mid = (low + high) / 2.0
        above = np.minimum(intensity * np.exp(-mid)[..., None], MULT_MAX).mean(axis=-1) > 1.0
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    return (low + high) / 2.0


def _season_intensity(model: dict, weather: WeatherTable, k: int, years: Sequence[int]) -> np.ndarray:
    """`exp(g) * gate` for species k as [class][cell][day], over its core season in `years`."""
    days = np.concatenate([_jan1(y) - 1 + np.arange(SEASON_START[k], SEASON_END[k] + 1) for y in years])
    if not weather.covers(days).all():
        raise ValueError(f"the weather table does not cover the season in all of {list(years)}")
    n_cells = len(weather.cell_ids)
    row = (np.arange(n_cells)[:, None] * weather.n_days + (days - weather.first_day)).ravel()
    columns = {c: weather.columns[c][row] for c in TIMING_WEATHER_COLUMNS}
    species = np.full(len(row), k)
    season = np.exp(_season_score(model, columns, species)) * _gate(columns, species)
    return np.stack([
        (season * np.exp(_weather_score(model, columns, species, np.full(len(row), mc)))).reshape(n_cells, len(days))
        for mc in range(N_CLASSES)
    ])


def fit_baselines(model: dict, weather: WeatherTable, years: Sequence[int] = DEV_YEARS) -> dict:
    """Per species, cell and moisture class, the b that makes an average core-season day 1.0.

    b stays within ln 3 of the species' national value, where the mean over all cells and classes is 1.
    """
    baseline = np.empty((N_SPECIES, len(weather.cell_ids), N_CLASSES))
    national = np.empty(N_SPECIES)
    stats = []
    for k, sp in enumerate(TARGET_SPECIES):
        intensity = _season_intensity(model, weather, k, years)
        national[k] = solve_baseline(intensity.reshape(1, -1), -30.0, 30.0)[0]
        b = solve_baseline(intensity, national[k] - BASELINE_CLAMP, national[k] + BASELINE_CLAMP)
        baseline[k] = b.T
        mult = np.minimum(intensity * np.exp(-b)[..., None], MULT_MAX)
        stats.append({
            "species": sp.slug,
            "season_mean": float(mult.mean()),
            "share_ge_1": float((mult >= 1.0).mean()),
            "share_ge_2": float((mult >= 2.0).mean()),
            "share_lt_0_5": float((mult < 0.5).mean()),
            "share_at_max": float((mult >= MULT_MAX).mean()),
            "share_clamped": float((np.abs(b - national[k]) > BASELINE_CLAMP - 1e-6).mean()),
        })
    return {
        "timing_baseline": baseline,
        "timing_baseline_national": national,
        "timing_cell_ids": weather.cell_ids,
        "timing_season_stats": stats,
    }


def fit_timing_bundle(
    finds: pd.DataFrame, weather: WeatherTable, normals: dict, years: Sequence[int] = DEV_YEARS
) -> dict:
    """Everything the timing grids need. `normals` are the ones `weather` was computed with."""
    model = fit_timing(finds, weather, years)
    return model | fit_baselines(model, weather, years) | {"weather_normals": normals}


def predict_multipliers(
    bundle: dict,
    weather_features_df: pd.DataFrame,
    species_idx: int | np.ndarray,
    cell_idx: np.ndarray | None,
    moisture_class: int | np.ndarray,
) -> np.ndarray:
    """Fruiting relative to an average in-season day, one value per row of the weather table.

    `species_idx` and `moisture_class` are single values or one per row. `cell_idx` is the position in
    `timing_cell_ids`; None looks it up from the table's `cell_id`.
    """
    n = len(weather_features_df)
    k = np.broadcast_to(np.asarray(species_idx, dtype=np.int64), n)
    mc = np.broadcast_to(np.asarray(moisture_class, dtype=np.int64), n)
    if cell_idx is None:
        cell_idx = pd.Index(bundle["timing_cell_ids"]).get_indexer(weather_features_df["cell_id"])
        if (cell_idx < 0).any():
            raise KeyError("weather cell without a baseline")
    columns = {c: weather_features_df[c].to_numpy(dtype=np.float32) for c in TIMING_WEATHER_COLUMNS}
    g = _season_score(bundle, columns, k) + _weather_score(bundle, columns, k, mc)
    return np.clip(np.exp(g - bundle["timing_baseline"][k, cell_idx, mc]) * _gate(columns, k), 0.0, MULT_MAX)


def multipliers(bundle: dict, weather: pd.DataFrame) -> np.ndarray:
    """[species][class][row of `weather`], the same shape as v2's function in `national_timing_export.py`."""
    return np.stack([
        np.stack([predict_multipliers(bundle, weather, k, None, mc) for mc in range(N_CLASSES)])
        for k in range(N_SPECIES)
    ])


# --- Evaluation -----------------------------------------------------------------------------------

# Scores each row of some matched sets, one array per arm. The finds are those the sets were built from.
Scorer = Callable[[pd.DataFrame, pd.DataFrame], dict[str, np.ndarray]]
# Trains on (finds, weather, years) and returns the scorer
Fitter = Callable[[pd.DataFrame, WeatherTable, Sequence[int]], Scorer]


def fit_v3_arms(finds: pd.DataFrame, weather: WeatherTable, years: Sequence[int]) -> Scorer:
    """Arms `phenology_only` (stage 1) and `full_model`, from the same fit."""
    model = fit_timing(finds, weather, years)

    def score(_: pd.DataFrame, sets: pd.DataFrame) -> dict[str, np.ndarray]:
        row = weather.rows(sets["cell_id"].to_numpy(), sets["day"].to_numpy())
        columns = {c: weather.columns[c][row] for c in TIMING_WEATHER_COLUMNS}
        k = sets["species_idx"].to_numpy()
        season = _season_score(model, columns, k)
        return {
            "phenology_only": season,
            "full_model": season + _weather_score(model, columns, k, sets["moisture_class"].to_numpy()),
        }

    return score


def v2_recipe_fitter(weather_df: pd.DataFrame) -> Fitter:
    """Arm `v2_recipe`: v2's dataset builder, features and production settings, retrained on each split.

    `weather_df` is the feature table v2 used, with v2's own normals and temperatures moved to the find's elevation.
    """
    sources = sorted(
        (set(TIMING_V2_FEATURES) - set(LAPSE_SOURCES) - set(_FIND_FEATURES)) | set(LAPSE_SOURCES.values()) | {"wx_alt"}
    )
    table = WeatherTable.from_frame(weather_df, sources)
    slim = weather_df[["cell_id", "date", *sources]]

    def fit(finds: pd.DataFrame, _: WeatherTable, years: Sequence[int]) -> Scorer:
        data = _build_case_crossover_timing_dataset(finds, slim, list(years))
        model = _fit_unweighted_gbdt(
            data[TIMING_V2_FEATURES], data["label"].to_numpy(), data["sample_weight"].to_numpy(),
            categorical_features=list(_FIND_FEATURES),
            max_iter=280, max_depth=5, max_leaf_nodes=20, min_samples_leaf=35,
        )

        def score(eval_finds: pd.DataFrame, sets: pd.DataFrame) -> dict[str, np.ndarray]:
            row = table.rows(sets["cell_id"].to_numpy(), sets["day"].to_numpy())
            x = pd.DataFrame({c: v[row] for c, v in table.columns.items()})
            x["species_idx"], x["moisture_class"] = sets["species_idx"].to_numpy(), sets["moisture_class"].to_numpy()
            elevation = eval_finds["dtm_elev"].to_numpy()[sets["find"].to_numpy()]
            cooler = 0.0065 * np.nan_to_num(elevation - x["wx_alt"].to_numpy(), nan=0.0)
            for lapse, source in LAPSE_SOURCES.items():
                x[lapse] = (x[source] - cooler).astype(np.float32)
            return {"v2_recipe": _logit(model.predict_proba(x[TIMING_V2_FEATURES])[:, 1])}

        return score

    return fit


def concordance_per_set(sets: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """Per set, the share of the other days that score below the find day. Ties count a half."""
    starts = np.flatnonzero(sets["label"].to_numpy() == 1)  # the find day is first in its set
    size = np.diff(np.r_[starts, len(sets)])
    case = np.repeat(score[starts], size)
    wins = np.add.reduceat((case > score) + 0.5 * (case == score), starts) - 0.5  # less the day against itself
    return wins / (size - 1)


def _records(finds: pd.DataFrame, sets: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per set, with each arm's concordance."""
    find = sets.loc[sets["label"] == 1, "find"].to_numpy()
    out = finds.iloc[find][["obs_id", "species_idx", "year", "block20"]].reset_index(drop=True)
    for arm, score in scores.items():
        if arm in {*out.columns, "pair", "side"}:
            raise ValueError(f"an arm cannot be called {arm!r}")
        out[arm] = concordance_per_set(sets, score)
    return out


def _score_all(fitters: Sequence[Fitter], train: pd.DataFrame, weather: WeatherTable, years: Sequence[int]) -> Scorer:
    scorers = [fit(train, weather, years) for fit in fitters]
    return lambda finds, sets: {arm: s for score in scorers for arm, s in score(finds, sets).items()}


def week_holdout_records(
    train: pd.DataFrame, train_years: Sequence[int], test: pd.DataFrame, weather: WeatherTable, fitters: Sequence[Fitter]
) -> pd.DataFrame:
    """Week concordance on finds the arms never saw: 2026, or the north for arms trained in the south."""
    test = test.reset_index(drop=True)
    sets = build_matched_sets(test, weather, sorted(test["year"].unique()), EVAL_SALT, kinds=("week",))
    return _records(test, sets, _score_all(fitters, train.reset_index(drop=True), weather, train_years)(test, sets))


def loyo_records(
    finds: pd.DataFrame, weather: WeatherTable, fitters: Sequence[Fitter], years: Sequence[int] = DEV_YEARS, n_jobs: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(week, raw year) concordance per find, one fit per left-out year.

    The raw year numbers also have the arm `later_year_wins`. It knows nothing but the reporting trend, so it is the
    floor that they must be read against.
    """

    def one(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        rest = [y for y in years if y != year]
        score = _score_all(fitters, finds[finds["year"].isin(rest)].reset_index(drop=True), weather, rest)
        test = finds[finds["year"] == year].reset_index(drop=True)
        week = build_matched_sets(test, weather, [year], EVAL_SALT, kinds=("week",))
        raw = build_matched_sets(test, weather, years, EVAL_SALT, kinds=("year",))
        trend = {"later_year_wins": raw["year"].to_numpy(dtype=np.float64)}
        return _records(test, week, score(test, week)), _records(test, raw, score(test, raw) | trend)

    done = Parallel(n_jobs=n_jobs)(delayed(one)(y) for y in years)
    return pd.concat([w for w, _ in done], ignore_index=True), pd.concat([r for _, r in done], ignore_index=True)


def balanced_year_records(
    finds: pd.DataFrame, weather: WeatherTable, fitters: Sequence[Fitter], years: Sequence[int] = DEV_YEARS, n_jobs: int = 1
) -> pd.DataFrame:
    """Each find in years a and b against the same day in the other, one fit per left-out pair of years.

    `pair` and `side` (0 for the finds in a, 1 for those in b) say how `summarise_concordance` must average them.
    """

    def one(pair: int, a: int, b: int) -> pd.DataFrame:
        rest = [y for y in years if y not in (a, b)]
        score = _score_all(fitters, finds[finds["year"].isin(rest)].reset_index(drop=True), weather, rest)
        test = finds[finds["year"].isin((a, b))].reset_index(drop=True)
        sets = build_matched_sets(test, weather, (a, b), EVAL_SALT, kinds=("year",))
        out = _records(test, sets, score(test, sets))
        return out.assign(pair=pair, side=(out["year"] == b).astype(int))

    done = Parallel(n_jobs=n_jobs)(delayed(one)(i, a, b) for i, (a, b) in enumerate(combinations(sorted(years), 2)))
    return pd.concat(done, ignore_index=True)


def _mean_of(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """[..., pair, side, arm] sums and counts to [..., arm]: mean per side, then over sides, then over pairs.

    A pair with finds on one side only is left out, since one side alone rewards guessing the later year.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        per_pair = (sums / counts).mean(axis=-2)
        ok = np.isfinite(per_pair)
        return np.where(ok, per_pair, 0.0).sum(axis=-2) / ok.sum(axis=-2)


def _median_species(per_species: np.ndarray) -> np.ndarray:
    """Median over the species axis (second to last), leaving out species without finds."""
    has = np.isfinite(per_species).any(axis=tuple(i for i in range(per_species.ndim) if i != per_species.ndim - 2))
    return np.nanmedian(per_species[..., has, :], axis=-2)


def summarise_concordance(records: pd.DataFrame, arms: Sequence[str], n_boot: int = 1000, seed: int = 42) -> dict:
    """Pooled, median-of-species, per-species and per-year concordance, with 95 % intervals and paired differences.

    The bootstrap draws whole 20 km blocks, the same ones for every arm. With `pair` and `side` columns the balanced
    average is used, in which any score that depends only on the year gets exactly 0.5.
    """
    arms = list(arms)
    balanced = "pair" in records
    pair = records["pair"].to_numpy() if balanced else np.zeros(len(records), dtype=np.int64)
    side = records["side"].to_numpy() if balanced else np.zeros(len(records), dtype=np.int64)
    block, _ = pd.factorize(records["block20"])
    shape = (block.max() + 1, N_SPECIES, pair.max() + 1, 2 if balanced else 1)
    flat = np.ravel_multi_index((block, records["species_idx"].to_numpy(), pair, side), shape)
    counts = np.bincount(flat, minlength=np.prod(shape)).reshape(shape).astype(np.float64)
    sums = np.stack(
        [np.bincount(flat, weights=records[a], minlength=np.prod(shape)).reshape(shape) for a in arms], axis=-1
    )

    def statistics(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pooled [draw][arm], per species [draw][species][arm]) for block weights [draw][block]."""
        s = np.tensordot(weights, sums, axes=1)
        n = np.tensordot(weights, counts, axes=1)[..., None]
        return _mean_of(s.sum(axis=1), n.sum(axis=1)), _mean_of(s, n)

    point_pooled, point_species = (v[0] for v in statistics(np.ones((1, shape[0]))))
    draws = np.random.default_rng(seed).multinomial(shape[0], np.full(shape[0], 1.0 / shape[0]), size=n_boot)
    chunks = [statistics(w.astype(np.float64)) for w in np.array_split(draws, max(n_boot // 100, 1))]
    boot_pooled, boot_species = (np.concatenate([c[i] for c in chunks]) for i in (0, 1))

    def interval(draw: np.ndarray) -> list[float]:
        return [float(v) for v in np.nanpercentile(draw, [2.5, 97.5])]

    def entry(contrast: np.ndarray) -> dict:
        """One arm, or a difference of two, as weights on the arms."""
        species, species_draws = point_species @ contrast, boot_species @ contrast
        return {
            "pooled": float(point_pooled @ contrast),
            "pooled_ci95": interval(boot_pooled @ contrast),
            "median_species": float(_median_species(species[:, None])[0]),
            "median_species_ci95": interval(_median_species(species_draws[..., None])[..., 0]),
            "per_species": {
                sp.slug: None if np.isnan(species[k]) else float(species[k]) for k, sp in enumerate(TARGET_SPECIES)
            },
        }

    unit = np.eye(len(arms))
    out: dict = {"n": len(records), "arms": {a: entry(unit[i]) for i, a in enumerate(arms)}, "differences": {
        f"{a} - {b}": entry(unit[i] - unit[j])
        for i, a in enumerate(arms) for j, b in enumerate(arms) if i != j
    }}
    if not balanced:
        for a in arms:
            out["arms"][a]["per_year"] = {str(y): float(v) for y, v in records.groupby("year")[a].mean().items()}
    return out
