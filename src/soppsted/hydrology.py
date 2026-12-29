"""Unified 2-layer physical soil-water bucket model & climate-relative phenology.

Runs identically on:
1. Historical daily (rr, tm) from NVE seNorge (2016-2026)
2. Live 0-9 day forecast from NVE GTS

What it adds to raw weather:
- Oudin temperature+radiation PET (photoperiod-aware at exact latitude!)
- 2-layer soil-water balance: fast humus/moss layer (20 mm) + slow root-zone buffer (120 mm)
- Snowpack accumulation & degree-day snowmelt -> snowmelt date!
- Climate-relative phenology replacing raw day-of-year so Oslo transfers cleanly to Søndeled:
  * Exact astronomic photoperiod (hours) and daily photoperiod change (min/day)
  * Relative thermal progress: `gdd_rel_normal` (cumulative GDD / cell's own annual GDD normal)
  * Days since local autumn cooling threshold (<14 C and <10 C rolling 10d mean)
  * Site-normalized anomalies: `humus_water_z`, `root_water_z`, `rr_21d_pct`
  * Prior-year summer carbon-reserve proxy (`prev_yr_summer_wb`, `prev_yr_summer_gdd`)
- The v3 timing columns (`V3_WEATHER_COLUMNS`), and climate normals frozen over 2016-2025. With frozen normals
  every column on day t depends on days <= t only, and a short live series gives the same values as the full history.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

NORMAL_REF_YEARS = (2016, 2025)

V3_WEATHER_COLUMNS = (
    "liq_26d", "liq_60d_z", "cool_trigger", "cool_trigger_lag_7_21", "host_c_6_18d",
    "mjj_tm_z", "mjj_wb_z", "jj_liq_z", "aug_liq_z", "root_min_since_jun1",
)

# PET over 13 days below this (mm) is no demand at all: `host_c_6_18d` goes to 0 instead of dividing noise by noise
MIN_HOST_PET_MM = 0.1


@dataclass(frozen=True)
class SeasonWindow:
    """A calendar window whose running mean or sum is compared with the same days in the reference years."""

    start: tuple[int, int]  # month, day
    end: tuple[int, int]
    mean: bool  # running mean, otherwise running sum
    min_sd: float

    @property
    def n_days(self) -> int:
        return (pd.Timestamp(2001, *self.end) - pd.Timestamp(2001, *self.start)).days + 1


SEASON_WINDOWS = {
    "mjj_tm": SeasonWindow((5, 1), (7, 31), mean=True, min_sd=0.5),
    "mjj_wb": SeasonWindow((5, 1), (7, 31), mean=False, min_sd=10.0),
    "jj_liq": SeasonWindow((6, 1), (7, 31), mean=False, min_sd=10.0),
    "aug_liq": SeasonWindow((8, 1), (8, 31), mean=False, min_sd=10.0),
}

# One cell's normals: the scalar names of `weather_cell_normals.json`, plus one array per day of each season window
CellNormals = dict[str, float | np.ndarray]


def astronomic_photoperiod_and_ra(lat_deg: np.ndarray, doy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact day length (hours), daily change (min/day), and extraterrestrial radiation Ra (MJ/m2/day).

    Uses FAO-56 solar geometry so Oudin PET and photoperiod work seamlessly from 58N (Søndeled) to 70N (Troms).
    """
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    doy_f = np.asarray(doy, dtype=np.float64)

    def _daylen_and_ra(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        decl = 0.409 * np.sin(2.0 * math.pi * d / 365.0 - 1.39)
        dr = 1.0 + 0.033 * np.cos(2.0 * math.pi * d / 365.0)
        cos_ws = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
        ws = np.arccos(cos_ws)
        daylen_hrs = (24.0 / math.pi) * ws
        # FAO-56 extraterrestrial radiation Ra [MJ m-2 day-1]
        gsc = 0.0820
        ra = (24.0 * 60.0 / math.pi) * gsc * dr * (
            ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws)
        )
        return daylen_hrs, np.maximum(ra, 0.0)

    dl, ra = _daylen_and_ra(doy_f)
    dl_prev, _ = _daylen_and_ra(doy_f - 1.0)
    dl_delta_min = (dl - dl_prev) * 60.0
    return dl.astype(np.float32), dl_delta_min.astype(np.float32), ra.astype(np.float32)


def run_soil_bucket_series(
    rr: np.ndarray,
    tm: np.ndarray,
    ra: np.ndarray,
    humus_cap: float = 22.0,
    root_cap: float = 120.0,
    snow_start: float = 0.0,
    humus_start: float = 0.75,
    root_start: float = 0.75,
) -> dict[str, np.ndarray]:
    """Run a deterministic daily 2-layer snow + humus + root-zone water balance model.

    Identical in hindcast and live 9-day forecast!
    - Snowpack accumulates when tm < 0 C and melts at 2.8 mm/C/day above 0 C.
    - Oudin PET (mm/day) = max(0, Ra / 2.45 * (tm + 5) / 100) when tm > -5 C.
    - Top humus/moss layer (22 mm): fills first from rain+melt, drains overflow to root zone,
      loses ~65% of actual ET first -> directly tracks surface moss/mycelium moisture!
    - Root-zone layer (120 mm): receives humus overflow, loses remaining ET + slow drainage.
    - `snow_start` (mm), `humus_start` and `root_start` (share of capacity): the state before the first day.
    """
    n = len(rr)
    rr_c = np.nan_to_num(rr, nan=0.0).astype(np.float64)
    tm_c = np.nan_to_num(tm, nan=5.0).astype(np.float64)
    ra_c = np.nan_to_num(ra, nan=15.0).astype(np.float64)

    # Oudin (2005) PET [mm/day] — proven robust across Nordic hydrological catchments
    pet = np.where(tm_c > -5.0, (ra_c / 2.45) * ((tm_c + 5.0) / 100.0), 0.0)
    pet = np.maximum(pet, 0.0)

    snow = np.zeros(n, dtype=np.float32)
    humus = np.zeros(n, dtype=np.float32)
    root = np.zeros(n, dtype=np.float32)
    aet = np.zeros(n, dtype=np.float32)
    liq_in = np.zeros(n, dtype=np.float32)

    s_cur = snow_start
    h_cur = humus_cap * humus_start
    r_cur = root_cap * root_start

    for i in range(n):
        t = tm_c[i]
        p = rr_c[i]
        if t <= 0.0:
            s_cur += p
            rain_melt = 0.0
        else:
            melt = min(s_cur, 2.8 * t)
            s_cur -= melt
            rain_melt = p + melt

        liq_in[i] = rain_melt
        # Canopy interception (~15% of small showers up to 2.0 mm in Nordic forest)
        net_in = max(0.0, rain_melt - min(2.0, 0.15 * rain_melt))

        # Humus/moss layer fills first; excess percolates to root zone
        h_cur += net_in
        perc = max(0.0, h_cur - humus_cap)
        h_cur = min(h_cur, humus_cap)

        r_cur += perc
        # Excess drains as runoff
        if r_cur > root_cap:
            r_cur = root_cap

        # Evapotranspiration suppressed under snowpack (>5 mm SWE)
        et_pot = 0.0 if s_cur > 5.0 else pet[i]
        # Humus supplies top ~65% of demand scaled by wetness
        et_h = min(h_cur, et_pot * 0.65 * (h_cur / humus_cap))
        h_cur -= et_h
        # Root zone supplies remaining demand scaled by wetness
        rem_et = max(0.0, et_pot - et_h)
        et_r = min(r_cur, rem_et * (r_cur / root_cap))
        r_cur -= et_r
        # Slow gravity drainage / baseflow from root zone when wet (>55% capacity)
        if r_cur > root_cap * 0.55:
            r_cur -= 0.04 * (r_cur - root_cap * 0.55)

        snow[i] = s_cur
        humus[i] = (h_cur / humus_cap) * 100.0  # 0..100 %
        root[i] = (r_cur / root_cap) * 100.0    # 0..100 %
        aet[i] = et_h + et_r

    return {
        "pet_oudin": pet.astype(np.float32),
        "aet_bucket": aet,
        "liq_in": liq_in,
        "snow_swe": snow,
        "humus_pct": humus,
        "root_pct": root,
    }


def _season_to_date(g: pd.DataFrame, window: SeasonWindow, daily: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(running mean or sum, day number in the window) for one cell.

    The day number is -1 before the window opens. After it closes, both stay at the last day's value until New Year.
    The value is NaN in a year where the series starts after the window opened, since the start is then unknown.
    """
    start = pd.to_datetime({"year": g["year"], "month": window.start[0], "day": window.start[1]})
    since = (g["date"] - start).dt.days
    inside = since.between(0, window.n_days - 1) & daily.notna()
    value = daily.astype(np.float64).where(inside, 0.0).groupby(g["year"], sort=False).cumsum()
    if window.mean:
        value = value / inside.groupby(g["year"], sort=False).cumsum().clip(lower=1)
    cut_off = since.groupby(g["year"], sort=False).transform("first") > 0
    return value.mask(cut_off).to_numpy(), since.clip(-1, window.n_days - 1).to_numpy()


def _window_series(g: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    daily = {"mjj_tm": g["tm"], "mjj_wb": g["liq_in"] - g["pet_oudin"], "jj_liq": g["liq_in"], "aug_liq": g["liq_in"]}
    return {name: _season_to_date(g, window, daily[name]) for name, window in SEASON_WINDOWS.items()}


def _fit_v3_normals(
    g: pd.DataFrame, windows: dict[str, tuple[np.ndarray, np.ndarray]], liq_60d: pd.Series, ref_years: tuple[int, int]
) -> CellNormals:
    """Normals for the v3 anomaly columns from the reference years this cell covers in full.

    Empty with fewer than two such years: there is then nothing to compare with.
    """
    days = g[g["year"].between(*ref_years)].groupby("year")["doy"].count()
    years = days.index[days >= 365]
    if len(years) < 2:
        return {}
    in_ref = g["year"].isin(years).to_numpy()
    autumn = liq_60d[in_ref & g["doy"].between(182, 305).to_numpy()]
    out: CellNormals = {"liq_60d_mean": float(autumn.mean()), "liq_60d_sd": max(float(autumn.std()), 10.0)}
    doy_year = g["year"].to_numpy()
    for name, window in SEASON_WINDOWS.items():
        value, day = windows[name]
        # The last day number repeats after the window has closed; the first row that has it is the window's last day
        by_year = np.stack([
            value[(doy_year == y) & (day >= 0)][: window.n_days] for y in years
        ])
        out[f"{name}_mean"] = by_year.mean(axis=0)
        out[f"{name}_sd"] = np.maximum(by_year.std(axis=0, ddof=1), window.min_sd)
    return out


def _add_v3_columns(g: pd.DataFrame, normals: CellNormals | None, ref_years: tuple[int, int]) -> None:
    """Append `V3_WEATHER_COLUMNS` to one cell's daily table, in place."""
    liq_60d = g["liq_in"].rolling(60, min_periods=1).sum()
    windows = _window_series(g)
    if normals is None:
        normals = _fit_v3_normals(g, windows, liq_60d, ref_years)

    g["liq_26d"] = g["liq_in"].rolling(26, min_periods=1).sum()
    g["liq_60d_z"] = (liq_60d - normals.get("liq_60d_mean", np.nan)) / normals.get("liq_60d_sd", np.nan)

    # Days t-28..t-15 against days t-6..t, times the humus moisture that lets a cooling start fruiting
    cooling = g["tm"].rolling(14, min_periods=1).mean().shift(15) - g["tm_7d"]
    g["cool_trigger"] = cooling.clip(lower=0.0) * g["humus_14d"]
    g["cool_trigger_lag_7_21"] = g["cool_trigger"].rolling(15, min_periods=1).mean().shift(7)

    # Transpiration the host trees managed, of what the weather asked for, days t-18..t-6
    aet = g["aet_bucket"].rolling(13, min_periods=1).sum().shift(6)
    pet = g["pet_oudin"].rolling(13, min_periods=1).sum().shift(6)
    g["host_c_6_18d"] = (aet / pet.clip(lower=MIN_HOST_PET_MM)).clip(0.0, 1.0)

    for name in SEASON_WINDOWS:
        value, day = windows[name]
        if f"{name}_mean" in normals:
            mean, sd = np.asarray(normals[f"{name}_mean"]), np.asarray(normals[f"{name}_sd"])
            z = (value - mean[day]) / sd[day]
        else:
            z = np.full(len(g), np.nan)
        g[f"{name}_z"] = np.where(day < 0, 0.0, z)

    # Before 1 June: today's value, so the column has no gap and no jump when the window opens
    june = (g["date"] >= pd.to_datetime({"year": g["year"], "month": 6, "day": 1})).to_numpy()
    since_june = g["root_pct"].where(june).groupby(g["year"], sort=False).cummin()
    cut_off = (g["doy"].groupby(g["year"], sort=False).transform("first") > 153).to_numpy()
    g["root_min_since_jun1"] = np.where(june, since_june.mask(cut_off), g["root_pct"])

    for c in V3_WEATHER_COLUMNS:
        g[c] = g[c].astype(np.float32)


def normals_by_cell(normals: Mapping) -> dict[int, CellNormals]:
    """Normals keyed by `cell_id`, from `fit_cell_weather_normals` or the contents of `weather_cell_normals.json`.

    The JSON file has no season windows, so with it the v3 anomaly columns are NaN.
    """
    if "cells" in normals:
        return {int(c["cell_id"]): c for c in normals["cells"]}
    return {int(k): v for k, v in normals.items()}


def fit_cell_weather_normals(
    weather_df: pd.DataFrame, ref_years: tuple[int, int] = NORMAL_REF_YEARS
) -> dict[int, CellNormals]:
    """Climate normals per weather cell over `ref_years` (both included), to freeze and pass on as `normals`.

    Takes raw daily weather or a table that already has the bucket features. The scalars have the names and the
    definitions (July-October mean and floored standard deviation) of `weather_cell_normals.json`.
    """
    feat = weather_df
    if not {"liq_in", "pet_oudin", "humus_14d", "root_28d", "gdd_season"} <= set(weather_df.columns):
        feat = compute_climate_relative_weather_features(weather_df)
    need = ["cell_id", "date", "year", "doy", "rr", "tm", "liq_in", "pet_oudin", "humus_14d", "root_28d", "rr_21d",
            "tm_14d", "gdd_season"]
    feat = feat[need].sort_values(["cell_id", "date"])
    n_years = ref_years[1] - ref_years[0] + 1

    out: dict[int, CellNormals] = {}
    for cid, g in feat.groupby("cell_id", sort=True):
        ref = g[g["year"].between(*ref_years)]
        days = ref.groupby("year")["doy"].count()
        if len(days) < n_years or days.min() < 365:
            raise ValueError(f"cell {cid} does not cover every day of {ref_years[0]}-{ref_years[1]}")
        autumn = ref[ref["doy"].between(182, 305)]
        cell: CellNormals = {
            "cell_gdd_normal": max(float(ref.groupby("year")["gdd_season"].max().median()), 400.0),
            "cell_annual_rr_normal": float(ref.groupby("year")["rr"].sum().median()),
        }
        for column, min_sd in (("humus_14d", 5.0), ("root_28d", 5.0), ("rr_21d", 10.0), ("tm_14d", 2.0)):
            cell[f"{column}_mean"] = float(autumn[column].mean())
            cell[f"{column}_sd"] = max(float(autumn[column].std()), min_sd)
        liq_60d = g["liq_in"].rolling(60, min_periods=1).sum()
        out[int(cid)] = cell | _fit_v3_normals(g, _window_series(g), liq_60d, ref_years)
    return out


def bucket_state(features: pd.DataFrame, day: str | pd.Timestamp) -> pd.DataFrame:
    """Snow, soil moisture and growing degree days at the end of `day`, one row per cell.

    Pass it as `initial_state` with a series that starts the day after.
    """
    rows = features[features["date"] == pd.Timestamp(day)]
    return rows.set_index("cell_id")[["date", "snow_swe", "humus_pct", "root_pct", "gdd_season"]]


def compute_hydrology_features(
    weather_df: pd.DataFrame, normals: Mapping | None = None, initial_state: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The v3 name for `compute_climate_relative_weather_features`."""
    return compute_climate_relative_weather_features(weather_df, normals=normals, initial_state=initial_state)


def compute_climate_relative_weather_features(
    weather_df: pd.DataFrame, normals: Mapping | None = None, initial_state: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute unified 2-layer soil-water bucket + climate-relative phenology per weather cell.

    Expects columns: `cell_id`, `date`, `lat`, `rr`, `tm` (and optionally `gwb_sssrel`, `gwb_eva`).
    Works identically across all of Norway and seamlessly across hindcast + 9-day forecast!

    `normals` (from `fit_cell_weather_normals`) fixes what every anomaly column is compared with. Without it the v2
    columns use the whole series, future days included, as v2 was trained; the v3 columns use the series' own
    2016-2025, and are NaN when it does not hold two full years of them.

    A series shorter than the full history needs `normals`, an `initial_state` (from `bucket_state`), a start on
    1 May or earlier, and 60 days before the first day that is used.
    """
    frozen = None if normals is None else normals_by_cell(normals)
    df = weather_df.sort_values(["cell_id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year.astype(np.int32)
    df["doy"] = df["date"].dt.dayofyear.astype(np.int32)

    # Exact latitude-aware photoperiod & solar radiation
    dl, dl_delta, ra = astronomic_photoperiod_and_ra(df["lat"].to_numpy(), df["doy"].to_numpy())
    df["photoperiod_hrs"] = dl
    df["photoperiod_delta_min"] = dl_delta
    df["_ra"] = ra

    # Run unified 2-layer soil-water bucket per cell
    bucket_cols = ["pet_oudin", "aet_bucket", "liq_in", "snow_swe", "humus_pct", "root_pct"]
    for c in bucket_cols:
        df[c] = np.nan

    # Per-cell sequential bucket + autumn threshold days + snowmelt date
    parts = []
    for cid, grp in df.groupby("cell_id", sort=False):
        g = grp.copy()
        if frozen is not None and int(cid) not in frozen:
            raise KeyError(f"no climate normals for weather cell {cid}")
        norm = None if frozen is None else frozen[int(cid)]
        state = None if initial_state is None else initial_state.loc[cid]
        if state is not None and g["date"].iloc[0] - state["date"] != pd.Timedelta(days=1):
            raise ValueError(f"cell {cid}: the state is from {state['date']}, but the series starts {g['date'].iloc[0]}")
        start = {} if state is None else {
            "snow_start": float(state["snow_swe"]),
            "humus_start": float(state["humus_pct"]) / 100.0,
            "root_start": float(state["root_pct"]) / 100.0,
        }
        res = run_soil_bucket_series(
            g["rr"].to_numpy(), g["tm"].to_numpy(), g["_ra"].to_numpy(), **start
        )
        for c, arr in res.items():
            g[c] = arr

        # Rolling weather & moisture lags
        for w in (3, 7, 14, 21, 28, 45):
            g[f"rr_{w}d"] = g["liq_in"].rolling(w, min_periods=1).sum()
        g["rr_lag14_28"] = g["rr_28d"] - g["rr_14d"]
        g["rr_lag21_45"] = g["rr_45d"] - g["rr_21d"]

        for w in (3, 7, 14, 21, 28):
            g[f"humus_{w}d"] = g["humus_pct"].rolling(w, min_periods=1).mean()
            g[f"root_{w}d"] = g["root_pct"].rolling(w, min_periods=1).mean()
        g["humus_min_14d"] = g["humus_pct"].rolling(14, min_periods=1).min()
        g["humus_change_14d"] = g["humus_7d"] - g["humus_7d"].shift(14)
        g["root_change_21d"] = g["root_7d"] - g["root_7d"].shift(21)

        for w in (14, 28):
            g[f"pet_{w}d"] = g["pet_oudin"].rolling(w, min_periods=1).sum()
            g[f"wb_{w}d"] = g[f"rr_{w}d"] - g[f"pet_{w}d"]

        # Optional NVE soil saturation benchmark if present
        if "gwb_sssrel" in g.columns:
            g["nve_sat_14d"] = g["gwb_sssrel"].rolling(14, min_periods=1).mean()
            g["nve_sat_28d"] = g["gwb_sssrel"].rolling(28, min_periods=1).mean()

        # Temperature windows, cooling shock, frost
        for w in (3, 7, 10, 14, 21):
            g[f"tm_{w}d"] = g["tm"].rolling(w, min_periods=1).mean()
        g["tm_min_7d"] = g["tm"].rolling(7, min_periods=1).min()
        g["tm_min_14d"] = g["tm"].rolling(14, min_periods=1).min()
        g["tm_drop_7v21"] = g["tm_7d"] - g["tm_14d"].shift(14)
        g["frost_days_14d"] = (g["tm"] < 0.0).astype(np.float32).rolling(14, min_periods=1).sum()
        g["cold_days_14d"] = (g["tm"] < 4.0).astype(np.float32).rolling(14, min_periods=1).sum()
        g["warm_days_14d"] = (g["tm"] > 18.0).astype(np.float32).rolling(14, min_periods=1).sum()

        # Cumulative GDD (> 5 C) within each year
        g["_gdd_day"] = np.maximum(g["tm"].fillna(0.0) - 5.0, 0.0).astype(np.float32)
        g["gdd_season"] = g.groupby("year", sort=False)["_gdd_day"].cumsum()
        if state is not None:
            g.loc[g["year"] == state["date"].year, "gdd_season"] += np.float32(state["gdd_season"])

        # Cell's own multi-year normal annual GDD (excludes incomplete forecast year if <300 days)
        yr_counts = g.groupby("year")["doy"].count()
        full_yrs = yr_counts[yr_counts >= 300].index
        if len(full_yrs) > 0:
            annual_gdd_norm = float(g[g["year"].isin(full_yrs)].groupby("year")["gdd_season"].max().median())
        else:
            annual_gdd_norm = max(float(g["gdd_season"].max()), 800.0)
        annual_gdd_norm = max(annual_gdd_norm, 400.0)
        if norm is not None:
            annual_gdd_norm = norm["cell_gdd_normal"]
        g["cell_gdd_normal"] = np.float32(annual_gdd_norm)
        g["gdd_rel_normal"] = (g["gdd_season"] / annual_gdd_norm).astype(np.float32)

        # Days since local autumn temperature thresholds (only after July 15 / DOY 196!)
        # Captures autumn onset cleanly across BOTH warm Agder coast and cool inland highlands!
        tm10 = g["tm_10d"].to_numpy()
        doy_arr = g["doy"].to_numpy()
        yr_arr = g["year"].to_numpy()
        d_below_14 = np.zeros(len(g), dtype=np.float32)
        d_below_10 = np.zeros(len(g), dtype=np.float32)
        cur_yr = -1
        c14 = 0.0
        c10 = 0.0
        for i in range(len(g)):
            if yr_arr[i] != cur_yr:
                cur_yr = yr_arr[i]
                c14 = 0.0
                c10 = 0.0
            if doy_arr[i] >= 196:
                if tm10[i] < 14.0:
                    c14 += 1.0
                if tm10[i] < 10.0:
                    c10 += 1.0
            d_below_14[i] = c14
            d_below_10[i] = c10
        g["days_autumn_below_14c"] = d_below_14
        g["days_autumn_below_10c"] = d_below_10

        # Cell-local summer/autumn moisture & rain anomalies (z-scores over Jul-Oct history)
        sa = g[(g["doy"] >= 182) & (g["doy"] <= 305)]
        if len(sa) > 30:
            h_mu, h_sd = float(sa["humus_14d"].mean()), max(float(sa["humus_14d"].std()), 5.0)
            r_mu, r_sd = float(sa["root_28d"].mean()), max(float(sa["root_28d"].std()), 5.0)
            p_mu, p_sd = float(sa["rr_21d"].mean()), max(float(sa["rr_21d"].std()), 10.0)
            t_mu, t_sd = float(sa["tm_14d"].mean()), max(float(sa["tm_14d"].std()), 2.0)
        else:
            h_mu, h_sd, r_mu, r_sd, p_mu, p_sd, t_mu, t_sd = 65.0, 18.0, 70.0, 15.0, 55.0, 30.0, 12.0, 4.0
        if norm is not None:
            h_mu, h_sd, r_mu, r_sd = (norm[k] for k in ("humus_14d_mean", "humus_14d_sd", "root_28d_mean", "root_28d_sd"))
            p_mu, p_sd, t_mu, t_sd = (norm[k] for k in ("rr_21d_mean", "rr_21d_sd", "tm_14d_mean", "tm_14d_sd"))

        g["humus_14d_z"] = ((g["humus_14d"] - h_mu) / h_sd).astype(np.float32)
        g["root_28d_z"] = ((g["root_28d"] - r_mu) / r_sd).astype(np.float32)
        g["rr_21d_z"] = ((g["rr_21d"] - p_mu) / p_sd).astype(np.float32)
        g["tm_14d_z"] = ((g["tm_14d"] - t_mu) / t_sd).astype(np.float32)

        # Prior-year summer (Jun-Aug, DOY 152-243) carbon-reserve / drought legacy!
        summer_stats = (
            g[(g["doy"] >= 152) & (g["doy"] <= 243)]
            .groupby("year")
            .agg(
                _sum_wb=("wb_28d", "mean"),
                _sum_humus=("humus_14d", "mean"),
                _sum_gdd=("_gdd_day", "sum"),
            )
        )
        # Shift by +1 year so year Y gets year Y-1's summer productivity/drought!
        prev_stats = summer_stats.copy()
        prev_stats.index = prev_stats.index + 1
        prev_stats.columns = ["prev_yr_summer_wb", "prev_yr_summer_humus", "prev_yr_summer_gdd"]
        g = g.merge(prev_stats, left_on="year", right_index=True, how="left")
        for col in ("prev_yr_summer_wb", "prev_yr_summer_humus", "prev_yr_summer_gdd"):
            g[col] = g[col].fillna(g[col].median()).astype(np.float32)

        _add_v3_columns(g, norm, NORMAL_REF_YEARS)
        g.drop(columns=["_ra", "_gdd_day"], inplace=True)
        parts.append(g)

    return pd.concat(parts, ignore_index=True)


def physiological_season_gate(
    tm_14d: np.ndarray,
    frost_days_14d: np.ndarray,
    snow_swe: np.ndarray,
    doy: np.ndarray,
    season_start_doy: int,
    season_end_doy: int,
) -> np.ndarray:
    """Biophysical dormancy gate suppressing sporocarp emergence during winter, snow, or prolonged cold.

    Leaves in-season temperatures untouched (gate = 1.0) while preventing out-of-domain tree
    extrapolation in December-April (when timing GBDT has zero training support).
    """
    t = np.asarray(tm_14d, dtype=np.float32)
    f = np.asarray(frost_days_14d, dtype=np.float32)
    sn = np.asarray(snow_swe, dtype=np.float32)
    d = np.asarray(doy, dtype=np.float32)

    # Smooth thermal ramp: 0 below 1C, ramps cleanly to 1.0 by 6C (late-autumn traktkantarell tolerates ~4-5C)
    temp_gate = np.clip((t - 1.0) / 5.0, 0.0, 1.0)
    # Snow cover gate: any persistent snowpack (>3 mm SWE) shuts down fruiting
    snow_gate = np.where(sn > 3.0, 0.02, 1.0)
    # Severe frost gate: >=6 freezing days in 14d collapses fruitbodies
    frost_gate = np.clip(1.0 - np.maximum(f - 2.0, 0.0) / 6.0, 0.05, 1.0)
    # Broad physiological calendar envelope (allows +/-25 days shift around species season for climate change/coast!)
    dist_out = np.maximum(0.0, np.maximum((season_start_doy - 25) - d, d - (season_end_doy + 25)))
    env_gate = np.exp(-0.08 * dist_out)
    return (temp_gate * snow_gate * frost_gate * env_gate).astype(np.float32)


def classify_moisture_response(
    dtw_cm: np.ndarray,
    solar_autumn: np.ndarray,
    infiltration: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each pixel to one of 4 discrete moisture-response classes (0..3).

    0 = dry_ridge    (deep water table, sunny exposure, well-drained/thin soil)
    1 = mesic_slope  (moderate water table & exposure)
    2 = moist_hollow (shallow water table or shady cool aspect)
    3 = wet_seep     (very shallow water table < 80 cm / wet spruce depression)
    """
    dtw = np.asarray(dtw_cm, dtype=np.float32)
    sol = np.asarray(solar_autumn, dtype=np.float32)
    # Handle missing DTW gracefully using solar alone
    dtw_filled = np.where(np.isnan(dtw), 250.0, dtw)
    sol_filled = np.where(np.isnan(sol), 0.95, sol)

    # Effective wetness score: higher = wetter/more shaded
    wet_idx = np.zeros_like(dtw_filled, dtype=np.int8)
    # Start as mesic (1)
    wet_idx[:] = 1
    # Dry sunny ridges: DTW > 300 cm and sunny (solar > 1.0)
    dry_mask = (dtw_filled > 300.0) & (sol_filled >= 0.98)
    if infiltration is not None:
        inf = np.asarray(infiltration, dtype=np.float32)
        dry_mask |= (dtw_filled > 220.0) & (inf <= 2.0) & (sol_filled >= 0.95)
    wet_idx[dry_mask] = 0
    # Moist hollows / shaded slopes: DTW < 160 cm OR shaded (solar < 0.85) with DTW < 260 cm
    moist_mask = (dtw_filled < 160.0) | ((sol_filled < 0.85) & (dtw_filled < 260.0))
    wet_idx[moist_mask] = 2
    # Wet seeps / bog margins: DTW < 55 cm
    wet_idx[dtw_filled < 55.0] = 3
    return wet_idx
