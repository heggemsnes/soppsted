"""Does the v3 timing model beat v2, and is it safe to ship? Gates T0-T4, the report and the final timing bundle.

Three arms: `phenology_only` (stage 1), `full_model` (stage 1 + lambda * weather) and `v2_recipe` (v2's own dataset
builder, features and settings). All are retrained on every split and score the same evaluation sets, which come from
another random stream than the training sets.

- Week: 9 fits that leave one year out. Raw year concordance from the same fits, next to "the later year wins".
- Year, balanced: 36 fits that leave two years out. A score that depends only on the year gets exactly 0.5.
- North: trained below 64.2 N, scored at or above 65.5 N, over the same years.
- 2026: scored last, after the gates on 2017-2025 are decided and the final model is fitted. It selects nothing.

Writes `outputs/norway_v3/timing_report_v3.json` and `outputs/models/timing_v3_bundle.pkl`.

    python -m soppsted.timing_eval_v3 [--records DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_config
from threadpoolctl import threadpool_limits

from soppsted import timing_v3 as tv
from soppsted.config import (
    MODELS_DIR,
    NORTH_SECTOR_LAT,
    NORTH_VALIDATION_MIN_FINDS,
    NORTH_VALIDATION_MIN_LAT,
    OUTPUT_DIR,
    PROCESSED_DIR,
    ROOT_DIR,
    TARGET_SPECIES,
)
from soppsted.hydrology import (
    bucket_state,
    compute_hydrology_features,
    physiological_season_gate,
)
from soppsted.model_v2 import (
    LAPSE_SOURCES,
    SPECIES_TO_IDX,
    TIMING_V2_FEATURES,
    _json_safe,
    _logit,
    load_v2_bundle,
)

DATASETS = OUTPUT_DIR / "datasets_v3"
WEATHER_FEATURES = PROCESSED_DIR / "national" / "weather" / "nve_national_features_2016_2026.parquet"  # v2's
REPORT_PATH = OUTPUT_DIR / "norway_v3" / "timing_report_v3.json"
BUNDLE_PATH = MODELS_DIR / "timing_v3_bundle.pkl"

# The habitat evaluation shares the machine, so never more than six cores: six workers with one thread, or one with six
N_JOBS = 6
N_BOOT = 2000

ARMS = ("phenology_only", "full_model", "v2_recipe")
COMPARISONS = (("full_model", "phenology_only"), ("full_model", "v2_recipe"), ("phenology_only", "v2_recipe"))
STATISTICS = ("median_species", "pooled")  # the gates are decided on the first

T1_MARGIN = 0.003
T2_GAIN = 0.020
T3_MARGIN = 0.005
T4_MEAN_TOLERANCE = 0.01
T4_MAX_SHARE_AT_CEILING = 0.01
T4_MAX_BYTE_DIFF = 1

V2_TREND_BASELINE = 0.556  # "the later year wins" on v2's own dataset
V2_BLUEPRINT_RANGES = {"share_ge_1": [0.36, 0.45], "share_ge_2": [0.01, 0.06], "share_lt_0_5": [0.26, 0.38]}
V2_DAY_STEP = 3  # v2's distribution is measured on every third day of the season

LIVE_START = "2026-05-01"
LIVE_CHECK = ("2026-08-15", "2026-10-15")

FIND_COLUMNS = [
    "obs_id", "species_slug", "cell_id", "moisture_class", "event_date", "x_utm33", "y_utm33",
    "lat", "lon", "dtm_elev", "recorded_by", "sample_weight",
]
_STATE_COLUMNS = {"lat", "rr", "tm", "humus_pct", "root_pct", "gdd_season", "snow_swe"}


# --- Records: every arm's concordance per evaluation set ------------------------------------------


def _already_fitted(scorer: tv.Scorer) -> tv.Fitter:
    return lambda finds, weather, years: scorer


def _year_only(finds: pd.DataFrame, weather: tv.WeatherTable, years: Sequence[int]) -> tv.Scorer:
    """The control for the balanced metric: later is better, whatever the weather."""
    return lambda _, sets: {"year_only": sets["year"].to_numpy(dtype=np.float64)}


def bundle_scorer(model: dict, weather: tv.WeatherTable) -> tv.Scorer:
    """Both v3 arms from a model that is already fitted."""

    def score(_: pd.DataFrame, sets: pd.DataFrame) -> dict[str, np.ndarray]:
        row = weather.rows(sets["cell_id"].to_numpy(), sets["day"].to_numpy())
        columns = {c: weather.columns[c][row] for c in tv.TIMING_WEATHER_COLUMNS}
        k = sets["species_idx"].to_numpy()
        season = tv._season_score(model, columns, k)
        return {
            "phenology_only": season,
            "full_model": season + tv._weather_score(model, columns, k, sets["moisture_class"].to_numpy()),
        }

    return score


def cross_validation_records(
    finds: pd.DataFrame, weather: tv.WeatherTable, fitters: Sequence[tv.Fitter], n_jobs: int = N_JOBS
) -> dict[str, pd.DataFrame]:
    """`week`, `year_raw`, `year_balanced`, `north_week` and `north_year_balanced` for 2017-2025."""
    out = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        out["week"], out["year_raw"] = tv.loyo_records(finds, weather, fitters, n_jobs=n_jobs)
        out["year_balanced"] = tv.balanced_year_records(finds, weather, [*fitters, _year_only], n_jobs=n_jobs)

    south = finds[finds["lat"] < NORTH_SECTOR_LAT[0]].reset_index(drop=True)
    north = finds[finds["lat"] >= NORTH_VALIDATION_MIN_LAT].reset_index(drop=True)
    fitted = _already_fitted(tv._score_all(fitters, south, weather, tv.DEV_YEARS))
    out["north_week"] = tv.week_holdout_records(south, tv.DEV_YEARS, north, weather, [fitted])
    out["north_year_balanced"] = tv.balanced_year_records(north, weather, [fitted, _year_only])
    return out


def cached_records(directory: Path | None, build: Callable[[], dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Reuse the records in `directory`. Nothing checks that they fit the current code or data, so it is opt-in."""
    if directory is None:
        return build()
    paths = sorted(directory.glob("*.parquet"))
    if paths:
        print(f"[timing_eval] Reusing records from {directory}")
        return {p.stem: pd.read_parquet(p) for p in paths}
    records = build()
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in records.items():
        frame.to_parquet(directory / f"{name}.parquet", index=False)
    return records


def summarise(
    records: pd.DataFrame, extra_arms: Sequence[str] = (), min_finds: int = 1, n_boot: int = N_BOOT
) -> dict:
    """Concordance per arm and the paired differences the gates need, without species that have under `min_finds`."""
    finds = records.drop_duplicates("obs_id")["species_idx"].value_counts()
    keep = finds.index[finds >= min_finds]
    used = records[records["species_idx"].isin(keep)].reset_index(drop=True)
    full = tv.summarise_concordance(used, [*ARMS, *extra_arms], n_boot=n_boot)
    return {
        "n_sets": full["n"],
        "n_finds": int(used["obs_id"].nunique()),
        "n_finds_per_species": {sp.slug: int(finds.get(k, 0)) for k, sp in enumerate(TARGET_SPECIES)},
        "left_out_species": [sp.slug for k, sp in enumerate(TARGET_SPECIES) if k not in keep],
        "n_blocks_20km": int(used["block20"].nunique()),
        "n_boot": n_boot,
        "arms": full["arms"],
        "differences": {f"{a} - {b}": full["differences"][f"{a} - {b}"] for a, b in COMPARISONS},
    }


def check_year_only_control(summary: dict) -> None:
    control = summary["arms"]["year_only"]
    values = [control["pooled"], control["median_species"], *control["pooled_ci95"], *control["median_species_ci95"]]
    values += [v for v in control["per_species"].values() if v is not None]
    if np.abs(np.array(values) - 0.5).max() > 1e-12:
        raise AssertionError("a year-only score must get exactly 0.5 on the balanced metric")


# --- Gates ----------------------------------------------------------------------------------------


def _by_statistic(entry: dict, passes: Callable[[float, list[float]], bool]) -> dict:
    return {
        s: {"value": entry[s], "ci95": entry[f"{s}_ci95"], "pass": bool(passes(entry[s], entry[f"{s}_ci95"]))}
        for s in STATISTICS
    }


def gate_t1(week: dict) -> dict:
    by = _by_statistic(week["differences"]["full_model - phenology_only"], lambda v, ci: v >= -T1_MARGIN)
    return {"threshold": f"full_model - phenology_only >= -{T1_MARGIN}", **by, "pass": by["median_species"]["pass"]}


def gate_t2(week: dict, arm: str = "full_model") -> dict:
    by = _by_statistic(week["differences"][f"{arm} - v2_recipe"], lambda v, ci: v >= T2_GAIN and ci[0] > 0.0)
    return {
        "threshold": f"{arm} - v2_recipe >= +{T2_GAIN:.3f}, CI lower bound > 0", **by,
        "pass": by["median_species"]["pass"],
    }


def gate_t3(year: dict, arm: str = "full_model") -> dict:
    """`arm` is the one that would ship. The claim is about that arm: its interval must stay above chance."""
    others = ("phenology_only", "v2_recipe") if arm == "full_model" else ("v2_recipe",)
    against = {
        b: _by_statistic(year["differences"][f"{arm} - {b}"], lambda v, ci: v >= -T3_MARGIN) for b in others
    }
    level = _by_statistic(year["arms"][arm], lambda v, ci: ci[0] > 0.5)
    return {
        "threshold": f"{arm} not more than {T3_MARGIN} below any of {', '.join(others)}",
        "against": against,
        "balanced_year_concordance": {
            s: {"value": v["value"], "ci95": v["ci95"], "ci_low_above_0_5": v["pass"]} for s, v in level.items()
        },
        "can_claim_year_skill_on_metode": level["median_species"]["pass"],
        "pass": all(v["median_species"]["pass"] for v in against.values()),
    }


def gate_t4(distribution: dict, parity: dict) -> dict:
    means = {slug: s["season_mean"] for slug, s in distribution["per_species"].items()}
    worst = max(means, key=lambda slug: abs(means[slug] - 1.0))
    overall = distribution["overall"]
    checks = {
        "season_mean": abs(overall["season_mean"] - 1.0) <= T4_MEAN_TOLERANCE
        and abs(means[worst] - 1.0) <= T4_MEAN_TOLERANCE,
        "share_at_ceiling": overall["share_at_max"] < T4_MAX_SHARE_AT_CEILING,
        "live_vs_hindcast": parity["max_abs_byte_diff"] <= T4_MAX_BYTE_DIFF,
    }
    return {
        "threshold": "season mean 1.00 +- 0.01 overall and per species, share at 5.5 < 1 %, live vs hindcast <= 1 byte",
        "season_mean_overall": overall["season_mean"],
        "season_mean_worst_species": {"species": worst, "season_mean": means[worst]},
        "share_at_ceiling": overall["share_at_max"],
        "max_abs_byte_diff": parity["max_abs_byte_diff"],
        "checks": {k: bool(v) for k, v in checks.items()},
        "pass": bool(all(checks.values())),
    }


ACTIONS = {
    "ship_v3_timing": "Ship v3 timing (timing_*.bin, the manifest and the report).",
    "ship_v3_timing_lambda_zero": "Ship v3 timing with lambda = 0, phenology only.",
    "keep_v2_timing": "Keep v2 timing.",
    "hold_for_human_review": "Keep v2 timing for now: the blueprint's table does not cover this outcome.",
}


def recommend(passed: dict[str, bool], phenology_beats_v2: bool) -> tuple[str, str]:
    """(action, reason) from the blueprint's decision table, section 4.3."""
    if not passed["T0"]:
        return "keep_v2_timing", "T0 fails: the fitting code does not recover a known truth, so no v3 number counts."
    if not passed["T1"]:
        if not phenology_beats_v2:
            return "keep_v2_timing", "T1 fails, and phenology alone does not pass T2."
        if not passed["T4"]:
            return "hold_for_human_review", "T1 fails and phenology alone passes T2, but its multipliers fail T4."
        return "ship_v3_timing_lambda_zero", "T1 fails: weather hurts. Phenology alone still passes T2."
    if not passed["T2"]:
        return "keep_v2_timing", "T2 fails: v3 does not beat v2 by enough."
    failed = [g for g in ("T3", "T4") if not passed[g]]
    if failed:
        return "hold_for_human_review", f"T0, T1 and T2 pass, but {' and '.join(failed)} fails."
    return "ship_v3_timing", "T0-T4 pass."


def evaluate_gates(t0: dict, week: dict, year: dict, distribution: dict, parity: dict) -> dict:
    """The gate table. `distribution` and `parity` belong to the bundle that would ship: lambda = 0 if T1 fails."""
    gates = {"T0": t0, "T1": gate_t1(week), "T2": gate_t2(week), "T3": gate_t3(year), "T4": gate_t4(distribution, parity)}
    fallback = {"T2": gate_t2(week, "phenology_only"), "T3": gate_t3(year, "phenology_only")}
    action, reason = recommend({g: v["pass"] for g, v in gates.items()}, fallback["T2"]["pass"])
    return gates | {
        "decided_on": "median over 16 species; pooled is reported next to it",
        "lambda_zero_fallback": fallback,
        "recommended_action": action,
        "recommended_action_text": f"{ACTIONS[action]} {reason}",
    }


def run_t0() -> dict:
    """The simulation tests, in their own process."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_timing_v3.py", "-q", "-s", "-p", "no:cacheprovider"],
        cwd=ROOT_DIR, capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": str(N_JOBS)}, check=False,
    )
    ran = re.findall(r"^\d+ (?:passed|failed).*$", done.stdout, flags=re.MULTILINE)
    return {
        "threshold": "the simulation tests in tests/test_timing_v3.py pass, slope 0.95-1.05",
        "simulation": re.findall(r"\[T0\] (.*)", done.stdout),
        "pytest": re.sub(r" in .*", "", ran[-1]) if ran else "did not run",
        "pass": done.returncode == 0,
    }


# --- Multipliers ----------------------------------------------------------------------------------


def _overall(per_species: dict[str, dict]) -> dict:
    """Over all cell-days, so a species counts by the length of its season."""
    days = (tv.SEASON_END - tv.SEASON_START + 1).astype(np.float64)
    keys = next(iter(per_species.values())).keys()
    return {
        k: float(np.average([per_species[sp.slug][k] for sp in TARGET_SPECIES], weights=days)) for k in keys
    }


def v3_distribution(bundle: dict) -> dict:
    """Core-season multipliers for every cell, moisture class and day in 2017-2025, from `fit_baselines`."""
    per_species = {
        s["species"]: {k: v for k, v in s.items() if k != "species"} for s in bundle["timing_season_stats"]
    }
    return {"overall": _overall(per_species), "per_species": per_species}


def v2_multipliers(bundle: dict, weather: pd.DataFrame) -> np.ndarray:
    """Fruiting relative to normal by the v2 model, float [species][class][row of `weather`]."""
    base = weather.copy()
    # The grid is per weather cell, so temperatures are at the cell's own elevation
    for lapse, source in LAPSE_SOURCES.items():
        base[lapse] = base[source]
    out = np.empty((len(TARGET_SPECIES), tv.N_CLASSES, len(base)), dtype=np.float64)
    for s, sp in enumerate(TARGET_SPECIES):
        gate = physiological_season_gate(
            base["tm_lapse_14d"].to_numpy(), base["frost_days_14d"].to_numpy(), base["snow_swe"].to_numpy(),
            base["doy"].to_numpy(), sp.season_start_doy, sp.season_end_doy,
        )
        for mc in range(tv.N_CLASSES):
            x = base.assign(species_idx=SPECIES_TO_IDX[sp.slug], moisture_class=mc)[TIMING_V2_FEATURES]
            logit = _logit(bundle["timing_model"].predict_proba(x)[:, 1])
            out[s, mc] = np.clip(np.exp(logit - bundle["in_season_baselines"][sp.slug]) * gate, 0.0, tv.MULT_MAX)
    return out


def v2_distribution(bundle: dict, weather: pd.DataFrame, step: int = V2_DAY_STEP) -> dict:
    """The same shares for the published v2 model, on every `step`-th day."""
    first, last = tv.SEASON_START.min(), tv.SEASON_END.max()
    in_season = weather["date"].dt.year.isin(tv.DEV_YEARS) & weather["doy"].between(first, last)
    rows = weather[in_season & ((weather["doy"] - first) % step == 0)].reset_index(drop=True)
    grid = v2_multipliers(bundle, rows)
    per_species = {}
    for k, sp in enumerate(TARGET_SPECIES):
        mult = grid[k][:, rows["doy"].between(tv.SEASON_START[k], tv.SEASON_END[k]).to_numpy()]
        per_species[sp.slug] = {
            "season_mean": float(mult.mean()),
            "share_ge_1": float((mult >= 1.0).mean()),
            "share_ge_2": float((mult >= 2.0).mean()),
            "share_lt_0_5": float((mult < 0.5).mean()),
            "share_at_max": float((mult >= tv.MULT_MAX).mean()),
        }
    return {"overall": _overall(per_species), "per_species": per_species, "every_nth_day": step}


def to_bytes(mult: np.ndarray) -> np.ndarray:
    """As `encode_grid` stores them, but wide enough to subtract."""
    return np.round(np.clip(mult, 0.0, 255.0 / tv.MULT_SCALE) * tv.MULT_SCALE).astype(np.int16)


def live_parity(
    bundle: dict, history: pd.DataFrame, start: str = LIVE_START, check: tuple[str, str] = LIVE_CHECK
) -> dict:
    """Largest byte difference between a short live series and the full history, in every cell and moisture class.

    `history` is the full feature table. The live side sees raw weather from `start`, the soil and snow state of the
    evening before, and the bundle's frozen normals. Nothing else.
    """
    first = pd.Timestamp(start)
    raw = history.loc[history["date"].between(first, check[1]), ["cell_id", "date", "lat", "rr", "tm"]]
    state = bucket_state(history, first - pd.Timedelta(days=1))
    live = compute_hydrology_features(raw, normals=bundle["weather_normals"], initial_state=state)

    def grid(table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        rows = table[table["date"].between(*check)].sort_values(["cell_id", "date"]).reset_index(drop=True)
        return rows[["cell_id", "date"]], to_bytes(tv.multipliers(bundle, rows))

    live_keys, live_bytes = grid(live)
    full_keys, full_bytes = grid(history)
    if not np.array_equal(live_keys["cell_id"], full_keys["cell_id"]) or not (live_keys["date"] == full_keys["date"]).all():
        raise AssertionError("live and hindcast cover different cells or days")
    diff = np.abs(live_bytes - full_bytes)
    return {
        "live_from": start,
        "checked": list(check),
        "n_cells": int(live_keys["cell_id"].nunique()),
        "n_values": int(diff.size),
        "max_abs_byte_diff": int(diff.max()),
        "n_values_that_differ": int((diff > 0).sum()),
    }


def lambda_report(model: dict) -> dict:
    """The fitted weather strengths, before any lambda = 0 fallback."""
    lam, detail = model["timing_lambda"], model["timing_lambda_detail"]
    return {
        "pool": float(detail["pool"]),
        "n_at_zero": int((lam <= 0.0).sum()),
        "n_at_max": int((lam >= tv.LAMBDA_MAX).sum()),
        "max": tv.LAMBDA_MAX,
        "median": float(np.median(lam)),
        "per_species": {
            sp.slug: {
                "lambda": float(lam[k]), "unshrunk": float(detail["raw"][k]), "n_finds": int(detail["n_finds"][k]),
            }
            for k, sp in enumerate(TARGET_SPECIES)
        },
    }


# --- Run ------------------------------------------------------------------------------------------


def load_v2_weather() -> pd.DataFrame:
    """v2's own feature table, with v2's own climate normals."""
    find_level = {"species_idx", "moisture_class"} | set(LAPSE_SOURCES)
    columns = (set(TIMING_V2_FEATURES) - find_level) | set(LAPSE_SOURCES.values())
    return pd.read_parquet(WEATHER_FEATURES, columns=sorted(columns | {"cell_id", "date", "doy", "wx_alt", "snow_swe"}))


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def run(records_dir: Path | None = None) -> dict:
    started = time.perf_counter()

    def lap(what: str) -> None:
        print(f"[timing_eval] {what} ({time.perf_counter() - started:.0f} s)", flush=True)

    finds = tv.prepare_finds(pd.read_parquet(DATASETS / "targets_2017_2025_enriched.parquet", columns=FIND_COLUMNS))
    history = pd.read_parquet(
        DATASETS / "weather_national_v3.parquet",
        columns=sorted({"cell_id", "date"} | set(tv.TIMING_WEATHER_COLUMNS) | _STATE_COLUMNS),
    )
    weather = tv.WeatherTable.from_frame(history)
    v2_weather = load_v2_weather()
    v2_fitter = tv.v2_recipe_fitter(v2_weather)
    lap("data loaded")

    records = cached_records(records_dir, lambda: cross_validation_records(finds, weather, [tv.fit_v3_arms, v2_fitter]))
    lap("cross-validation done")
    week = summarise(records["week"])
    year_raw = summarise(records["year_raw"], ["later_year_wins"])
    year = summarise(records["year_balanced"], ["year_only"])
    north_week = summarise(records["north_week"], min_finds=NORTH_VALIDATION_MIN_FINDS)
    north_year = summarise(records["north_year_balanced"], ["year_only"], min_finds=NORTH_VALIDATION_MIN_FINDS)
    check_year_only_control(year)
    check_year_only_control(north_year)
    t0 = run_t0()
    lap("bootstrap and T0 done")

    model = tv.fit_timing(finds, weather)
    ships = model if gate_t1(week)["pass"] else model | {"timing_lambda": np.zeros(tv.N_SPECIES)}
    with (DATASETS / "weather_normals_v3.pkl").open("rb") as f:
        normals = pickle.load(f)
    bundle = ships | tv.fit_baselines(ships, weather) | {
        "weather_normals": normals,
        "version": "3.0",
        "train_years": [min(tv.DEV_YEARS), max(tv.DEV_YEARS)],
        "species": [asdict(sp) for sp in TARGET_SPECIES],
        "timing_season_features": tv.TIMING_SEASON_FEATURES,
        "timing_weather_features": tv.TIMING_WEATHER_V3_FEATURES,
    }
    lap("final model and baselines fitted")
    distribution = v3_distribution(bundle)
    parity = live_parity(bundle, history)
    lap("live against hindcast done")
    distribution_v2 = v2_distribution(load_v2_bundle(), v2_weather)
    gates = evaluate_gates(t0, week, year, distribution, parity)
    _write_atomic(BUNDLE_PATH, pickle.dumps(bundle))
    lap(f"gates decided, wrote {BUNDLE_PATH.name}")

    # Only now 2026
    finds_2026 = tv.prepare_finds(pd.read_parquet(DATASETS / "prospective_2026_enriched.parquet", columns=FIND_COLUMNS))
    final_arms = [bundle_scorer(model, weather), v2_fitter(finds, weather, tv.DEV_YEARS)]
    holdout = tv.week_holdout_records(
        finds, tv.DEV_YEARS, finds_2026, weather, [_already_fitted(s) for s in final_arms]
    )
    report = {
        "version": "3.0",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "timing": {
            "arms": list(ARMS),
            "n_finds_2017_2025": len(finds),
            "loyo": {
                "week": week,
                "year_raw": year_raw | {"trend_baseline": {
                    "later_year_wins_v2_dataset": V2_TREND_BASELINE,
                    "later_year_wins_v3_dataset": year_raw["arms"]["later_year_wins"]["pooled"],
                }},
            },
            "l2yo": {"year_balanced": year},
            "north_zero_shot": {
                "train_lat_below": NORTH_SECTOR_LAT[0],
                "test_lat_from": NORTH_VALIDATION_MIN_LAT,
                "min_finds_per_species": NORTH_VALIDATION_MIN_FINDS,
                "same_years_in_training": True,
                "week": north_week,
                "year_balanced": north_year,
            },
            "holdout_2026": {
                "week": summarise(holdout, min_finds=NORTH_VALIDATION_MIN_FINDS),
                "year_concordance": None,
                "year_concordance_note": "Every other year is in the training data, so it cannot be measured fairly.",
            },
            "lambda": lambda_report(model),
            "multipliers_v3_vs_v2": {
                "v3": distribution,
                "v2": distribution_v2,
                "v2_blueprint_ranges": V2_BLUEPRINT_RANGES,
                "live_vs_hindcast": parity,
            },
        },
        "gates": gates,
    }
    text = json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
    _write_atomic(REPORT_PATH, text.encode())
    lap(f"wrote {REPORT_PATH.name}")
    return report


def print_report(report: dict) -> None:
    timing, gates = report["timing"], report["gates"]

    def line(name: str, entry: dict) -> None:
        cells = [f"{s} {entry[s]:.4f} [{entry[f'{s}_ci95'][0]:.4f}, {entry[f'{s}_ci95'][1]:.4f}]" for s in STATISTICS]
        print(f"  {name:28s} {' | '.join(cells)}")

    for title, summary in (
        ("Week, leave one year out", timing["loyo"]["week"]),
        ("Year, raw, leave one year out", timing["loyo"]["year_raw"]),
        ("Year, balanced, leave two years out", timing["l2yo"]["year_balanced"]),
        ("North, week", timing["north_zero_shot"]["week"]),
        ("North, year, balanced", timing["north_zero_shot"]["year_balanced"]),
        ("2026, week", timing["holdout_2026"]["week"]),
    ):
        print(f"\n{title} (n = {summary['n_finds']:,} finds)")
        for name, entry in (summary["arms"] | summary["differences"]).items():
            line(name, entry)
    print("\nlambda:", {k: round(v["lambda"], 2) for k, v in timing["lambda"]["per_species"].items()})
    for version in ("v3", "v2"):
        overall = timing["multipliers_v3_vs_v2"][version]["overall"]
        print(f"{version} multipliers:", {k: round(v, 4) for k, v in overall.items()})
    print("live vs hindcast:", timing["multipliers_v3_vs_v2"]["live_vs_hindcast"])
    print("\nGates:", {g: gates[g]["pass"] for g in ("T0", "T1", "T2", "T3", "T4")})
    print("Can claim year skill for full_model:", gates["T3"]["can_claim_year_skill_on_metode"])
    print(gates["recommended_action"], "-", gates["recommended_action_text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, help="save the cross-validation records here, or reuse them")
    args = parser.parse_args()
    with threadpool_limits(N_JOBS):
        print_report(run(args.records))


if __name__ == "__main__":
    main()
