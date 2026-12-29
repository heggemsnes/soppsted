"""Put the v3 release together: one frozen bundle, and one backtest report for the website.

    python -m soppsted.release_v3 bundle    # outputs/models/soppsted_v3_frozen.pkl
    python -m soppsted.release_v3 report    # outputs/norway_v3/backtest_report_v3.json, about 10 minutes

Nothing is decided here. `model_v3.py` and `timing_eval_v3.py` did the comparisons, and their gates are copied with their
own verdicts. Two of them failed by a hair and were overridden by a person. That is written next to the gates, and never
changes `pass`.

The report has every key of `backtest_report_v2.json`, so whatever reads the old one finds its way in the new one. What
v3 did not measure by v2's name is measured here, with the protocol of v2 and the models of v3.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from soppsted import model_v3 as mv
from soppsted import timing_eval_v3 as te
from soppsted import timing_v3 as tv
from soppsted.config import (
    DATA_END_YEAR,
    DATA_START_YEAR,
    MODELS_DIR,
    NATIONAL_TRAIN_BBOX,
    NORTH_SECTOR_LAT,
    NORTH_VALIDATION_MIN_FINDS,
    NORTH_VALIDATION_MIN_LAT,
    OUTPUT_DIR,
    TARGET_SPECIES,
    TRAIN_END_YEAR,
)
from soppsted.enrich_v3 import HABITAT_V3_FEATURES, V3_DIR
from soppsted.model_v2 import (
    HABITAT_BASE_FEATURES,
    HABITAT_DTW_SOIL_FEATURES,
    HABITAT_V2_FEATURES,
    _fit_unweighted_gbdt,
    _habitat_monotonic_constraints,
    _is_agder,
    _is_north,
    _json_safe,
    _score_subset,
    load_v2_bundle,
)
from soppsted.sr16_stats import MAP_YEAR

MODEL_VERSION = "v3.0"
PRIMARY_ARM, FALLBACK_ARM = "A3", "A1"
BUNDLE_PATH = MODELS_DIR / "soppsted_v3_frozen.pkl"
REPORT_PATH = OUTPUT_DIR / "norway_v3" / "backtest_report_v3.json"
V2_REPORT_PATH = OUTPUT_DIR / "backtest_report_v2.json"

OVERRIDES = {
    "H1": "Missed: the median gain is +0.0149 where +0.0150 was required in advance. Shipped anyway, by a person's "
          "decision: all 16 species improve, the interval is above zero, and H2-H5 pass.",
    "T2": "Missed: the median gain over v2 is +0.0195 where +0.0200 was required in advance. Shipped anyway, by a "
          "person's decision: 14 of 16 species improve and the interval is above zero. v3 is not better than v2 at "
          "telling good years from bad ones.",
}


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


# --- Bundle ---------------------------------------------------------------------------------------


def build_bundle() -> dict:
    with mv.ARMS_PATH.open("rb") as f:
        arms = pickle.load(f)
    with te.BUNDLE_PATH.open("rb") as f:
        timing = pickle.load(f)
    species = [asdict(s) for s in TARGET_SPECIES]
    if timing["species"] != species:
        raise RuntimeError("the timing models were trained for other species")
    if timing["timing_baseline"].shape != (len(species), len(timing["weather_normals"]), tv.N_CLASSES):
        raise RuntimeError("the baselines and the climate normals cover different weather cells")
    primary, fallback = arms["arms"][PRIMARY_ARM], arms["arms"][FALLBACK_ARM]
    for models, features in ((primary, HABITAT_V3_FEATURES), (fallback, HABITAT_V2_FEATURES)):
        if list(models) != [s.slug for s in TARGET_SPECIES] or any(m["features"] != features for m in models.values()):
            raise RuntimeError("the habitat models are not the ones expected")
    return timing | {
        "version": "3.0",
        "model_version": MODEL_VERSION,
        "map_year": MAP_YEAR,
        "train_years": [DATA_START_YEAR, DATA_END_YEAR],
        "train_bbox_wgs84": list(NATIONAL_TRAIN_BBOX),
        "species": species,
        "species_meta": species,
        "selected_arm": PRIMARY_ARM,
        "fallback_arm": FALLBACK_ARM,
        # `bg_logit_percentiles` in each entry is for diagnostics. The map uses `habitat_v3_forest_quantiles.json`
        "habitat_models": primary,
        "habitat_fallback_models": fallback,
        "habitat_features": list(HABITAT_V3_FEATURES),
        "habitat_fallback_features": list(HABITAT_V2_FEATURES),
        # v3 uses v2's host tree classifier, unchanged
        "host_classifier_metrics": load_v2_bundle()["host_classifier_metrics"],
        "sklearn_version": sklearn.__version__,
    }


def load_v3_bundle() -> dict:
    with BUNDLE_PATH.open("rb") as f:
        return pickle.load(f)


# --- Habitat --------------------------------------------------------------------------------------


def _arm(entry: dict, arm: str = PRIMARY_ARM) -> dict:
    """One arm of a species in one validation, in the shape of v2's `_score_subset`."""
    return {"n_pos": entry["n_pos"], "n_bg": entry["n_bg"], **entry["arms"][arm]}


def _tier(entry: dict) -> dict:
    return {"spatial_20km_cv_auc": entry["auc"], "ci95": entry["ci95"], "top_decile_lift": entry["top_decile_lift"]}


def _species_habitat(slug: str, published: dict) -> dict:
    """The per-species part of the report. Fits A3's validation models again, since their scores were not kept."""
    rows = mv.load_rows("v3")
    found = mv._validate_and_fit(PRIMARY_ARM, slug)["scores"]
    used = (rows["in_recipe"] & rows["species"].isin([slug, mv.BACKGROUND])).to_numpy()
    y, blocks = (rows["species"] == slug).to_numpy().astype(int), rows["block"].to_numpy()

    def subset(scores: np.ndarray, where: np.ndarray) -> dict:
        at = used & where
        return _score_subset(y[at], scores[at], blocks[at])

    # The same models as in the published comparison, or the numbers below would describe something else
    again = roc_auc_score(y[used], found["spatial_cv"][used])
    if abs(again - published["spatial_cv"]["arms"][PRIMARY_ARM]["auc"]) > 1e-9:
        raise AssertionError(f"{slug}: spatial CV gives {again}, the habitat report another AUC")

    everywhere, north = np.ones(len(rows), dtype=bool), _is_north(rows)
    train = rows[used]
    ablation = {}
    for tier, features in (
        ("terrain_geology_naturskog", HABITAT_BASE_FEATURES),
        ("plus_dtw_losmasser", HABITAT_BASE_FEATURES + HABITAT_DTW_SOIL_FEATURES),
    ):
        scores = np.full(len(rows), np.nan)
        for is_train, is_scored in mv.validation_splits()["spatial_cv"]:
            held_out = is_scored(rows)
            fold = train[is_train(train)]
            model = _fit_unweighted_gbdt(  # not `mv._fit`: the first tier has no moisture class
                fold[features], (fold["species"] == slug).astype(int).to_numpy(), fold["sample_weight"].to_numpy(),
                categorical_features=["moisture_class"] if "moisture_class" in features else None,
                monotonic_cst=_habitat_monotonic_constraints(features), **mv.CV_PARAMS,
            )
            scores[held_out] = mv._score(model, rows[held_out], features)
        ablation[tier] = _tier(subset(scores, everywhere))
    ablation["full_v2_with_alphaearth_hosts"] = _tier(_arm(published["spatial_cv"], FALLBACK_ARM))
    ablation["full_v3_with_sr16"] = _tier(_arm(published["spatial_cv"]))

    # Too few northern finds for some species. v2 left them out by the same rule
    n_north = int(y[used & north].sum())
    if n_north < NORTH_VALIDATION_MIN_FINDS:
        northern = {"n_pos": n_north, "skipped": f"fewer than {NORTH_VALIDATION_MIN_FINDS} northern finds"}
    else:
        northern = {
            "n_pos": n_north,
            "pooled_cv": subset(found["spatial_cv"], north),
            "zero_shot": _arm(published["north_zero_shot"]),
        }

    early = train["year"] <= TRAIN_END_YEAR
    late = train[~early]
    drops = permutation_importance(
        mv._fit(train[early], slug, HABITAT_V3_FEATURES, mv.CV_PARAMS), late[HABITAT_V3_FEATURES],
        (late["species"] == slug).astype(int), scoring="roc_auc", n_repeats=5, random_state=42,
    ).importances_mean
    drivers = sorted(zip(HABITAT_V3_FEATURES, drops), key=lambda d: d[1], reverse=True)[:8]

    observer = _arm(published["observer_cv"])
    return {
        "norwegian_name": published["norwegian_name"],
        "scientific_name": published["scientific_name"],
        "n_pos_2017_2025": int(y.sum()),
        "ablation": ablation,
        "observer_grouped_cv_auc": observer["auc"],
        "observer_grouped_ci95": observer["ci95"],
        "zero_shot_agder_transfer": _arm(published["agder_zero_shot"]),
        "south_of_65_5_cv": subset(found["spatial_cv"], ~north),
        "northern_norway": northern,
        "top_habitat_drivers": [{"feature": f, "auc_drop": round(float(d), 4)} for f, d in drivers if d > 0.0005],
        "spatial_cv": published["spatial_cv"],
        "loyo": published["loyo"],
        "observer_cv": published["observer_cv"],
        "top_decile_lift": published["spatial_cv"]["arms"][PRIMARY_ARM]["top_decile_lift"],
        "between_targets": published["between_target_auc"],
    }


def _habitat_summary(report: dict) -> dict:
    lift = [s["spatial_cv"]["arms"] for s in report["species"].values()]
    return {
        "selected_arm": PRIMARY_ARM,
        "fallback_arm": FALLBACK_ARM,
        "arms": report["arms"],
        "protocol": report["protocol"],
        "row_counts": report["row_counts"],
        **report["validations"],
        "top_decile_lift": {arm: float(np.median([s[arm]["top_decile_lift"] for s in lift])) for arm in lift[0]},
        "between_targets": report["between_target_median_auc"],
    }


# --- Timing ---------------------------------------------------------------------------------------


def _concordance(records: pd.DataFrame, arm: str) -> dict:
    """Raw year and week concordance of the finds in `records`, None where there are too few."""
    n = int(records["obs_id"].nunique())
    if n < NORTH_VALIDATION_MIN_FINDS:
        return {"n_finds": n, "year": None, "week": None}
    mean = records.groupby("year_set")[arm].mean()
    return {"n_finds": n, "year": float(mean[True]), "week": float(mean[False])}


def _score_sets(finds: pd.DataFrame, weather: tv.WeatherTable, scorer: tv.Scorer) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per set with each arm's concordance, all rows with each arm's score). Referents from 2017-2025."""
    finds = finds.reset_index(drop=True)
    sets = tv.build_matched_sets(finds, weather, tv.DEV_YEARS, tv.EVAL_SALT)
    scores = scorer(finds, sets)
    records = tv._records(finds, sets, scores)
    records["year_set"] = sets.loc[sets["label"] == 1, "year_set"].to_numpy()
    return records, sets.assign(**scores)


def _timing_2024_2025(finds: pd.DataFrame, weather: tv.WeatherTable) -> tuple[dict, dict, list[dict]]:
    """v2's temporal split: trained on 2017-2023, tested on 2024-2025. Returns (per species, the north, drivers)."""
    train_years = list(range(DATA_START_YEAR, TRAIN_END_YEAR + 1))
    early = finds["year"] <= TRAIN_END_YEAR
    train, test = finds[early].reset_index(drop=True), finds[~early].reset_index(drop=True)
    v2_fitter = tv.v2_recipe_fitter(te.load_v2_weather())
    model = tv.fit_timing(train, weather, train_years)
    v3, v2 = te.bundle_scorer(model, weather), v2_fitter(train, weather, train_years)
    records, rows = _score_sets(test, weather, lambda f, s: v3(f, s) | v2(f, s))

    agder = _is_agder(finds)
    without_agder = tv.fit_v3_arms(finds[~agder].reset_index(drop=True), weather, tv.DEV_YEARS)
    agder_records, _ = _score_sets(finds[agder], weather, without_agder)

    def auc(k: int, arm: str) -> float:
        of = rows[rows["species_idx"] == k]
        return float(roc_auc_score(of["label"], of[arm]))

    species = {}
    for k, sp in enumerate(TARGET_SPECIES):
        mine = records[records["species_idx"] == k]
        season, full = _concordance(mine, "phenology_only"), _concordance(mine, "full_model")
        away = _concordance(agder_records[agder_records["species_idx"] == k], "full_model")
        species[sp.slug] = {
            "in_season_auc_pheno_only": auc(k, "phenology_only"),
            "in_season_auc_full_v2": auc(k, "v2_recipe"),
            "in_season_auc_full_v3": auc(k, "full_model"),
            "year_quality_concordance_pheno": season["year"],
            "year_quality_concordance_full": full["year"],
            "week_shift_concordance_pheno": season["week"],
            "week_shift_concordance_full": full["week"],
            "zero_shot_agder_year_concordance": away["year"],
            "zero_shot_agder_week_concordance": away["week"],
        }

    in_north = records["obs_id"].isin(test.loc[_is_north(test), "obs_id"])
    north = {"all_species": _concordance(records[in_north], "full_model")} | {
        sp.slug: _concordance(records[in_north & (records["species_idx"] == k)], "full_model")
        for k, sp in enumerate(TARGET_SPECIES)
    }
    return species, north, _timing_drivers(model, weather, rows)


def _timing_drivers(model: dict, weather: tv.WeatherTable, rows: pd.DataFrame, n_repeats: int = 4) -> list[dict]:
    """How much the in-season AUC on 2024-2025 falls when one column is shuffled in both stages."""
    at = weather.rows(rows["cell_id"].to_numpy(), rows["day"].to_numpy())
    columns = {c: weather.columns[c][at] for c in tv.TIMING_WEATHER_COLUMNS}
    k, moisture, label = (rows[c].to_numpy() for c in ("species_idx", "moisture_class", "label"))

    def auc(cols: dict[str, np.ndarray], mc: np.ndarray) -> float:
        return float(roc_auc_score(label, tv._season_score(model, cols, k) + tv._weather_score(model, cols, k, mc)))

    base, rng, out = auc(columns, moisture), np.random.default_rng(42), []
    features = [f for f in dict.fromkeys(tv.TIMING_SEASON_FEATURES + tv.TIMING_WEATHER_V3_FEATURES) if f != "species_idx"]
    for f in features:
        drops = []
        for _ in range(n_repeats):
            order = rng.permutation(len(label))
            if f == "moisture_class":
                drops.append(base - auc(columns, moisture[order]))
            else:
                drops.append(base - auc(columns | {f: columns[f][order]}, moisture))
        out.append({"feature": f, "auc_drop": round(float(np.mean(drops)), 4)})
    return [d for d in sorted(out, key=lambda d: d["auc_drop"], reverse=True)[:12] if d["auc_drop"] > 0.0005]


def _northern_timing(timing: dict, later: dict) -> dict:
    """v2's section. The zero-shot numbers are those of `timing_eval_v3`, with the balanced year concordance."""
    zero_shot = timing["north_zero_shot"]
    week, year = zero_shot["week"], zero_shot["year_balanced"]

    def entry(slug: str | None) -> dict:
        w, y = week["arms"]["full_model"], year["arms"]["full_model"]
        few = slug in week["left_out_species"]
        return {
            "n_finds": week["n_finds"] if slug is None else week["n_finds_per_species"][slug],
            "year": y["pooled"] if slug is None else None if few else y["per_species"][slug],
            "week": w["pooled"] if slug is None else None if few else w["per_species"][slug],
            "year_metric": "balanced, 0.5 is chance. v2 reported the raw one",
            "trained_below_lat": NORTH_SECTOR_LAT[0],
        }

    out = {"all_species": {"zero_shot_2017_2025": entry(None), "pooled_model_2024_2025": later["all_species"]}}
    for sp in TARGET_SPECIES:
        out[sp.slug] = {"zero_shot_2017_2025": entry(sp.slug), "pooled_model_2024_2025": later[sp.slug]}
    return out


# --- 2026 -----------------------------------------------------------------------------------------


def _prospective_2026(bundle: dict, habitat: dict, timing: dict, weather: tv.WeatherTable) -> dict:
    """The holdout per species. v2's frozen model is scored on the same rows, for a fair comparison."""
    rows = mv.load_rows_2026()
    north, blocks = _is_north(rows), rows["block"].to_numpy()
    finds = tv.prepare_finds(pd.read_parquet(V3_DIR / "prospective_2026_enriched.parquet", columns=te.FIND_COLUMNS))
    finds = finds[finds["lat"] >= NORTH_VALIDATION_MIN_LAT].reset_index(drop=True)
    fitted = te._already_fitted(te.bundle_scorer(bundle, weather))
    week_north = tv.week_holdout_records(finds, tv.DEV_YEARS, finds, weather, [fitted])
    week = timing["holdout_2026"]["week"]["arms"]["full_model"]["per_species"]

    out = {}
    for k, sp in enumerate(TARGET_SPECIES):
        held = habitat["species"][sp.slug]["holdout_2026"]
        entry, v2 = _arm(held), _arm(held, "v2_frozen")
        at = north & rows["species"].isin([sp.slug, mv.BACKGROUND]).to_numpy()
        y = (rows["species"] == sp.slug).to_numpy().astype(int)
        northern: dict = {"n_pos": int(y[at].sum())}
        if northern["n_pos"] >= NORTH_VALIDATION_MIN_FINDS:
            model = bundle["habitat_models"][sp.slug]
            of = week_north[week_north["species_idx"] == k]
            northern = {
                "habitat": _score_subset(y[at], mv._score(model["model"], rows[at], model["features"]), blocks[at]),
                "timing": {"n_finds": len(of), "year": None, "week": float(of["full_model"].mean()) if len(of) else None},
            }
        out[sp.slug] = {
            "northern_norway": northern,
            "n_2026_finds": entry["n_pos"],
            "n_2026_background": entry["n_bg"],
            "habitat_auc": entry["auc"],
            "habitat_ci95": entry["ci95"],
            "habitat_top_decile_lift": entry["top_decile_lift"],
            "habitat_auc_v2_frozen": v2["auc"],
            "habitat_ci95_v2_frozen": v2["ci95"],
            "timing_year_concordance": None,
            "timing_week_concordance": week[sp.slug],
        }
    return out


# --- Report ---------------------------------------------------------------------------------------


def _record_counts(v3_rows: dict[str, pd.DataFrame]) -> dict:
    return {
        name: {
            "total": len(d),
            "north_sector_lat_ge_64_2": int((d["lat"] >= NORTH_SECTOR_LAT[0]).sum()),
            "northern_norway_lat_ge_65_5": int(_is_north(d).sum()),
            "alphaearth_missing": int(d["aef_pc1"].isna().sum()),
        }
        for name, d in v3_rows.items()
    }


def _gates(habitat: dict, timing: dict) -> dict:
    drop = ("recommended_action", "recommended_arm", "reason", "recommended_action_text", "decided_on")
    gates = {k: v for g in (habitat, timing) for k, v in g.items() if k not in drop}
    failed = {k for k, v in gates.items() if k[0] in "HT" and isinstance(v, dict) and v.get("pass") is False}
    if failed != set(OVERRIDES):
        raise RuntimeError(f"gates {sorted(failed)} failed, but the overrides are for {sorted(OVERRIDES)}")
    for name, note in OVERRIDES.items():
        gates[name] = gates[name] | {"override": True, "override_note": note}
    return gates | {
        "decided_on": "median over 16 species",
        "recommended_by_the_rules": {
            "habitat": habitat["recommended_action"], "habitat_reason": habitat["reason"],
            "timing": timing["recommended_action"], "timing_reason": timing["recommended_action_text"],
        },
        "decision": {
            "habitat": f"ship {PRIMARY_ARM}, with {FALLBACK_ARM} where SR16 has no forest",
            "timing": "ship v3",
            "overridden_gates": sorted(OVERRIDES),
        },
    }


def missing_keys(old: object, new: object, path: str = "") -> list[str]:
    """Key paths of `old` that `new` does not have. A species may lack what it has too few finds for."""
    if not isinstance(old, dict):
        return []
    if not isinstance(new, dict):
        return [path]
    return [
        p for k, v in old.items() for p in ([f"{path}.{k}"] if k not in new else missing_keys(v, new[k], f"{path}.{k}"))
    ]


def build_report(n_jobs: int = 8) -> dict:
    habitat, timing = json.loads(mv.REPORT_PATH.read_text()), json.loads(te.REPORT_PATH.read_text())
    bundle = load_v3_bundle()
    with parallel_config(backend="loky", n_jobs=n_jobs, inner_max_num_threads=1):
        parts = Parallel()(delayed(_species_habitat)(s.slug, habitat["species"][s.slug]) for s in TARGET_SPECIES)
    print("[release] habitat done", flush=True)

    columns = sorted({"cell_id", "date"} | set(tv.TIMING_WEATHER_COLUMNS))
    weather = tv.WeatherTable.from_frame(pd.read_parquet(V3_DIR / "weather_national_v3.parquet", columns=columns))
    finds = tv.prepare_finds(pd.read_parquet(V3_DIR / "targets_2017_2025_enriched.parquet", columns=te.FIND_COLUMNS))
    later, later_north, drivers = _timing_2024_2025(finds, weather)
    print("[release] timing done", flush=True)
    prospective = _prospective_2026(bundle, habitat, timing["timing"], weather)

    rows, rows_2026 = mv.load_rows("v3"), mv.load_rows_2026()
    split = {
        "targets_2017_2025": rows[rows["species"] != mv.BACKGROUND],
        "background_2017_2025": rows[rows["species"] == mv.BACKGROUND],
        "targets_2026": rows_2026[rows_2026["species"] != mv.BACKGROUND],
        "background_2026": rows_2026[rows_2026["species"] == mv.BACKGROUND],
    }
    background = split["background_2017_2025"]
    report = {
        "version": "3.0",
        "model_version": MODEL_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "extent_wgs84": list(NATIONAL_TRAIN_BBOX),
        "record_counts": _record_counts(split) | {"weather_cells": len(bundle["timing_cell_ids"])},
        "n_targets_2017_2025": len(split["targets_2017_2025"]),
        "n_terrestrial_bg_2017_2025": len(background),
        "bg_month_distribution": {str(k): int(v) for k, v in background["month"].value_counts().sort_index().items()},
        "bg_kalk_distribution_pct": {
            str(k): float(v) for k, v in
            (background["ngu_kalk"].value_counts(normalize=True).sort_index() * 100).round(1).items()
        },
        "host_classifier": bundle["host_classifier_metrics"],
        "habitat": dict(zip((s.slug for s in TARGET_SPECIES), parts, strict=True)),
        "habitat_summary": _habitat_summary(habitat),
        "timing_2024_2025": later,
        "timing_northern_norway": _northern_timing(timing["timing"], later_north),
        "top_timing_drivers": drivers,
        "timing": timing["timing"],
        "prospective_2026_note": (
            "2026 was held out of the training of v3, but v3 was designed by people who had seen how v2 did on it. It is "
            "a checked holdout and not a prospective test. Both models are scored on the same rows. Year concordance "
            "cannot be measured, since every other year is in the training data."
        ),
        "prospective_2026": prospective,
        "prospective_2026_frozen": prospective,  # v2's name for it, which the website reads
        "gates": _gates(habitat["gates"], timing["gates"]),
    }
    return _json_safe(report)


def check_superset(report: dict) -> None:
    missing = missing_keys(json.loads(V2_REPORT_PATH.read_text()), report)
    if missing:
        raise RuntimeError(f"the report lacks {len(missing)} keys that v2's has: {missing[:20]}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("bundle", "report"))
    if parser.parse_args(argv).what == "bundle":
        _write_atomic(BUNDLE_PATH, pickle.dumps(build_bundle()))
        print(f"[release] {BUNDLE_PATH.name}, {BUNDLE_PATH.stat().st_size / 1e6:.1f} MB")
        return
    report = build_report()
    _write_atomic(REPORT_PATH, json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False).encode())
    check_superset(report)
    print(f"[release] {REPORT_PATH.name}, {REPORT_PATH.stat().st_size / 1e3:.0f} KB, has every key of v2's report")


if __name__ == "__main__":
    # By its name, so the workers import it and keep the tables they have loaded
    from soppsted import release_v3

    release_v3.main()
