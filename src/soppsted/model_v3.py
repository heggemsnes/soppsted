"""Habitat v3: four arms, the validation that compares them, and gates H1-H6.

    uv run python -m soppsted.model_v3

    arm   trained on    features
    A0    v2 datasets   v2 (39)
    A1    v3 datasets   v2 (39)
    A2    v3 datasets   v2 + SR16 (55)
    A3    v3 datasets   v3 (52): SR16, without the AlphaEarth estimates of spruce and pine

Every arm uses v2's recipe: the same hyperparameters, sample weights, monotonic constraint and removal of repeated
background finds (one per observer and 128 m cell). Folds come from a hash of the block or the observer, so a record is
in the same fold in every arm, and A0 never trains on a place or an observer it is tested on.

- Differences are the median over species of the per-species AUC differences. The bootstrap draws 20 km blocks once
  per validation, and all arms and species are scored on the same draws.
- The gates are decided on 2017-2025 and written to disk before the 2026 tables are opened. 2026 can ask for a human
  review (H6), but it never changes the recommendation.
"""

from __future__ import annotations

import json
import pickle
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier

from soppsted.config import (
    DATA_END_YEAR,
    DATA_START_YEAR,
    MODELS_DIR,
    NORTH_SECTOR_LAT,
    NORTH_VALIDATION_MIN_FINDS,
    NORTH_VALIDATION_MIN_LAT,
    OUTPUT_DIR,
    PROSPECTIVE_YEAR,
    TARGET_SPECIES,
)
from soppsted.enrich_v3 import HABITAT_AEF_V3_FEATURES, HABITAT_V3_FEATURES, V2_DIR, V3_DIR
from soppsted.ingest.gbif_v2 import drop_target_species
from soppsted.model_v2 import (
    HABITAT_V2_FEATURES,
    _block_ids,
    _fit_unweighted_gbdt,
    _habitat_monotonic_constraints,
    _is_agder,
    _is_north,
    _json_safe,
    _logit,
    _top_decile_lift,
    load_v2_bundle,
)
from soppsted.sr16_stats import HABITAT_SR16_FEATURES

REPORT_PATH = OUTPUT_DIR / "norway_v3" / "habitat_report_v3.json"
ARMS_PATH = MODELS_DIR / "habitat_v3_arms.pkl"

ARM_DATA = {"A0": "v2", "A1": "v3", "A2": "v3", "A3": "v3"}
ARM_FEATURES = {
    "A0": HABITAT_V2_FEATURES,
    "A1": HABITAT_V2_FEATURES,
    "A2": HABITAT_V2_FEATURES + HABITAT_SR16_FEATURES,
    "A3": HABITAT_V3_FEATURES,
}
ARMS = tuple(ARM_DATA)
SAVED_ARMS = ("A1", "A2", "A3")
COMPARISONS = (("A3", "A0"), ("A2", "A0"), ("A1", "A0"), ("A3", "A1"), ("A2", "A1"), ("A3", "A2"))
SPECIES = tuple(s.slug for s in TARGET_SPECIES)
BACKGROUND = ""  # `species` of a background row

# What `model_v2` passes to `_fit_unweighted_gbdt` for validation and for the final habitat models
CV_PARAMS = {"max_iter": 180, "max_depth": 4, "max_leaf_nodes": 14, "min_samples_leaf": 25}
FINAL_PARAMS = {"max_iter": 200, "max_depth": 4, "max_leaf_nodes": 15, "min_samples_leaf": 25}

BLOCK_M = 20_000
N_FOLDS = 5
N_BOOT = 2_000
BOOT_SEED = 42
BOOT_CHUNK = 250  # replicates held in memory at a time
N_JOBS = 8
YEARS = tuple(range(DATA_START_YEAR, DATA_END_YEAR + 1))
AGDER_MIN_FINDS, AGDER_MIN_BACKGROUND = 15, 30  # as in `model_v2`

GATE_H1_MIN_DIFF, GATE_H1_MIN_SPECIES = 0.015, 12
GATE_H2_MIN_DIFF = 0.008
GATE_H3_MIN_ZERO_SHOT, GATE_H3_MIN_GROUPED = -0.005, 0.005
GATE_H4_MIN_DIFF = -0.005
GATE_H5_MIN_DIFF = -0.002
GATE_A1_MIN_DIFF = 0.008
H6_MIN_MEDIAN, H6_MAX_SPECIES_LOSS = -0.010, 0.020


# --- Folds and rows -------------------------------------------------------------------------------


def crc32_folds(keys: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    """The fold of a key depends on the key alone, never on which other rows are in the table."""
    return np.array([zlib.crc32(str(k).encode()) % n_folds for k in keys], dtype=np.int64)


def assert_sr16_complete(rows: pd.DataFrame) -> None:
    missing = rows[HABITAT_SR16_FEATURES].isna().sum()
    if missing.any():
        raise ValueError(f"SR16 features are missing in primary rows: {missing[missing > 0].to_dict()}")


def _first_find_per_observer_and_cell(background: pd.DataFrame) -> np.ndarray:
    """v2's guard against hotspots: one background find per observer and 128 m cell."""
    keys = pd.DataFrame({"cell": _block_ids(background, 128), "observer": background["recorded_by"].to_numpy()})
    return ~keys.duplicated().to_numpy()


def _stack(targets: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Targets and background in one table, with the columns the folds and the training need."""
    if len(drop_target_species(background)) != len(background):
        raise ValueError("The background holds target species")
    targets = targets.assign(species=targets["species_slug"].astype(str), in_recipe=True)
    background = background.assign(species=BACKGROUND, in_recipe=_first_find_per_observer_and_cell(background))
    rows = pd.concat([targets, background], ignore_index=True)
    rows["block"] = _block_ids(rows, BLOCK_M)
    rows["spatial_fold"] = crc32_folds(rows["block"].to_numpy())
    rows["observer_fold"] = crc32_folds(rows["recorded_by"].to_numpy())
    return rows


def _with_sr16(rows: pd.DataFrame, sidecar: str) -> pd.DataFrame:
    sr16 = pd.read_parquet(V3_DIR / f"{sidecar}.parquet")
    joined = rows.merge(sr16, on=["obs_id", "year"], how="left", validate="one_to_one")
    if joined["sr16_dropped"].isna().any():
        raise ValueError(f"{sidecar} does not cover every v2 row")
    return joined.assign(sr16_dropped=joined["sr16_dropped"].astype(bool))


@lru_cache(maxsize=2)
def load_rows(version: str) -> pd.DataFrame:
    """2017-2025. v3 holds only rows with SR16; v2 holds all rows, with `sr16_dropped` set on those without."""
    if version == "v3":
        targets = pd.read_parquet(V3_DIR / "targets_2017_2025_enriched.parquet")
        background = pd.read_parquet(V3_DIR / "terrestrial_bg_2017_2025_enriched.parquet")
        rows = _stack(targets[~targets["sr16_dropped"]], background[~background["sr16_dropped"]])
    else:
        targets = pd.read_parquet(V2_DIR / "targets_2017_2025_enriched.parquet")
        background = drop_target_species(pd.read_parquet(V2_DIR / "terrestrial_bg_2017_2025_enriched.parquet"))
        rows = _stack(_with_sr16(targets, "v2_targets_sr16"), _with_sr16(background, "v2_bg_sr16"))
    assert_sr16_complete(rows[~rows["sr16_dropped"]])
    if not rows["year"].between(DATA_START_YEAR, DATA_END_YEAR).all():
        raise ValueError(f"{version} holds rows outside {DATA_START_YEAR}-{DATA_END_YEAR}")
    return rows


@lru_cache(maxsize=1)
def load_rows_2026() -> pd.DataFrame:
    """Opened only after the gates are decided. Not thinned per observer and cell, as in v2's 2026 evaluation."""
    rows = _stack(
        pd.read_parquet(V3_DIR / "prospective_2026_enriched.parquet"),
        pd.read_parquet(V3_DIR / "bg_2026_enriched.parquet"),
    )
    rows = rows[~rows["sr16_dropped"]].reset_index(drop=True).assign(in_recipe=True)
    assert_sr16_complete(rows)
    if not (rows["year"] == PROSPECTIVE_YEAR).all():
        raise ValueError("The holdout holds rows from other years")
    return rows


# --- Fits -----------------------------------------------------------------------------------------


def _fit(train: pd.DataFrame, slug: str, features: list[str], params: Mapping[str, int]) -> HistGradientBoostingClassifier:
    return _fit_unweighted_gbdt(
        train[features],
        (train["species"] == slug).to_numpy().astype(int),
        train["sample_weight"].to_numpy(),
        categorical_features=["moisture_class"],
        monotonic_cst=_habitat_monotonic_constraints(features),
        **params,
    )


def _score(model: HistGradientBoostingClassifier, rows: pd.DataFrame, features: list[str]) -> np.ndarray:
    return _logit(model.predict_proba(rows[features])[:, 1])


Split = tuple[Callable[[pd.DataFrame], np.ndarray], Callable[[pd.DataFrame], np.ndarray]]


def validation_splits() -> dict[str, list[Split]]:
    """(training rows, scored rows) per fold, as rules that apply to the v2 and the v3 table alike."""
    return {
        "spatial_cv": [
            (lambda d, f=f: (d["spatial_fold"] != f).to_numpy(), lambda d, f=f: (d["spatial_fold"] == f).to_numpy())
            for f in range(N_FOLDS)
        ],
        "observer_cv": [
            (lambda d, f=f: (d["observer_fold"] != f).to_numpy(), lambda d, f=f: (d["observer_fold"] == f).to_numpy())
            for f in range(N_FOLDS)
        ],
        "loyo": [
            (lambda d, y=y: (d["year"] != y).to_numpy(), lambda d, y=y: (d["year"] == y).to_numpy()) for y in YEARS
        ],
        "agder_zero_shot": [(lambda d: ~_is_agder(d), _is_agder)],
        "north_zero_shot": [(lambda d: (d["lat"] < NORTH_SECTOR_LAT[0]).to_numpy(), _is_north)],
    }


def _validate_and_fit(arm: str, slug: str) -> dict:
    """Held-out scores for every validation, and the final model on all of 2017-2025.

    All held-out rows are scored, finds of the other species included, for the between-target diagnostic. The spatial
    fold models score the v2 rows of the same fold as well (H4).
    """
    features = ARM_FEATURES[arm]
    v3, v2 = load_rows("v3"), load_rows("v2")
    source = load_rows(ARM_DATA[arm])
    train = source[source["in_recipe"] & source["species"].isin([slug, BACKGROUND])]

    scores = {name: np.full(len(v3), np.nan) for name in validation_splits()}
    scores["home_turf_v2"] = np.full(len(v2), np.nan)
    for name, splits in validation_splits().items():
        for is_train, is_scored in splits:
            model = _fit(train[is_train(train)], slug, features, CV_PARAMS)
            held_out = is_scored(v3)
            scores[name][held_out] = _score(model, v3[held_out], features)
            if name == "spatial_cv":
                held_out = is_scored(v2)
                if "sr16_forest_share_80m" in features:
                    held_out = held_out & ~v2["sr16_dropped"].to_numpy()
                scores["home_turf_v2"][held_out] = _score(model, v2[held_out], features)

    final = _fit(train, slug, features, FINAL_PARAMS)
    background_logits = _score(final, train[train["species"] == BACKGROUND], features)
    entry = {
        "model": final,
        "features": list(features),
        "bg_logit_median": float(np.median(background_logits)),
        "bg_logit_percentiles": np.percentile(background_logits, np.linspace(0, 100, 101)).astype(np.float32),
        "n_train_pos": int((train["species"] == slug).sum()),
        "n_train_bg": int((train["species"] == BACKGROUND).sum()),
    }
    return {"scores": scores, "entry": entry}


def quantile_mapped_fallback(
    primary: np.ndarray, fallback: np.ndarray, use_fallback: np.ndarray, ref_primary: np.ndarray, ref_fallback: np.ndarray
) -> np.ndarray:
    """Primary scores, and where they are missing the primary score with the percentile the fallback model gives.

    The percentiles come from what both models give the same reference rows.
    """
    grid = np.linspace(0.0, 1.0, 1001)
    percentile = np.interp(fallback[use_fallback], np.quantile(ref_fallback, grid), grid)
    out = primary.copy()
    out[use_fallback] = np.interp(percentile, grid, np.quantile(ref_primary, grid))
    return out


# --- AUC and paired bootstrap ---------------------------------------------------------------------


def draw_block_counts(n_blocks: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """How often each block is drawn in each replicate, as replicates x blocks."""
    draws = np.random.default_rng(seed).integers(n_blocks, size=(n_boot, n_blocks))
    return np.stack([np.bincount(d, minlength=n_blocks) for d in draws])


def weighted_aucs(y: np.ndarray, scores: np.ndarray, block: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """AUC per replicate, ties counted as half. A row counts as many times as its block was drawn."""
    if np.isnan(scores).any():
        raise ValueError("A held-out row has no score")
    order = np.argsort(scores, kind="stable")
    ranked, is_pos, blk = scores[order], y[order].astype(bool), block[order]
    first = np.searchsorted(ranked, ranked[is_pos], side="left")
    last = np.searchsorted(ranked, ranked[is_pos], side="right")
    out = np.empty(len(counts))
    for start in range(0, len(counts), BOOT_CHUNK):
        w = counts[start : start + BOOT_CHUNK][:, blk].astype(np.float64)
        w_pos = w[:, is_pos]
        below = np.zeros((len(w), w.shape[1] + 1))
        np.cumsum(np.where(is_pos, 0.0, w), axis=1, out=below[:, 1:])
        wins = (w_pos * 0.5 * (below[:, first] + below[:, last])).sum(axis=1)
        pairs = w_pos.sum(axis=1) * below[:, -1]
        out[start : start + BOOT_CHUNK] = np.divide(wins, pairs, out=np.full(len(w), np.nan), where=pairs > 0)
    return out


@dataclass(frozen=True)
class Evaluation:
    """AUC per arm and species on the same rows: the point estimate, and one value per bootstrap replicate."""

    arms: tuple[str, ...]
    species: tuple[str, ...]
    point: np.ndarray  # arms x species
    boot: np.ndarray  # arms x species x replicates
    lift: np.ndarray  # arms x species
    counts: dict[str, tuple[int, int]]  # finds and background per species
    n_blocks: int

    def compare(self, a: str, b: str) -> dict:
        i, j = self.arms.index(a), self.arms.index(b)
        diff, boot = self.point[i] - self.point[j], self.boot[i] - self.boot[j]
        medians = np.nanmedian(boot, axis=0)
        return {
            "median_diff": float(np.median(diff)),
            "ci95": _ci(medians),
            "n_species_positive": int((diff > 0).sum()),
            "n_species": len(self.species),
            "diff_of_medians": float(np.median(self.point[i]) - np.median(self.point[j])),
            "per_species": {
                s: {"diff": float(diff[k]), "ci95": _ci(boot[k])} for k, s in enumerate(self.species)
            },
        }

    def summary(self) -> dict:
        return {
            "n_species": len(self.species),
            "n_blocks": self.n_blocks,
            "median_auc": {
                a: {"auc": float(np.median(self.point[i])), "ci95": _ci(np.nanmedian(self.boot[i], axis=0))}
                for i, a in enumerate(self.arms)
            },
            "comparisons": {
                f"{a}-{b}": self.compare(a, b) for a, b in COMPARISONS if a in self.arms and b in self.arms
            },
        }

    def species_entry(self, slug: str) -> dict | None:
        """None if the species has too few finds in these rows."""
        if slug not in self.species:
            return None
        k = self.species.index(slug)
        n_pos, n_bg = self.counts[slug]
        return {
            "n_pos": n_pos,
            "n_bg": n_bg,
            "arms": {
                a: {
                    "auc": float(self.point[i, k]),
                    "ci95": _ci(self.boot[i, k]),
                    "top_decile_lift": float(self.lift[i, k]),
                }
                for i, a in enumerate(self.arms)
            },
        }


def _ci(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def evaluate(
    rows: pd.DataFrame,
    scores: Mapping[str, Mapping[str, np.ndarray]],
    mask: np.ndarray,
    min_pos: int = 1,
    min_bg: int = 1,
    n_boot: int = N_BOOT,
) -> Evaluation:
    """Finds of each species against the background, among the rows in `mask`. `scores` is by arm and species."""
    species_of_row = rows["species"].to_numpy()
    blocks, block_of_row = np.unique(rows["block"].to_numpy()[mask], return_inverse=True)
    block_index = np.full(len(rows), -1)
    block_index[mask] = block_of_row
    drawn = draw_block_counts(len(blocks), n_boot)
    once = np.ones((1, len(blocks)))

    arms = tuple(scores)
    wanted = [s for s in SPECIES if s in scores[arms[0]]]
    point, boot, lift, counts = [], [], [], {}
    for slug in wanted:
        used = np.flatnonzero(mask & np.isin(species_of_row, [slug, BACKGROUND]))
        y = (species_of_row[used] == slug).astype(int)
        if y.sum() < min_pos or (y == 0).sum() < min_bg:
            continue
        counts[slug] = (int(y.sum()), int((y == 0).sum()))
        by_arm = [scores[a][slug][used] for a in arms]
        point.append([weighted_aucs(y, s, block_index[used], once)[0] for s in by_arm])
        boot.append([weighted_aucs(y, s, block_index[used], drawn) for s in by_arm])
        lift.append([_top_decile_lift(y, s) for s in by_arm])
    if not counts:
        raise ValueError("No species has enough finds in these rows")
    return Evaluation(
        arms, tuple(counts), np.array(point).T, np.array(boot).transpose(1, 0, 2), np.array(lift).T, counts, len(blocks)
    )


def between_target_aucs(rows: pd.DataFrame, scores: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    """AUC of each species against the finds of the other target species. A diagnostic, never a gate."""
    species_of_row = rows["species"].to_numpy()
    finds = np.flatnonzero(species_of_row != BACKGROUND)
    one_block, once = np.zeros(len(finds), dtype=int), np.ones((1, 1))
    return {
        arm: {
            slug: float(weighted_aucs((species_of_row[finds] == slug).astype(int), s[finds], one_block, once)[0])
            for slug, s in by_species.items()
        }
        for arm, by_species in scores.items()
    }


# --- Gates ----------------------------------------------------------------------------------------


def _verdict(passed: bool, result: Mapping, rule: str) -> dict:
    shown = ("median_diff", "ci95", "n_species_positive", "n_species")
    return {"pass": bool(passed), "rule": rule, **{k: result[k] for k in shown}}


def decide_gates(evidence: Mapping[str, Mapping[str, Mapping]]) -> dict:
    """Gates H1-H5 and the action of the decision table. `evidence` is comparisons by validation, then by arm pair.

    The table leaves three cases open, and they were settled before any result was seen:
    - H1 fails while A1 alone is good enough: "no rebuild" wins, because it has no conditions. The other row that
      matches is recorded in `a1_row_also_matches`.
    - H1 passes, H2 fails and A1 is not good enough: human review.
    - H1 and H2 pass, but H3 or H4 fails: human review.
    H4 passes only if it does so both on the rows with SR16 and on all rows with the A1 fallback.
    """
    total, sr16 = evidence["spatial_cv"]["A3-A0"], evidence["spatial_cv"]["A3-A1"]
    background, trim = evidence["spatial_cv"]["A1-A0"], evidence["spatial_cv"]["A3-A2"]

    gates = {
        "H1": _verdict(
            total["median_diff"] >= GATE_H1_MIN_DIFF
            and total["ci95"][0] > 0
            and total["n_species_positive"] >= GATE_H1_MIN_SPECIES,
            total,
            f"A3-A0 >= +{GATE_H1_MIN_DIFF}, CI above 0, at least {GATE_H1_MIN_SPECIES} species positive",
        ),
        "H2": _verdict(
            sr16["median_diff"] >= GATE_H2_MIN_DIFF and sr16["ci95"][0] > 0,
            sr16,
            f"A3-A1 >= +{GATE_H2_MIN_DIFF}, CI above 0",
        ),
    }
    for gate, validation, minimum in (
        ("H3_agder", "agder_zero_shot", GATE_H3_MIN_ZERO_SHOT),
        ("H3_north", "north_zero_shot", GATE_H3_MIN_ZERO_SHOT),
        ("H3_observer", "observer_cv", GATE_H3_MIN_GROUPED),
        ("H3_loyo", "loyo", GATE_H3_MIN_GROUPED),
        ("H4_valid_sr16", "home_turf_valid_sr16", GATE_H4_MIN_DIFF),
        ("H4_full_with_a1_fallback", "home_turf_full", GATE_H4_MIN_DIFF),
    ):
        result = evidence[validation]["A3-A0"]
        gates[gate] = _verdict(result["median_diff"] >= minimum, result, f"A3-A0 >= {minimum:+}")

    selected = "A3" if trim["median_diff"] >= GATE_H5_MIN_DIFF else "A2"
    gates["H5_selected_arm"] = {
        **_verdict(selected == "A3", trim, f"A3 if A3-A2 >= {GATE_H5_MIN_DIFF}, otherwise A2"), "arm": selected
    }

    a1_is_enough = background["median_diff"] >= GATE_A1_MIN_DIFF and background["ci95"][0] > 0
    others_pass = all(g["pass"] for name, g in gates.items() if name.startswith(("H3", "H4")))
    if not gates["H1"]["pass"]:
        action, winner = "KEEP_V2_HABITAT", None
        reason = "H1 fails: no tile rebuild, keep the v2 habitat"
    elif not gates["H2"]["pass"]:
        action, winner = ("REBUILD_WITH_A1", "A1") if a1_is_enough else ("HUMAN_REVIEW", None)
        reason = "H2 fails, " + (
            "A1-A0 passes on its own: rebuild with A1 and skip SR16" if a1_is_enough else "and A1-A0 is too small"
        )
    elif others_pass:
        action, winner = f"REBUILD_WITH_{selected}", selected
        reason = "H1-H4 pass"
    else:
        failed = [name for name, g in gates.items() if name.startswith(("H3", "H4")) and not g["pass"]]
        action, winner = "HUMAN_REVIEW", None
        reason = f"H1 and H2 pass, but {', '.join(failed)} failed"
    return {
        **gates,
        "A1_alone": _verdict(a1_is_enough, background, f"A1-A0 >= +{GATE_A1_MIN_DIFF}, CI above 0"),
        "a1_row_also_matches": bool(not gates["H1"]["pass"] and not gates["H2"]["pass"] and a1_is_enough),
        "recommended_action": action,
        "recommended_arm": winner,
        "reason": reason,
    }


def review_2026(comparison: Mapping) -> dict:
    """H6: report only. Asks for a human if the median or any one species lost too much."""
    losers = {s: d["diff"] for s, d in comparison["per_species"].items() if d["diff"] < -H6_MAX_SPECIES_LOSS}
    return {
        "review_needed": bool(comparison["median_diff"] < H6_MIN_MEDIAN or losers),
        "median_diff": comparison["median_diff"],
        "ci95": comparison["ci95"],
        "species_losing_more_than_0.02": losers,
    }


# --- Run ------------------------------------------------------------------------------------------


Scores = dict[str, dict[str, dict[str, np.ndarray]]]  # validation, arm, species


def _home_turf_with_fallback(scores: Scores, v3: pd.DataFrame, v2: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """v2's rows without SR16 get A1's percentile in the arms that need SR16, as they would on the map."""
    dropped = v2["sr16_dropped"].to_numpy()
    reference = ((v3["species"] == BACKGROUND) & v3["in_recipe"]).to_numpy()
    out = {arm: dict(by_species) for arm, by_species in scores["home_turf_v2"].items()}
    for arm in ("A2", "A3"):
        for slug, primary in out[arm].items():
            out[arm][slug] = quantile_mapped_fallback(
                primary, out["A1"][slug], dropped,
                scores["spatial_cv"][arm][slug][reference], scores["spatial_cv"]["A1"][slug][reference],
            )
    return out


def evaluate_development_years(scores: Scores, n_boot: int = N_BOOT) -> dict[str, Evaluation]:
    v3, v2 = load_rows("v3"), load_rows("v2")
    recipe, home = v3["in_recipe"].to_numpy(), v2["in_recipe"].to_numpy()
    return {
        "spatial_cv": evaluate(v3, scores["spatial_cv"], recipe, n_boot=n_boot),
        "loyo": evaluate(v3, scores["loyo"], recipe, n_boot=n_boot),
        "observer_cv": evaluate(v3, scores["observer_cv"], recipe, n_boot=n_boot),
        "agder_zero_shot": evaluate(
            v3, scores["agder_zero_shot"], recipe & _is_agder(v3), AGDER_MIN_FINDS, AGDER_MIN_BACKGROUND, n_boot
        ),
        "north_zero_shot": evaluate(
            v3, scores["north_zero_shot"], recipe & _is_north(v3), NORTH_VALIDATION_MIN_FINDS, n_boot=n_boot
        ),
        "home_turf_valid_sr16": evaluate(
            v2, scores["home_turf_v2"], home & ~v2["sr16_dropped"].to_numpy(), n_boot=n_boot
        ),
        "home_turf_full": evaluate(v2, _home_turf_with_fallback(scores, v3, v2), home, n_boot=n_boot),
        # Not a gate: does the answer depend on thinning the background per observer and cell?
        "spatial_cv_all_background": evaluate(v3, scores["spatial_cv"], np.ones(len(v3), dtype=bool), n_boot=n_boot),
    }


def _evaluate_2026(entries: dict[str, dict[str, dict]], n_boot: int = N_BOOT) -> tuple[Evaluation, dict]:
    rows = load_rows_2026()
    frozen = load_v2_bundle()["habitat_models"]
    models = {**entries, "v2_frozen": {s: frozen[s] for s in SPECIES}}
    scores = {
        arm: {slug: _score(e["model"], rows, e["features"]) for slug, e in by_species.items()}
        for arm, by_species in models.items()
    }
    result = evaluate(rows, scores, np.ones(len(rows), dtype=bool), n_boot=n_boot)
    summary = result.summary()
    for arm in ARMS:
        summary["comparisons"][f"{arm}-v2_frozen"] = result.compare(arm, "v2_frozen")
    return result, summary


def _row_counts() -> dict:
    out = {}
    for version in ("v2", "v3"):
        d = load_rows(version)
        finds, recipe = d["species"] != BACKGROUND, d["in_recipe"]
        out[version] = {
            "targets": int(finds.sum()),
            "background": int((~finds).sum()),
            "background_one_per_observer_and_cell": int((~finds & recipe).sum()),
            "targets_without_sr16": int((finds & d["sr16_dropped"]).sum()),
            "background_without_sr16": int((~finds & d["sr16_dropped"]).sum()),
            "share_with_sr16_in_evaluation": float(1 - d.loc[recipe, "sr16_dropped"].mean()),
            "blocks_20km": int(d["block"].nunique()),
        }
    return out


def _write_report(report: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPORT_PATH.with_suffix(".part")
    tmp.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(REPORT_PATH)


def _write_arms(entries: dict[str, dict[str, dict]], gates: dict) -> None:
    bundle = {
        "version": "3.0-habitat-arms",
        "train_years": [DATA_START_YEAR, DATA_END_YEAR],
        "arms": {arm: entries[arm] for arm in SAVED_ARMS},
        "features": {arm: list(ARM_FEATURES[arm]) for arm in SAVED_ARMS},
        "fallback_arm_without_sr16": "A1",
        "recommended_arm": gates["recommended_arm"],
        "recommended_action": gates["recommended_action"],
        "hyperparameters": FINAL_PARAMS,
        "sklearn_version": sklearn.__version__,
    }
    ARMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARMS_PATH.with_suffix(".part")
    with tmp.open("wb") as f:
        pickle.dump(bundle, f)
    tmp.replace(ARMS_PATH)


def _print_comparisons(name: str, summary: dict) -> None:
    aucs = "  ".join(f"{a}={v['auc']:.4f}" for a, v in summary["median_auc"].items())
    print(f"\n[{name}] {summary['n_species']} species, {summary['n_blocks']} blocks | median AUC {aucs}")
    for pair, c in summary["comparisons"].items():
        lo, hi = c["ci95"]
        print(f"  {pair:14s} {c['median_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}]  {c['n_species_positive']}/{c['n_species']}")


def run(n_boot: int = N_BOOT, n_jobs: int = N_JOBS) -> dict:
    """Fit and validate the arms, decide the gates, save everything, and only then look at 2026."""
    jobs = [(arm, slug) for arm in ARMS for slug in SPECIES]
    # One thread per fit: other work runs on this machine at the same time
    with parallel_config(backend="loky", n_jobs=n_jobs, inner_max_num_threads=1):
        results = dict(zip(jobs, Parallel(verbose=5)(delayed(_validate_and_fit)(*j) for j in jobs)))
    scores: Scores = {
        name: {arm: {s: results[arm, s]["scores"][name] for s in SPECIES} for arm in ARMS}
        for name in (*validation_splits(), "home_turf_v2")
    }
    entries = {arm: {s: results[arm, s]["entry"] for s in SPECIES} for arm in ARMS}

    evaluations = evaluate_development_years(scores, n_boot)
    summaries = {name: e.summary() for name, e in evaluations.items()}
    for name, summary in summaries.items():
        _print_comparisons(name, summary)
    gates = decide_gates({name: s["comparisons"] for name, s in summaries.items()})
    between = between_target_aucs(load_rows("v3"), scores["spatial_cv"])

    report = {
        "version": "3.0",
        "gates": gates,
        "protocol": {
            "blocks_m": BLOCK_M,
            "folds": "crc32(key) % 5, key = 20 km block or recorded_by",
            "n_boot": n_boot,
            "difference": "median over species of AUC differences; CI from paired resampling of 20 km blocks",
            "hyperparameters": {"validation": CV_PARAMS, "final": FINAL_PARAMS},
            "years": list(YEARS),
        },
        "arms": {a: {"trained_on": ARM_DATA[a], "features": list(ARM_FEATURES[a])} for a in ARMS},
        "aef_v3_features": list(HABITAT_AEF_V3_FEATURES),
        "sr16_features": list(HABITAT_SR16_FEATURES),
        "row_counts": _row_counts(),
        "validations": summaries,
        "species": {
            sp.slug: {
                "norwegian_name": sp.norwegian_name,
                "scientific_name": sp.scientific_name,
                **{name: e.species_entry(sp.slug) for name, e in evaluations.items()},
                "between_target_auc": {a: between[a][sp.slug] for a in ARMS},
            }
            for sp in TARGET_SPECIES
        },
        "between_target_median_auc": {a: float(np.median(list(between[a].values()))) for a in ARMS},
    }
    _write_report(report)
    _write_arms(entries, gates)

    holdout, summary_2026 = _evaluate_2026(entries, n_boot)
    _print_comparisons("2026", summary_2026)
    pairs = ("A3-A0", "A3-v2_frozen")
    reviews = {pair: review_2026(summary_2026["comparisons"][pair]) for pair in pairs}
    report["gates"]["H6_2026_review_needed"] = any(r["review_needed"] for r in reviews.values())
    report["gates"]["H6_2026"] = reviews
    report["validations"]["holdout_2026"] = summary_2026
    for slug, entry in report["species"].items():
        entry["holdout_2026"] = holdout.species_entry(slug)
    _write_report(report)
    return report


def main() -> None:
    # The module by its name, so the workers import it and keep its cached tables between jobs
    from soppsted import model_v3

    report = model_v3.run()
    print("\n" + json.dumps(_json_safe(report["gates"]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
