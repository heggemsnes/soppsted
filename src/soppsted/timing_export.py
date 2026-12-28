"""Export Soppsted v2 timing GBDT to a compact, zero-dependency JSON artifact.

Anyone can then compute the fruiting multiplier from weather alone, without scikit-learn. The file has reference
checks to test an implementation against. The website does not use it: it reads the grids that
`national_timing_export.py` makes with the same model.

    python -m soppsted.timing_export
"""

from __future__ import annotations

import json
import math
import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from soppsted.config import (
    DATA_START_YEAR,
    MODELS_DIR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROSPECTIVE_YEAR,
    REGIONS,
    TARGET_SPECIES,
)
from soppsted.model_v2 import SPECIES_TO_IDX, TIMING_V2_FEATURES, _logit


def eval_season_gate(
    tm_14d: float,
    frost_days_14d: float,
    snow_swe: float,
    doy: float,
    season_start_doy: int,
    season_end_doy: int,
) -> float:
    """Pure-Python biophysical dormancy gate matching `hydrology.py`."""
    temp_gate = min(max((tm_14d - 1.0) / 5.0, 0.0), 1.0)
    snow_gate = 0.02 if snow_swe > 3.0 else 1.0
    frost_gate = min(max(1.0 - max(frost_days_14d - 2.0, 0.0) / 6.0, 0.05), 1.0)
    dist_out = max(0.0, max((season_start_doy - 25.0) - doy, doy - (season_end_doy + 25.0)))
    env_gate = math.exp(-0.08 * dist_out)
    return temp_gate * snow_gate * frost_gate * env_gate


def eval_timing_model_json(model_dict: dict, features: Sequence[float | None]) -> float:
    """Pure-Python (zero-sklearn, zero-numpy) evaluator for exported `timing_model.json`.

    Returns the raw log-odds (logit) prediction matching `HistGradientBoostingClassifier._raw_predict`.
    """
    n_expected = len(model_dict["feature_names"])
    if len(features) != n_expected:
        raise ValueError(f"Expected {n_expected} features, got {len(features)}")

    known_masks: list[int] = model_dict.get("cat_known_masks", [0] * n_expected)
    total = float(model_dict["baseline_logit"])

    for tree in model_dict["trees"]:
        f_arr = tree["f"]
        thr_arr = tree["thr"]
        left_arr = tree["left"]
        right_arr = tree["right"]
        val_arr = tree["val"]
        miss_arr = tree["miss_left"]
        leaf_arr = tree["leaf"]
        cat_arr = tree["is_cat"]
        mask_arr = tree["cat_mask"]

        idx = 0
        while not leaf_arr[idx]:
            feat = f_arr[idx]
            raw_v = features[feat]
            if raw_v is None or math.isnan(raw_v):
                go_left = miss_arr[idx]
            elif cat_arr[idx]:
                cat_i = int(raw_v)
                if raw_v == float(cat_i) and 0 <= cat_i < 64:
                    bit = 1 << cat_i
                    if mask_arr[idx] & bit:
                        go_left = True
                    elif known_masks[feat] & bit:
                        go_left = False
                    else:
                        go_left = miss_arr[idx]
                else:
                    go_left = miss_arr[idx]
            else:
                go_left = raw_v <= thr_arr[idx]
            idx = left_arr[idx] if go_left else right_arr[idx]
        total += val_arr[idx]

    return total


def eval_timing_multiplier_json(
    model_dict: dict,
    species_slug: str,
    features: Sequence[float | None],
    doy: float,
    snow_swe: float,
    tm_14d: float,
    frost_days_14d: float,
) -> tuple[float, float, float]:
    """Evaluate `(logit, gate, relative_multiplier)` purely from `timing_model.json`."""
    logit = eval_timing_model_json(model_dict, features)
    sp_meta = next(m for m in model_dict["species_meta"] if m["slug"] == species_slug)
    gate = eval_season_gate(
        tm_14d=tm_14d,
        frost_days_14d=frost_days_14d,
        snow_swe=snow_swe,
        doy=doy,
        season_start_doy=int(sp_meta["season_start_doy"]),
        season_end_doy=int(sp_meta["season_end_doy"]),
    )
    base_g = float(model_dict["in_season_baselines"][species_slug])
    mult = min(max(math.exp(logit - base_g) * gate, 0.0), 5.5)
    return logit, gate, mult


def _extract_preprocessor_maps(tm, n_features: int) -> tuple[list[int], dict[int, list[int]], list[int]]:
    """Map sklearn HistGradientBoosting internal preprocessed columns back to original feature indices.

    `HistGradientBoostingClassifier` with `categorical_features` inserts a `ColumnTransformer`
    that places encoded categorical columns first (0..k-1) followed by numerical columns (k..n-1).
    We invert this permutation so exported tree nodes index `TIMING_V2_FEATURES` directly.
    """
    if tm._preprocessor is None:
        return list(range(n_features)), {}, [0] * n_features

    pre_to_orig: list[int] = []
    # Map original feature index -> list of integer category values corresponding to ordinal codes 0..K-1
    orig_cat_values: dict[int, list[int]] = {}
    cat_known_masks = [0] * n_features

    for name, trans, cols in tm._preprocessor.transformers_:
        if name == "remainder":
            continue
        col_indices = np.where(cols)[0].tolist()
        pre_to_orig.extend(col_indices)
        if name == "encoder" and hasattr(trans, "categories_"):
            for orig_idx, cats in zip(col_indices, trans.categories_):
                cat_ints = [int(c) for c in cats]
                if any(c < 0 or c >= 64 for c in cat_ints):
                    raise ValueError(
                        f"Categorical feature {orig_idx} has category outside [0, 63]: {cat_ints}"
                    )
                orig_cat_values[orig_idx] = cat_ints
                mask = 0
                for c in cat_ints:
                    mask |= 1 << c
                cat_known_masks[orig_idx] = mask

    if len(pre_to_orig) != n_features:
        raise ValueError(f"Preprocessor mapped {len(pre_to_orig)} columns, expected {n_features}")

    return pre_to_orig, orig_cat_values, cat_known_masks


def _bitset_to_raw_mask(bitset_words: np.ndarray, cat_values: list[int]) -> int:
    """Convert sklearn's 8xuint32 encoded-category bitset to a raw-category u64 bitmask."""
    if any(int(w) != 0 for w in bitset_words[2:]):
        raise ValueError(f"Categorical bitset uses categories >= 64: {bitset_words.tolist()}")
    encoded_mask = int(bitset_words[0]) | (int(bitset_words[1]) << 32)
    raw_mask = 0
    for enc_code, raw_cat in enumerate(cat_values):
        if (encoded_mask >> enc_code) & 1:
            raw_mask |= 1 << raw_cat
    return raw_mask


def _select_central_cell_weather(wx_nat: pd.DataFrame, region_name: str) -> pd.DataFrame:
    """Select the central NVE weather cell closest to a region's UTM33 midpoint."""
    reg = REGIONS[region_name]
    reg_cells = wx_nat[
        (wx_nat["wx_x"] >= reg.xmin - 12000)
        & (wx_nat["wx_x"] <= reg.xmax + 12000)
        & (wx_nat["wx_y"] >= reg.ymin - 12000)
        & (wx_nat["wx_y"] <= reg.ymax + 12000)
    ]
    cx = (reg.xmin + reg.xmax) / 2.0
    cy = (reg.ymin + reg.ymax) / 2.0
    uniq_c = reg_cells[["cell_id", "wx_x", "wx_y"]].drop_duplicates()
    best_cid = int(uniq_c.iloc[np.argmin((uniq_c["wx_x"] - cx) ** 2 + (uniq_c["wx_y"] - cy) ** 2)]["cell_id"])
    return wx_nat[wx_nat["cell_id"] == best_cid].sort_values("date").reset_index(drop=True)


def _cell_normals(g: pd.DataFrame) -> dict[str, float]:
    """Multi-year Jul-Oct z-score normals & annual GDD normal for one weather cell.

    Same definitions and minimum standard deviations as `compute_climate_relative_weather_features`.
    """
    sa = g[(g["doy"] >= 182) & (g["doy"] <= 305)]
    return {
        "cell_gdd_normal": float(g["cell_gdd_normal"].iloc[0]),
        "humus_14d_mean": float(sa["humus_14d"].mean()),
        "humus_14d_sd": max(float(sa["humus_14d"].std()), 5.0),
        "root_28d_mean": float(sa["root_28d"].mean()),
        "root_28d_sd": max(float(sa["root_28d"].std()), 5.0),
        "rr_21d_mean": float(sa["rr_21d"].mean()),
        "rr_21d_sd": max(float(sa["rr_21d"].std()), 10.0),
        "tm_14d_mean": float(sa["tm_14d"].mean()),
        "tm_14d_sd": max(float(sa["tm_14d"].std()), 2.0),
        "prev_yr_summer_wb_median": float(g["prev_yr_summer_wb"].median()),
        "prev_yr_summer_humus_median": float(g["prev_yr_summer_humus"].median()),
    }


def _compute_region_normals(wx_nat: pd.DataFrame, region_names: Sequence[str] = ("oslomarka", "sondeled")) -> dict[str, dict[str, float]]:
    """Normals for each region's central weather cell."""
    return {rname: _cell_normals(_select_central_cell_weather(wx_nat, rname)) for rname in region_names}


def export_weather_cell_normals(
    wx_nat: pd.DataFrame,
    out_path: Path = OUTPUT_DIR / "norway" / "weather_cell_normals.json",
) -> Path:
    """Save position and climate normals of every national weather cell, for the nationwide timing grid."""
    cells = []
    for cell_id, g in wx_nat.groupby("cell_id", sort=True):
        first = g.iloc[0]
        normals = {
            **_cell_normals(g),
            "cell_annual_rr_normal": float(first["cell_annual_rr_normal"]),
        }
        cells.append({
            "cell_id": int(cell_id),
            "x_utm33": int(first["wx_x"]),
            "y_utm33": int(first["wx_y"]),
            "lat": round(float(first["lat"]), 5),
            "lon": round(float(first["lon"]), 5),
            "alt_m": round(float(first["wx_alt"]), 1),
            **{k: round(v, 5) for k, v in normals.items()},
        })
    payload = {
        "crs": "EPSG:25833",
        "period": [str(wx_nat["date"].min().date()), str(wx_nat["date"].max().date())],
        "n_cells": len(cells),
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"[timing_export] Saved climate normals for {len(cells)} weather cells -> {out_path}")
    return out_path


def _build_reference_checks(
    bundle: dict,
    wx_nat: pd.DataFrame,
    model_dict_partial: dict,
) -> list[dict]:
    """Generate diverse reference test vectors (every species, moisture classes, autumn, winter, NaNs)."""
    tm = bundle["timing_model"]
    cells = {
        "oslomarka": _select_central_cell_weather(wx_nat, "oslomarka"),
        "sondeled": _select_central_cell_weather(wx_nat, "sondeled"),
    }

    # Hand-picked cases: all 4 moisture classes (0..3), peak/late autumn, winter snow, late frost, NaNs
    specs: list[tuple[str, str, str, int, tuple[str, ...]]] = [
        ("oslomarka", "2024-09-15", "kantarell", 0, ()),
        ("sondeled", "2024-09-20", "kantarell", 2, ()),
        ("oslomarka", "2024-09-05", "steinsopp", 1, ()),
        ("oslomarka", "2025-10-18", "traktkantarell", 3, ()),
        ("sondeled", "2024-10-10", "blek_piggsopp", 2, ()),
        ("sondeled", "2024-09-18", "svart_trompetsopp", 1, ()),
        ("oslomarka", "2024-10-08", "gul_trompetsopp", 3, ()),
        ("oslomarka", "2025-09-12", "rimsopp", 0, ()),
        ("sondeled", "2025-09-15", "granmatriske", 1, ()),
        ("oslomarka", "2025-01-20", "kantarell", 1, ()),      # deep winter + snowpack
        ("sondeled", "2024-11-21", "steinsopp", 2, ()),       # late-Nov partial temp+frost+calendar gate
        (
            "oslomarka",
            "2025-09-20",
            "steinsopp",
            0,
            ("humus_change_14d", "root_change_21d", "tm_drop_7v21", "prev_yr_summer_wb"),
        ),  # NaN missing-value branches
    ]
    # Every other species gets one mid-September case, cycling through regions and moisture classes
    covered = {slug for _, _, slug, _, _ in specs}
    for i, sp in enumerate(s for s in TARGET_SPECIES if s.slug not in covered):
        specs.append((("oslomarka", "sondeled")[i % 2], "2025-09-16", sp.slug, i % 4, ()))

    checks: list[dict] = []
    for rname, iso_date, slug, mc, nan_cols in specs:
        cell_df = cells[rname]
        matches = cell_df[cell_df["date"] == pd.Timestamp(iso_date)]
        if matches.empty:
            raise ValueError(f"Date {iso_date} not found in {rname} central weather cell")
        row = matches.iloc[0].copy()

        # Temperatures at the elevation of the cell itself, as in `national_timing_export.py`
        row_map: dict[str, float] = {}
        for feat in TIMING_V2_FEATURES:
            if feat == "species_idx":
                row_map[feat] = float(SPECIES_TO_IDX[slug])
            elif feat == "moisture_class":
                row_map[feat] = float(mc)
            elif feat == "tm_lapse_7d":
                row_map[feat] = float(row["tm_7d"])
            elif feat == "tm_lapse_14d":
                row_map[feat] = float(row["tm_14d"])
            elif feat == "tm_lapse_21d":
                row_map[feat] = float(row["tm_21d"])
            elif feat == "tm_min_lapse_7d":
                row_map[feat] = float(row["tm_min_7d"])
            elif feat == "tm_min_lapse_14d":
                row_map[feat] = float(row["tm_min_14d"])
            else:
                row_map[feat] = float(row[feat])

        for col in nan_cols:
            row_map[col] = float("nan")

        df_one = pd.DataFrame([row_map])[TIMING_V2_FEATURES]
        sk_logit = float(tm._raw_predict(df_one)[0, 0])
        sk_proba_logit = float(_logit(tm.predict_proba(df_one)[:, 1])[0])
        if abs(sk_logit - sk_proba_logit) > 1e-6:
            raise RuntimeError(f"Unexpected logit mismatch on {slug}/{iso_date}: {sk_logit} vs {sk_proba_logit}")

        features_json: list[float | None] = [
            None if math.isnan(row_map[f]) else float(row_map[f]) for f in TIMING_V2_FEATURES
        ]

        doy = int(row["doy"])
        snow_swe = float(row["snow_swe"])
        tm_14d = float(row["tm_14d"])
        frost_days_14d = float(row["frost_days_14d"])

        pure_logit, gate, mult = eval_timing_multiplier_json(
            model_dict_partial,
            species_slug=slug,
            features=features_json,
            doy=float(doy),
            snow_swe=snow_swe,
            tm_14d=tm_14d,
            frost_days_14d=frost_days_14d,
        )
        if abs(pure_logit - sk_logit) > 1e-10:
            raise RuntimeError(
                f"Pure evaluator diverged from sklearn on {slug}/{iso_date}: {pure_logit} vs {sk_logit}"
            )

        checks.append(
            {
                "species_slug": slug,
                "moisture_class": mc,
                "doy": doy,
                "snow_swe": snow_swe,
                "tm_14d": tm_14d,
                "frost_days_14d": frost_days_14d,
                "features": features_json,
                "expected_logit": sk_logit,
                "expected_gate": gate,
                "expected_mult": mult,
            }
        )

    return checks


def export_timing_model_json(
    bundle_path: Path = MODELS_DIR / "soppsted_v2_frozen.pkl",
    out_path: Path = OUTPUT_DIR / "norway" / "timing_model.json",
    weather_path: Path | None = None,
) -> Path:
    """Export the frozen v2 timing `HistGradientBoostingClassifier` to JSON."""
    with Path(bundle_path).open("rb") as f:
        bundle = pickle.load(f)

    tm = bundle["timing_model"]
    feature_names: list[str] = list(bundle["timing_features"])
    if feature_names != list(TIMING_V2_FEATURES):
        raise ValueError("Bundle timing_features do not match TIMING_V2_FEATURES")

    n_features = len(feature_names)
    pre_to_orig, orig_cat_values, cat_known_masks = _extract_preprocessor_maps(tm, n_features)

    trees: list[dict] = []
    n_cat_nodes = 0
    for tree_row in tm._predictors:
        if len(tree_row) != 1:
            raise ValueError(f"Expected binary classifier (1 predictor/iter), got {len(tree_row)}")
        pred = tree_row[0]
        nodes = pred.nodes
        bitsets = pred.raw_left_cat_bitsets

        f_arr: list[int] = []
        thr_arr: list[float] = []
        left_arr: list[int] = []
        right_arr: list[int] = []
        val_arr: list[float] = []
        miss_arr: list[bool] = []
        leaf_arr: list[bool] = []
        is_cat_arr: list[bool] = []
        cat_mask_arr: list[int] = []

        for n in nodes:
            is_leaf = bool(n["is_leaf"])
            if is_leaf:
                f_arr.append(0)
                thr_arr.append(0.0)
                left_arr.append(0)
                right_arr.append(0)
                val_arr.append(float(n["value"]))
                miss_arr.append(False)
                leaf_arr.append(True)
                is_cat_arr.append(False)
                cat_mask_arr.append(0)
            else:
                orig_f = pre_to_orig[int(n["feature_idx"])]
                is_cat = bool(n["is_categorical"])
                f_arr.append(orig_f)
                left_arr.append(int(n["left"]))
                right_arr.append(int(n["right"]))
                val_arr.append(0.0)
                miss_arr.append(bool(n["missing_go_to_left"]))
                leaf_arr.append(False)
                is_cat_arr.append(is_cat)
                if is_cat:
                    n_cat_nodes += 1
                    thr_arr.append(0.0)
                    raw_mask = _bitset_to_raw_mask(
                        bitsets[int(n["bitset_idx"])], orig_cat_values[orig_f]
                    )
                    cat_mask_arr.append(raw_mask)
                else:
                    thr_arr.append(float(n["num_threshold"]))
                    cat_mask_arr.append(0)

        trees.append(
            {
                "f": f_arr,
                "thr": thr_arr,
                "left": left_arr,
                "right": right_arr,
                "val": val_arr,
                "miss_left": miss_arr,
                "leaf": leaf_arr,
                "is_cat": is_cat_arr,
                "cat_mask": cat_mask_arr,
            }
        )

    if weather_path is None:
        weather_path = (
            PROCESSED_DIR
            / "national"
            / "weather"
            / f"nve_national_features_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"
        )
    wx_nat = pd.read_parquet(weather_path)
    region_normals = _compute_region_normals(wx_nat)

    species_meta = [
        {
            "slug": s.slug,
            "season_start_doy": s.season_start_doy,
            "season_end_doy": s.season_end_doy,
            "detectability": s.detectability,
        }
        for s in TARGET_SPECIES
    ]

    payload: dict = {
        "version": str(bundle.get("version", "2.0")),
        "baseline_logit": float(tm._baseline_prediction[0, 0]),
        "feature_names": feature_names,
        "species_to_idx": {s.slug: SPECIES_TO_IDX[s.slug] for s in TARGET_SPECIES},
        "in_season_baselines": {k: float(v) for k, v in bundle["in_season_baselines"].items()},
        "species_meta": species_meta,
        "region_normals": region_normals,
        "cat_known_masks": cat_known_masks,
        "trees": trees,
    }
    payload["reference_checks"] = _build_reference_checks(bundle, wx_nat, payload)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Compact JSON (no unnecessary whitespace)
    out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    kb = out.stat().st_size / 1024.0
    print(
        f"[timing_export] Exported {len(trees)} trees ({n_cat_nodes} categorical splits, "
        f"{len(payload['reference_checks'])} reference checks) -> {out} ({kb:.1f} KB)"
    )
    return out


if __name__ == "__main__":
    export_timing_model_json()
    export_weather_cell_normals(pd.read_parquet(
        PROCESSED_DIR / "national" / "weather" / f"nve_national_features_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"
    ))
