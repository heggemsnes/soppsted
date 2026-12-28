"""The timing model as JSON must give the same answers as scikit-learn.

Skipped until `soppsted fetch`, `soppsted train` and `python -m soppsted.timing_export` have run.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soppsted.config import (
    DATA_START_YEAR,
    MODELS_DIR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROSPECTIVE_YEAR,
    TARGET_SPECIES,
)
from soppsted.hydrology import physiological_season_gate
from soppsted.model_v2 import SPECIES_TO_IDX, TIMING_V2_FEATURES, _logit
from soppsted.timing_export import (
    eval_timing_model_json,
    eval_timing_multiplier_json,
    export_timing_model_json,
)

BUNDLE = MODELS_DIR / "soppsted_v2_frozen.pkl"
EXPORTED = OUTPUT_DIR / "norway" / "timing_model.json"
WEATHER = PROCESSED_DIR / "national" / "weather" / f"nve_national_features_{DATA_START_YEAR - 1}_{PROSPECTIVE_YEAR}.parquet"

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in (BUNDLE, EXPORTED, WEATHER)), reason="the timing model is not trained and exported"
)


def _load_exported_model() -> dict:
    return json.loads(EXPORTED.read_text(encoding="utf-8"))


def test_timing_model_json_schema_and_reexport(tmp_path: Path) -> None:
    out_path = tmp_path / "timing_model.json"
    assert export_timing_model_json(out_path=out_path) == out_path
    model = json.loads(out_path.read_text(encoding="utf-8"))

    assert model["version"] == "2.0"
    assert isinstance(model["baseline_logit"], float)
    assert model["feature_names"] == list(TIMING_V2_FEATURES)
    assert len(model["feature_names"]) == 43
    assert model["species_to_idx"] == SPECIES_TO_IDX
    assert set(model["in_season_baselines"].keys()) == {s.slug for s in TARGET_SPECIES}

    meta_by_slug = {m["slug"]: m for m in model["species_meta"]}
    assert set(meta_by_slug.keys()) == {s.slug for s in TARGET_SPECIES}
    for sp in TARGET_SPECIES:
        m = meta_by_slug[sp.slug]
        assert m["season_start_doy"] == sp.season_start_doy
        assert m["season_end_doy"] == sp.season_end_doy
        assert math.isclose(m["detectability"], sp.detectability, rel_tol=1e-9)

    required_normals = {
        "cell_gdd_normal",
        "humus_14d_mean",
        "humus_14d_sd",
        "root_28d_mean",
        "root_28d_sd",
        "rr_21d_mean",
        "rr_21d_sd",
        "tm_14d_mean",
        "tm_14d_sd",
    }
    for region in ("oslomarka", "sondeled"):
        assert region in model["region_normals"]
        rn = model["region_normals"][region]
        assert required_normals.issubset(rn.keys())
        for k in required_normals:
            assert isinstance(rn[k], (int, float)) and math.isfinite(rn[k])
        assert rn["cell_gdd_normal"] > 400.0
        assert rn["humus_14d_sd"] >= 5.0
        assert rn["root_28d_sd"] >= 5.0
        assert rn["rr_21d_sd"] >= 10.0
        assert rn["tm_14d_sd"] >= 2.0

    # Verify categorical masks & trees
    assert len(model["cat_known_masks"]) == 43
    assert model["cat_known_masks"][0] == (1 << len(TARGET_SPECIES)) - 1  # 65535 for 16 species
    assert model["cat_known_masks"][42] == (1 << 4) - 1  # moisture_class 0..3

    trees = model["trees"]
    assert len(trees) == 280
    cat_count = 0
    for t in trees:
        n = len(t["leaf"])
        assert n > 0
        for key in ("f", "thr", "left", "right", "val", "miss_left", "is_cat", "cat_mask"):
            assert len(t[key]) == n
        cat_count += sum(1 for c in t["is_cat"] if c)
    assert cat_count > 0, "Expected categorical splits on species_idx / moisture_class"

    # Every split on species must stay inside the known species bits
    known = model["cat_known_masks"][0]
    species_masks = [m for t in trees for f, c, m in zip(t["f"], t["is_cat"], t["cat_mask"]) if c and f == 0]
    assert species_masks and all(m & ~known == 0 for m in species_masks)
    assert any(m >> 8 for m in species_masks), "Expected splits that use species 8 and up"

    # Verify diverse reference checks
    checks = model["reference_checks"]
    assert len(checks) == 12 + len(TARGET_SPECIES) - 8  # 12 hand-picked, one per later species
    assert {c["species_slug"] for c in checks} == {s.slug for s in TARGET_SPECIES}
    assert {c["moisture_class"] for c in checks} == {0, 1, 2, 3}
    assert any(c["expected_gate"] == 0.0 for c in checks), "Expected a winter zero-gate check"
    assert any(0.05 < c["expected_gate"] < 0.95 for c in checks), "Expected a partial-gate check"
    assert any(any(v is None for v in c["features"]) for c in checks), "Expected a NaN-feature check"


def test_pure_evaluator_matches_sklearn_reference_checks() -> None:
    model = _load_exported_model()
    with BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    tm = bundle["timing_model"]

    max_err = 0.0
    for rc in model["reference_checks"]:
        pure_logit, pure_gate, pure_mult = eval_timing_multiplier_json(
            model,
            species_slug=rc["species_slug"],
            features=rc["features"],
            doy=float(rc["doy"]),
            snow_swe=float(rc["snow_swe"]),
            tm_14d=float(rc["tm_14d"]),
            frost_days_14d=float(rc["frost_days_14d"]),
        )
        assert abs(pure_logit - rc["expected_logit"]) < 1e-12
        assert abs(pure_gate - rc["expected_gate"]) < 1e-12
        assert abs(pure_mult - rc["expected_mult"]) < 1e-12

        # Cross-check against sklearn predict_proba logit and hydrology.physiological_season_gate
        row = {
            fname: (np.nan if val is None else float(val))
            for fname, val in zip(TIMING_V2_FEATURES, rc["features"])
        }
        sk_logit = float(_logit(tm.predict_proba(pd.DataFrame([row])[TIMING_V2_FEATURES])[:, 1])[0])
        err = abs(pure_logit - sk_logit)
        max_err = max(max_err, err)
        assert err < 1e-12

        sp_meta = next(m for m in model["species_meta"] if m["slug"] == rc["species_slug"])
        py_gate = float(
            physiological_season_gate(
                np.array([rc["tm_14d"]]),
                np.array([rc["frost_days_14d"]]),
                np.array([rc["snow_swe"]]),
                np.array([rc["doy"]]),
                sp_meta["season_start_doy"],
                sp_meta["season_end_doy"],
            )[0]
        )
        assert abs(pure_gate - py_gate) < 1e-6

    assert max_err < 1e-12


def test_pure_evaluator_matches_sklearn_200_real_rows_and_edge_cases() -> None:
    model = _load_exported_model()
    with BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    tm = bundle["timing_model"]

    wx = pd.read_parquet(WEATHER)
    sample = wx.sample(200, random_state=42).copy().reset_index(drop=True)
    sample["tm_lapse_7d"] = sample["tm_7d"]
    sample["tm_lapse_14d"] = sample["tm_14d"]
    sample["tm_lapse_21d"] = sample["tm_21d"]
    sample["tm_min_lapse_7d"] = sample["tm_min_7d"]
    sample["tm_min_lapse_14d"] = sample["tm_min_14d"]

    rng = np.random.default_rng(777)
    sample["species_idx"] = rng.integers(0, len(TARGET_SPECIES), size=len(sample))
    sample["moisture_class"] = rng.integers(0, 4, size=len(sample))

    # Exercise NaN missing-value routing on a mix of columns
    sample.loc[0:14, "humus_change_14d"] = np.nan
    sample.loc[5:19, "root_change_21d"] = np.nan
    sample.loc[10:24, "tm_drop_7v21"] = np.nan
    sample.loc[25, ["humus_14d", "rr_21d_z", "prev_yr_summer_wb", "gdd_rel_normal"]] = np.nan

    # Append synthetic edge cases: all-NaN row + unknown categories
    edge_rows = [
        {c: np.nan for c in TIMING_V2_FEATURES},
        {**sample.iloc[30][TIMING_V2_FEATURES].to_dict(), "species_idx": 99, "moisture_class": 7},
    ]
    X_df = pd.concat([sample[TIMING_V2_FEATURES], pd.DataFrame(edge_rows)], ignore_index=True)

    sk_logits = _logit(tm.predict_proba(X_df)[:, 1])
    sk_raw = tm._raw_predict(X_df)[:, 0]

    pure_logits = np.array(
        [
            eval_timing_model_json(
                model, [None if pd.isna(v) else float(v) for v in X_df.iloc[i].tolist()]
            )
            for i in range(len(X_df))
        ],
        dtype=np.float64,
    )

    max_err_raw = float(np.max(np.abs(pure_logits - sk_raw)))
    max_err_proba = float(np.max(np.abs(pure_logits - sk_logits)))
    assert max_err_raw < 1e-12, f"Raw logit error too large: {max_err_raw}"
    assert max_err_proba < 1e-5, f"Predict_proba logit error too large: {max_err_proba}"
