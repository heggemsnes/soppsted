"""Place and climate normals of every weather cell, as the JSON file the timing grids and the habitat map read.

v2 also exported its timing model as JSON here (`timing_model.json`). v3's model has one baseline per species, cell and
moisture class, and is published as finished grids only, see `national_timing_export.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from soppsted.config import OUTPUT_DIR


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
