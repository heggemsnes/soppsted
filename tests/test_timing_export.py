"""Place and climate normals of the weather cells, as the timing grids and the habitat map read them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soppsted.config import OUTPUT_DIR
from soppsted.release_v3 import BUNDLE_PATH, load_v3_bundle
from soppsted.timing_export import export_weather_cell_normals

PUBLISHED = OUTPUT_DIR / "norway" / "weather_cell_normals.json"
KEYS = {
    "cell_id", "x_utm33", "y_utm33", "lat", "lon", "alt_m", "cell_gdd_normal", "humus_14d_mean", "humus_14d_sd",
    "root_28d_mean", "root_28d_sd", "rr_21d_mean", "rr_21d_sd", "tm_14d_mean", "tm_14d_sd", "prev_yr_summer_wb_median",
    "prev_yr_summer_humus_median", "cell_annual_rr_normal",
}


def _weather() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", "2024-12-31")
    parts = []
    for cell_id, humus in ((7, 40.0), (3, 60.0)):
        doy = dates.day_of_year.to_numpy()
        in_season = (doy >= 182) & (doy <= 305)
        parts.append(pd.DataFrame({
            "cell_id": cell_id, "date": dates, "doy": doy, "wx_x": 100 * cell_id, "wx_y": 6_600_000, "lat": 60.0, "lon": 10.0,
            "wx_alt": 120.04, "cell_gdd_normal": 1200.0, "cell_annual_rr_normal": 900.0,
            "humus_14d": np.where(in_season, humus, 0.0), "root_28d": 50.0, "rr_21d": 40.0, "tm_14d": 10.0,
            "prev_yr_summer_wb": 5.0, "prev_yr_summer_humus": 45.0,
        }))
    return pd.concat(parts, ignore_index=True)


def test_normals_are_those_of_the_season_with_a_least_spread(tmp_path: Path) -> None:
    path = export_weather_cell_normals(_weather(), tmp_path / "normals.json")
    found = json.loads(path.read_text(encoding="utf-8"))
    assert found["n_cells"] == 2 and found["period"] == ["2024-01-01", "2024-12-31"]
    assert [c["cell_id"] for c in found["cells"]] == [3, 7]  # the order of the binary grids
    first = found["cells"][0]
    assert set(first) == KEYS
    assert first["humus_14d_mean"] == 60.0  # winter days do not count
    assert (first["humus_14d_sd"], first["root_28d_sd"], first["rr_21d_sd"], first["tm_14d_sd"]) == (5.0, 5.0, 10.0, 2.0)
    assert first["alt_m"] == 120.0


@pytest.mark.skipif(not (PUBLISHED.exists() and BUNDLE_PATH.exists()), reason="the national files are not built")
def test_published_normals_are_the_frozen_ones_of_the_model() -> None:
    cells, normals = json.loads(PUBLISHED.read_text())["cells"], load_v3_bundle()["weather_normals"]
    assert len(cells) == len(normals) == 626
    for cell in cells:
        assert set(cell) == KEYS
        for key in ("humus_14d_mean", "root_28d_sd", "rr_21d_mean", "tm_14d_sd", "cell_gdd_normal"):
            assert abs(cell[key] - normals[cell["cell_id"]][key]) < 1e-3, (cell["cell_id"], key)
