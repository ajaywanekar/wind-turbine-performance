"""Unit tests for the power-curve and feature helpers (no SCADA data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze import CUT_IN, bin_curve, features  # noqa: E402


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    wind = rng.uniform(0, 20, n)
    power = np.clip((wind - CUT_IN) / (13 - CUT_IN), 0, 1) ** 3 * 3600 + rng.normal(0, 30, n)
    d = pd.DataFrame({"wind": wind, "power": np.clip(power, 0, None)})
    stopped = rng.choice(n, 200, replace=False)            # stops: wind but no power
    d.loc[stopped, "power"] = 0.0
    return d, stopped


def test_bin_curve_ignores_stops():
    d, stopped = synthetic()
    centers, med, keep = bin_curve(d)
    assert not keep.iloc[stopped][d.wind.iloc[stopped] >= CUT_IN].any()
    rated = med[centers > 14]
    assert rated.min() > 3400                               # stops don't drag the curve down


def test_bin_curve_is_increasing_below_rated():
    d, _ = synthetic()
    centers, med, _ = bin_curve(d)
    below = med[(centers > CUT_IN) & (centers < 12)]
    assert (np.diff(below) > 0).mean() > 0.9


def test_direction_features_are_unit_circle():
    d = pd.DataFrame({"wind": [5.0, 6.0, 7.0], "direction": [0.0, 90.0, 270.0]})
    f = features(d)
    assert list(f.columns) == ["wind", "dir_sin", "dir_cos"]
    assert np.allclose(f.dir_sin ** 2 + f.dir_cos ** 2, 1)
