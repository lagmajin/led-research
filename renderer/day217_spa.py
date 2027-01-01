# /// script
# requires-python = ">=3.11"
# dependencies = ["pvlib==0.13.1","pandas==2.3.3"]
# ///
"""Run after day205.py --feb-direct using uv run --python 3.12 renderer/day217_spa.py."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from pvlib.solarposition import spa_python

out = (
    Path(__file__).resolve().parents[1]
    / "experiments/radiometry"
    / ("218-transfer" if os.getenv("DL_HOLDOUT") == "218" else "217-feb")
)
a = np.loadtxt(out / "weather.csv", delimiter=",")
dates = pd.DatetimeIndex(
    [
        pd.Timestamp(year=2020, month=2, day=int(d), tz="Europe/Amsterdam")
        + pd.Timedelta(minutes=round(60 * h))
        for d, h in a[:, :2]
    ]
)
sun = spa_python(
    dates, 51.45, 5.48, pressure=101325.0, temperature=12.0, altitude=0, delta_t=69.0
)
az, el = np.deg2rad(sun[["azimuth", "apparent_elevation"]].values.T)
xyz = np.c_[np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)]
assert np.allclose(np.linalg.norm(xyz, axis=1), 1)
np.savetxt(
    out / "spa.csv",
    np.c_[a[:, :2], xyz, sun[["azimuth", "elevation", "apparent_elevation"]].values],
    delimiter=",",
)
