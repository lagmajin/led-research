"""Check display-space contrast with stored quantiles (linear RGB before sRGB encoding)."""

import json
from pathlib import Path
import numpy as np

data = json.loads(Path(__file__).with_name("measurements.json").read_text())
for name, row in data.items():
    x, a, b = (np.array(row[k]) for k in ("linear", "current", "alt"))
    assert np.isclose(x[1], 1) and np.isclose(a[1], b[1])
    assert np.allclose(b, x / (x + (1 - a[1]) / a[1]), atol=2e-6)
    ev = np.log2([z[2] / z[0] for z in (x, a, b)])
    assert 0 < ev[1] < ev[0] and ev[2] < ev[0]
    print(
        name, "P95/P05 EV input,current,alt", *ev, "median", a[1], "P99.9", a[-1], b[-1]
    )
