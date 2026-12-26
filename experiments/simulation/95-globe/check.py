from pathlib import Path
import json, sys
import numpy as np

here = Path(__file__).resolve().parent
renderer = here.parents[2] / "renderer"
sys.path.insert(0, str(renderer))
from model95 import sphere, field, features, normal, tangent, modes

data = json.loads((here / "measurements.json").read_text())
u = sphere(16384, 0.327)
r = field(u)


def rms(v):
    return np.sqrt(np.mean(v * v))


with np.load(renderer / "model95.npz") as f:
    net = f["net"].astype(float)
    nn = np.exp(np.tanh(features(u) @ net[:, :4].T) @ net[:, 4])
    lut = f["lut"].reshape(65, 129)
s = np.arctan2(abs(u @ tangent), u @ normal) * 128 / np.pi
t = np.arcsin(u[:, 2]) * 64 / np.pi + 32
i = np.minimum(127, s.astype(int))
j = np.minimum(63, t.astype(int))
s -= i
t -= j
table = (1 - t) * ((1 - s) * lut[j, i] + s * lut[j, i + 1]) + t * (
    (1 - s) * lut[j + 1, i] + s * lut[j + 1, i + 1]
)
corrected = np.stack(
    [np.where(np.arange(len(u)) % 4 == k, nn + 4 * (r - nn), nn) for k in range(4)]
)
assert corrected.min() > 0 and np.max(abs(corrected.mean(0) - r)) < 1e-13
assert np.isclose(rms(corrected - r), np.sqrt(3) * rms(nn - r))
assert rms(table - r) < rms(nn - r)
print(
    "method, model bytes, pool bytes, 11016 us, 1048576 us, rms, p95, max, 4phase_max, finer_rms"
)
for mode, v in zip(modes, [r, table, nn, corrected]):
    g = data["gpu"][mode]
    assert abs(g["rmse"] - rms(v - r)) < 2e-5
    assert g["minimum"] > 0
    for n in ["11016", "1048576"]:
        assert len(g[n]) == 15 and min(g[n]) > 0
    print(
        mode,
        g["modelBytes"],
        g["poolBytes"],
        *(
            np.round(np.percentile(g[n], [25, 50, 75]) * 1000, 4)
            for n in ["11016", "1048576"]
        ),
        *(g[k] for k in ["rmse", "p95", "maximum", "avgMax", "fine"]),
    )
assert data["gpu"]["corrected"]["avgMax"] < 2e-6
print("method, first 16spp, second, total, peak MiB, flux error %, linear, display")
for mode in modes:
    v = data["scene"][mode]
    assert v["n"] == 11016 and v["peak"] > 0 and abs(v["errors"][1]) < 0.001
    print(
        mode,
        *v["times"],
        sum(v["times"]),
        v["peak"] / 2**20,
        v["errors"][1] * 100,
        v["linear"],
        v["display"],
    )
