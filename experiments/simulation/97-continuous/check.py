from pathlib import Path
import json, numpy as np, sys

here = Path(__file__).resolve().parent
root = here.parents[2] / "renderer"
sys.path.insert(0, str(root))
from model96 import reference, shop, sphere, modes

d = json.loads((here / "measurements.json").read_text())
old = json.loads((here.parent / "96-volume/measurements.json").read_text())


def sample(img, x, y):
    i = np.floor(x).astype(int)
    j = np.minimum(np.floor(y).astype(int), len(img) - 2)
    f = x - i
    g = y - j

    def line(j):
        return img[j, i % 256] * (1 - f) + img[j, (i + 1) % 256] * f

    return (1 - g) * line(j) + g * line(j + 1)


def field(w):
    x, y = np.meshgrid(
        np.arange(w) * 2 * np.pi / w, np.linspace(-np.pi / 2, np.pi / 2, w // 2 + 1)
    )
    u = np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], 2).reshape(
        -1, 3
    )
    a = reference(u, shop).reshape(x.shape)
    a[[0, -1]] = a[[0, -1]].mean(1, keepdims=True)
    return a


img = field(256)
y = np.linspace(0, 128, 4097)
assert np.allclose(
    sample(img, np.zeros_like(y), y),
    sample(img, np.full_like(y, 256), y),
    atol=1e-12,
    rtol=0,
)
assert np.ptp(img[0]) == np.ptp(img[-1]) == 0
u = sphere(32768, 0.271)
z = sample(
    img,
    np.arctan2(u[:, 1], u[:, 0]) * 128 / np.pi,
    64 + 128 * np.arcsin(u[:, 2]) / np.pi,
)
err = abs(z - reference(u, shop))
print(
    "CPU independent sphere RMS P95 max",
    np.sqrt(np.mean(err**2)),
    np.percentile(err, 95),
    err.max(),
)
assert np.sqrt(np.mean(err**2)) < 0.001
for name, g in d["gpu"].items():
    assert g["min"] > 0 and len(g["33024"]) == len(g["1048576"]) == 15
    print(
        name,
        g["modelBytes"],
        g["poolBytes"],
        *(np.median(g[str(n)]) * 1000 for n in [33024, 1048576]),
        g["rmse"],
        g["fine"],
        g["max"],
        g["meanMax"],
    )
for name in modes:
    v = d["scene"][name]
    assert v["config"] == shop.tolist()
    before = old["scene"][name]["groupedRMSE"]
    print(
        name,
        "surface before after reduction%, flux%, seconds, warm16, MiB, display",
        before,
        v["fieldRMSE"],
        100 * (1 - v["fieldRMSE"] / before),
        v["fluxPercent"],
        sum(v["times"]),
        np.mean(v["times"][1:]),
        v["peak"] / 2**20,
        v["display"],
    )
for name, prior in [("neural", "fp32"), ("corrected", "corrected32")]:
    g = d["gpu"]
    print(
        name,
        "speed ratio",
        *(
            np.median(g[prior][str(n)]) / np.median(g[name][str(n)])
            for n in [33024, 1048576]
        ),
    )
    assert g[name]["rmse"] < 1.1 * g[prior]["rmse"]
assert d["gpu"]["corrected"]["meanMax"] < 1e-5
