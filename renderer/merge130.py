"""Combine two disjoint seed sets in linear HDR. The crop inherits the full film."""

import json
import numpy as np
from study128_display import folder, XYZ
from study128_fidelity import read, load
from study128_develop import mi


def merge():
    source = "t130-light"
    extra = "t130-patch"
    a, b = map(read, [source, extra])
    for k in set(a) | set(b):
        if k not in ("name", "seed", "spp", "blocks", "seconds", "setup", "patch"):
            assert a[k] == b[k], k
    assert a["seed"] + a["blocks"] <= b["seed"]
    x, y, w, h = b["patch"]
    r = np.s_[y : y + h, x : x + w]
    n, m = [j["spp"] * j["blocks"] for j in (a, b)]
    dest = "t130-combined"
    for suffix in ("mean", "a", "b"):
        old = load(source + "-" + suffix)
        raw = old.copy()
        patch = load(extra + "-" + suffix)
        assert patch.shape == (h, w, 3)
        raw[r] = (np.float64(old[r]) * n + np.float64(patch) * m) / (n + m)
        assert np.isfinite(raw).all()
        np.save(folder / f"{dest}-{suffix}.npy", raw)
    record = dict(
        a, name=dest, additional_spp=m, additional_region=b["patch"], additional_seed=b["seed"]
    )
    (folder / (dest + ".json")).write_text(json.dumps(record))
    raw = load(dest + "-mean")
    np.testing.assert_allclose((load(dest + "-a") + load(dest + "-b")) / 2, raw, atol=2e-8, rtol=1e-6)
    path = str(folder / (dest + "-raw.exr"))
    mi.Bitmap(np.ascontiguousarray(raw)).write(path)
    np.testing.assert_array_equal(raw, np.array(mi.Bitmap(path)))
    for name in [source, dest]:
        roi = np.s_[740:765, 1000:1140]
        l, r = [load(name + "-" + k)[roi] @ XYZ[1] for k in ("a", "b")]
        print(name, "half difference / mean", abs(l - r).mean() / ((l + r).mean() / 2))


if __name__ == "__main__":
    merge()
