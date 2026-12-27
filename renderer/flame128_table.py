"""Generate a bounded, axisymmetric candle light field, no photographic plate."""

import hashlib
from pathlib import Path
import runpy
import time
import numpy as np

root = Path(__file__).resolve().parent
check = root.parent / "experiments/combustion/128-candle-study/check.py"
ref = runpy.run_path(str(check))
folder = root / "output128"
folder.mkdir(exist_ok=True)
R, H = ref["R"], ref["H"]
NODES = ref["NODES"]


def generate(dims=(97, 257, 129), steps=128, branch="full", model="soot"):
    sha = hashlib.sha256(check.read_bytes() + Path(__file__).read_bytes()).hexdigest()[:10]
    cache = folder / (model + "-" + branch + "-volume-%d-%d-%d-%d-%s.npy" % (*dims, steps, sha))
    if cache.exists():
        return np.load(cache)
    import cupy as cp

    a, v, b = dims
    alpha = cp.linspace(-np.pi / 2, np.pi / 2, a, dtype=cp.float32)
    t = cp.linspace(-1.0, 1.0, v, dtype=cp.float32)
    u = cp.linspace(0.0, 1.0, b, dtype=cp.float32)
    field = np.zeros((*dims, 4 if model == "soot" else 5), np.float32)
    start = time.perf_counter()
    for i, angle in enumerate(alpha):
        b, vv = u[None, :], t[:, None]
        if branch == "cut":
            b = b * (0.00083 / R)
            c, s = cp.cos(angle), cp.abs(cp.sin(angle))
            delta = cp.sqrt(cp.maximum(0.0, (0.00083 / R) ** 2 - b * b))
            lo = -c - s * delta
            hi = (0.0069 / H - 1) * c + s * delta
            vv = lo + (hi - lo) * (0.5 + 0.5 * vv)
        values = ref["trace"](b, vv, angle, steps, cp, branch=branch, model=model)
        field[i] = cp.asnumpy(values)
    print("LUT build seconds", time.perf_counter() - start, field.shape, field.nbytes)
    assert np.isfinite(field).all() and field.min() >= 0
    np.save(cache, field)
    return field


if __name__ == "__main__":
    generate()
    generate((193, 129, 65), branch="cut")
