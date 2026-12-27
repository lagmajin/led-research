"""Gated xenon counterexample. Time in ms, full photometric exposure normalized to 1."""

from pathlib import Path
import runpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
pulse = runpy.run_path(str(ROOT / "discharge/130-xenon-flash-tail/check.py"))
h, a, b, area = (pulse[k] for k in ("half", "tau1", "tau2", "area"))
table = np.loadtxt(ROOT / "simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv", delimiter=",")
wl = np.arange(380, 781)
assert np.array_equal(table[20:421, 0], wl)
cmf = table[20:421, 1:].copy()
cmf[[0, -1]] *= 0.5
# Same coarse LS-031b shape as experiment 126.
p = np.interp(
    wl,
    [380, 400, 430, 450, 465, 475, 485, 500, 550, 600, 620, 650, 680, 700, 720, 740, 760, 780],
    [18, 19.5, 20, 21, 24, 31, 22, 21, 20, 19, 20, 18, 19, 18, 20, 18, 19, 18],
)
p /= p @ cmf[:, 1]
q = np.tanh((530 - wl) / 60)
q -= (p * q) @ cmf[:, 1]
q /= np.max(np.abs(q))
beta = 0.35
basis = np.stack([p, beta * p * q])
xyz = basis @ cmf


def cdf(t):
    t = np.maximum(t, 0.0)
    return np.where(t < h, -a * np.expm1(-t / a) / area, 1 - 0.5 * b * np.exp(-(t - h) / b) / area)


def gate(start, end):
    l, r = cdf(start), cdf(end)
    assert np.all(r > l)
    return np.stack([r - l, (r - l) * (1 - r - l)], axis=-1)


def uv(v):
    x, y, z = np.moveaxis(v, -1, 0)
    return np.stack([4 * x, 9 * y], axis=-1) / (x + 15 * y + 3 * z)[..., None]


def check():
    reference = runpy.run_path(str(ROOT / "discharge/126-xenon/check.py"))["spectrum"]()[0]
    np.testing.assert_allclose(xyz[0], reference, atol=1e-13, rtol=0)
    np.testing.assert_allclose(xyz[:, 1], [1.0, 0.0], atol=1e-14)
    assert (basis[0] > abs(basis[1])).all()
    np.testing.assert_allclose(gate(0, np.inf) @ basis, p, rtol=1e-14)
    print("start_ms end_ms Y u_prime v_prime delta_uv")
    for start, end in [(0.0, np.inf), (0.0, 0.2), (0.0, 1.0), (0.0, 2.0), (1.0, 2.0), (2.0, 4.0)]:
        v = gate(start, end) @ xyz
        err = np.linalg.norm(uv(v) - uv(xyz[0]))
        print(f"{start:.1f} {end:.1f} {v[1]:.7f}", *(f"{x:.7f}" for x in (*uv(v), err)))
        if end == np.inf:
            continue
        # Independent midpoint quadrature over time and direct wavelength summation.
        total = np.zeros_like(p)
        edges = sorted({start, end, np.clip(h, start, end)})
        for lo, hi in zip(edges, edges[1:]):
            dt = (hi - lo) / 4096
            t = lo + (np.arange(4096) + 0.5) * dt
            rate = pulse["curve"](t, pulse["models"][0]) / area
            spectra = p * (1 + beta * (1 - 2 * cdf(t))[:, None] * q)
            total += dt * (rate @ spectra)
        np.testing.assert_allclose(total @ cmf, v, rtol=1e-7, atol=1e-12)
    rng = np.random.default_rng(131)
    edges = np.sort(rng.uniform(0.0, 3.0, (2048, 2)), axis=1)
    g = gate(*edges.T)
    exact = (g @ basis) @ cmf
    fast = g @ xyz
    np.testing.assert_allclose(exact, fast, rtol=1e-13, atol=1e-14)
    duv = np.linalg.norm(uv(exact) - uv(xyz[0]), axis=1)
    print("delta_uv p50 p95 max, rank2 max XYZ residual")
    print(*(f"{x:.7f}" for x in np.percentile(duv, [50, 95, 100])), f"{abs(exact - fast).max():.3e}")
    assert duv.max() > 0.01
    print("XYZ multiplications per gate, dense versus rank2, saving %")
    print(3 * len(wl), 3 * len(basis), f"{100 * (1 - len(basis) / len(wl)):.5f}")


if __name__ == "__main__":
    check()
