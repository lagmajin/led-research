"""Deterministic plane-parallel transport control. Optical depths are dimensionless.
Only constant scattering albedo, isotropic scattering and a collimated source.
"""

import json
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent
ANG = np.array([0, 30, 60, 75, -60])
ALBEDO = 2 / 3


def fresnel(mu, n, m):
    v = np.sqrt(np.maximum(0.0, 1 - (1.0 - mu**2) * (n / m) ** 2))
    return 0.5 * (
        ((n * mu - m * v) / (n * mu + m * v)) ** 2 + ((m * mu - n * v) / (m * mu + n * v)) ** 2
    )


def transmission(n):
    i = np.cos(np.deg2rad(20.0))
    o = np.cos(np.deg2rad(ANG))
    c = np.sqrt(1.0 - (1.0 - i * i) / (n * n))
    u = np.sqrt(1.0 - (1.0 - o * o) / (n * n))
    # Unit irradiance on a surface normal to the incident rays in air.
    L = (1.0 - fresnel(i, 1.0, n)) * (i / c)
    T = (1.0 - fresnel(o, 1.0, n)) / (n * n)
    return L, T, c, u


def first_order(n, limit=np.inf):
    L, T, c, u = transmission(n)
    return ALBEDO / (4 * np.pi) * L * T * c / (c + u) * (-np.expm1(-limit * (1 / u + 1 / c)))


def kernels(n, count, h, order):
    # At cell centres, the direct kernel is Toeplitz. Reflected = Hankel.
    # Integrate the exponential exactly over each source cell before angular quadrature.
    k = np.zeros(count)
    r = np.zeros(2 * count)
    angles, weights = np.polynomial.legendre.leggauss(order)
    critical = np.sqrt(1.0 - 1.0 / n**2)
    for a, b in ((0.0, critical), (critical, 1.0)):
        if b <= a:
            continue
        for x, w in zip(angles, weights):
            mu = (a + b + (b - a) * x) / 2
            f = (b - a) * w / 2
            d = h / mu
            l = np.exp(-d * (np.arange(2 * count - 1) + 0.5)) * (-np.expm1(-d))
            k[0] += 2 * f * (-np.expm1(-d * 0.5))
            k[1:] += f * l[: count - 1]
            r[1:] += f * fresnel(mu, n, 1.0) * l
    return np.fft.rfft(np.r_[k, 0.0, k[:0:-1]]), np.fft.rfft(r)


def apply(v, kr):
    k, r = kr
    a = np.fft.rfft(np.r_[v, np.zeros_like(v)])
    b = np.fft.rfft(np.r_[np.zeros_like(v), v[::-1]])
    return np.fft.irfft(a * k + b * r)[: len(v)] * 0.5


def solve(n, count=4096, limit=32.0, order=96):
    L, T, c, u = transmission(n)
    h = limit / count
    depth = h * (np.arange(count) + 0.5)
    kr = kernels(n, count, h, order)
    M = apply(np.ones(count), kr)
    assert M.max() < 1.0 + 1e-12 and M.min() > 0.45
    direct = ALBEDO * L * np.exp(-depth / c) / (4 * np.pi)
    v = direct
    for _ in range(120):
        new = direct + ALBEDO * apply(v, kr)
        if abs(new - v).max() < 1e-13:
            v = new
            break
        v = new
    else:
        raise ArithmeticError("Iteration did not converge.")
    weight = np.exp(-np.arange(count)[None, :] * h / u[:, None]) * (-np.expm1(-h / u[:, None]))
    return T * (weight @ v), T * (weight @ direct)


def validate(path=None):
    archive = json.loads(Path(path or HOME / "plane.json").read_bytes())
    assert np.array_equal(archive["external"], np.zeros((len(ANG), 12)))
    print("plane external slab direct NEE each trial", np.max(archive["external"]))
    for n, tag in [(1.4, "beam"), (1.0, "open")]:
        lower = first_order(n, 1.0)
        first = first_order(n)
        coarse = solve(n, 1024)[0]
        medium = solve(n, 4096)[0]
        finer, discrete = solve(n, 8192, 32, 160)
        shorter = solve(n, 4096, 16, 160)[0]
        data = np.array(archive[tag])
        assert data.shape == (len(ANG), 12)
        sim = data.mean(1)
        se = data.std(axis=1, ddof=1) / np.sqrt(data.shape[1])
        delta = abs(sim - finer)
        print(
            "plane",
            tag,
            "1024,4096 vs 8192, first order max, t=16 vs 32",
            *(
                f"{np.max(abs(e)):.8g}"
                for e in [coarse - finer, medium - finer, discrete - first, shorter - finer]
            ),
        )
        print("deg, first t<1, first, total, GPU, SE, rel %, standardized")
        for row in zip(ANG, lower, first, finer, sim, se, 100.0 * delta / finer, delta / se):
            print(int(row[0]), *(f"{x:.8f}" for x in row[1:]))
        assert np.all((lower > 0) & (lower < first) & (first < finer))
        assert max(abs(finer - medium)) < 1.0e-5 and max(abs(first - discrete)) < 1.0e-6
        assert max(abs(shorter - finer)) < 1e-6
        # Distinguish an engineering tolerance from the failed statistical check.
        print("within 6 estimated SE:", bool(max(delta / se) < 6.0))
        if path is None:
            large = np.array(json.loads((HOME / "plane-large.json").read_bytes())[tag])
            print("scale x10 max absolute change", abs(large.mean(1) - sim).max())
        assert max(delta / finer) < 0.003
        assert abs(finer[2] - finer[-1]) < 1.0e-14


if __name__ == "__main__":
    validate()
