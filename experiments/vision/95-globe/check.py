"""Cross-section of a 103 mm globe, horizontal line spread only."""
import numpy as np

# Deterministic midpoint quadrature. Local axes are tangent, board normal, up.
R = 103.0
f = 960 / np.tan(np.deg2rad(37.0))
sigma = 1.0
z = 12.0


def profile(n, samples):
    a = (np.arange(n) + 0.5) / n - 0.5
    x = np.sqrt(R**2 - z**2) * (2 * (np.arange(samples)+0.5)/samples - 1)
    y = np.sqrt(R**2-z**2-x**2)
    e = np.zeros_like(x)
    for offset in (-33.0, 33.0):
        for dx in 12*a:
            for dz in 52*a:
                p, q, r = x-offset-dx, y-58, -dz
                e += 2*R*np.abs(q)*(p*x+q*y+r*z)/(p*p+q*q+r*r)**2
    e = 0.38 + 0.62*e/(2*n*n)
    assert np.allclose(e, e[::-1], atol=1e-12, rtol=0)
    return x, e


def contrast(x, e, distance):
    # Fixed black surround; the half-line contains the center sample.
    s = sigma*1000*distance/f
    centers = np.arange(0, 103.1, 0.25)
    kernel = np.exp(-0.5*((centers[:, None]-x)/s)**2)
    g = (kernel @ e)*(x[1]-x[0])/(s*np.sqrt(2*np.pi))
    return 1-g[0]/g.max()


coarse = profile(6, 2048)
fine = profile(18, 4096)
values = []
print("distance_m  diameter_px  contrast6  contrast18  abs_error")
for distance in (2, 4, 8, 16, 32, 64):
    a, b = [contrast(*p, distance) for p in (coarse, fine)]
    print(f"{distance:10d} {2*R*f/(1000*distance):12.5f} {a:10.7f} {b:11.7f} {abs(a-b):11.7f}")
    values.append(b)
    assert abs(a-b) < 0.005
assert np.all(np.diff(values) <= 1e-12)
assert values[0] > 0.05 and values[-1] == 0
# A positive common scale cancels in the ratio.
scale = np.random.default_rng(95).uniform(0.2,5.0)
assert np.isclose(contrast(fine[0], scale*fine[1], 8), values[2], rtol=1e-12)
