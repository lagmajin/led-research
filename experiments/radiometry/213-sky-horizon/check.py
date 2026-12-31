"""Horizontal illuminance under an isotropic sky. Angles in degrees at input."""
import numpy as np

L = 1000.0  # cd/m²
E0 = np.pi * L
rng = np.random.default_rng(201)


def check(heights):
    # Each obstacle covers an equal azimuth interval, reaching up from the horizon.
    h = np.deg2rad(heights)
    assert np.all((h >= 0) & (h <= np.pi / 2))
    blocked = np.sin(h)
    loss = np.mean(blocked**2)
    # Integrate the visible sky in elevation by a composite midpoint rule.
    n = 8192
    step = (np.pi / 2 - h) / n
    a = h[:, None] + step[:, None] * (np.arange(n) + 0.5)
    numeric = 2 * np.pi * L * np.mean(step * (np.sin(a) * np.cos(a)).sum(axis=1))
    assert abs(numeric - E0 * (1 - loss)) < 0.00003
    assert np.mean(blocked)**2 - 1e-14 <= loss <= np.mean(blocked) + 1e-14
    return np.mean(blocked), loss, numeric


print("高度[°] 遮蔽立体角[%] 照度損失[%] 残存照度[lx]")
for heights in ([0], [5], [10], [30], [0, 90], [60], [90]):
    area, loss, lux = check(heights)
    print("/".join(map(str, heights)), f"{100*area:.3f} {100*loss:.3f} {lux:.3f}")

for _ in range(16):
    check(rng.uniform(0, 90, 12))
