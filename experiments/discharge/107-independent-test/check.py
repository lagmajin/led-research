"""An idealized xenon flash captured by a rectangular shutter."""

import numpy as np

TAU = 0.0002  # s
Q = 1.0  # lux s
print("start_ms end_ms exact_lux_s sampled_lux_s point_lux_s point_error_lux_s")
for start_ms, end_ms in [
    (-1, 1),
    (-0.1, 0.1),
    (-0.1, 0.2),
    (0, 0.1),
    (0, 0.2),
    (0, 1),
    (0.1, 0.3),
    (0.2, 1),
]:
    a, b = start_ms / 1000, end_ms / 1000
    lo = max(a, 0)
    exact = Q * (np.exp(-lo / TAU) - np.exp(-b / TAU)) if b > lo else 0
    # Integrate each smooth side separately, discontinuity at t=0 is isolated.
    x = lo + (np.arange(100000) + 0.5) * (b - lo) / 100000
    sampled = np.mean(Q / TAU * np.exp(-x / TAU)) * (b - lo) if b > lo else 0
    point = Q if a <= 0 < b else 0
    assert abs(exact - sampled) < 1e-9
    print(
        f"{start_ms:+.1f} {end_ms:+.1f} {exact:.6f} {sampled:.6f} {point:.6f} {point - exact:+.6f}"
    )
assert abs((1 - np.exp(-1)) - 0.6321205588285577) < 1e-15
