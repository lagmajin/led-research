"""Projected overlap of two identical long incandescent filaments."""

import numpy as np

radius = 1.0
N = 200_000
print("d_over_R phi_deg analytical_ratio numerical_ratio naive_error_percent")
for d in (2.0, 3.0, 5.0):
    x = np.linspace(-d / 2 - radius, d / 2 + radius, N, endpoint=False)
    dx = (d + 2 * radius) / N
    x += dx / 2
    for degree in (0, 15, 30, 60, 90):
        shift = d * abs(np.sin(np.deg2rad(degree)))
        analytical = (2 * radius + min(2 * radius, shift)) / (4 * radius)
        covered = (np.abs(x - shift / 2) < radius) | (np.abs(x + shift / 2) < radius)
        numerical = covered.sum() * dx / (4 * radius)
        assert abs(numerical - analytical) < 0.000025
        assert 0.5 <= analytical <= 1
        error = (1 / analytical - 1) * 100
        print(f"{d:.1f} {degree:2d} {analytical:.6f} {numerical:.6f} {error:.4f}")
    phi = (np.arange(N) + 0.5) * (np.pi / 2) / N
    numerical_mean = np.mean((2 + np.minimum(2, d * np.sin(phi))) / 4)
    alpha = np.arcsin(2 / d)
    analytical_mean = 0.5 + (d * (1 - np.cos(alpha)) + 2 * (np.pi / 2 - alpha)) / (
        2 * np.pi
    )
    assert abs(numerical_mean - analytical_mean) < 1e-10
    print(f"mean {d:.1f} {analytical_mean:.6f} {numerical_mean:.6f}")
