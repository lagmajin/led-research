"""Aperture-dependent sign reversal in a hypothetical two-channel response."""
import numpy as np

# Deterministic midpoint quadrature in the plane of a diffuser, lengths in mm.
sigma = np.array([2.0, 1.0])  # 460 nm, 610 nm
v = sigma**2
r = (np.arange(240000) + 0.5) * 0.0001
dr = 0.0001


def profile(radius, variance):
    return np.exp(-0.5 * radius**2 / variance) / (2 * np.pi * variance)


p = profile(r[:, None], v)
assert np.max(abs((p * (2 * np.pi * r * dr)[:, None]).sum(0) - 1)) < 1e-9
delta = 0.5 * (1 / v[1] - 1 / v[0])
probe = 1.5
print("width_mm    radius_mm   log_ratio_at_1.5_mm   max_relative_error")
values = []
for width in (0.5, 1.0, 2.0, 4.0, 8.0):
    norm = 1 / (2 * np.pi * (v + width**2))
    numerical = (p * (2 * np.pi * r * dr * profile(r, width**2))[:, None]).sum(0)
    error = np.max(abs(numerical / norm - 1))
    assert error < 3e-9
    zero = np.sqrt(np.log(v[0] * norm[0] / (v[1] * norm[1])) / delta)
    log_ratio = np.log(p / numerical) @ [1.0, -1.0]
    approx = np.interp(0.0, log_ratio, r)
    assert abs(zero - approx) < 1e-8
    val = delta * (probe**2 - zero**2)
    assert abs(val - np.interp(probe, r, log_ratio)) < 1e-8
    print(f"{width:8.2f} {zero:12.7f} {val:18.7f} {error:18.2e}")
    values.append(val)
assert values[0] > 0 > values[-1] and np.all(np.diff(values) < 0)
