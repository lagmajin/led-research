"""Xenon-like decaying flash and rolling-shutter row exposure."""

import numpy as np

# Hypothetical parameters; not measured.
N = 1080
readout = 0.010
exposure = 0.002
tau = 0.0002
Q = 1.0
rows = (np.arange(N, dtype=float) + 0.5) / N
start = rows * readout
end = start + exposure


def integral(a, b, t0):
    lo = np.maximum(a, t0)
    hi = np.maximum(b, t0)
    return np.where(
        b > t0, Q * (np.exp(-(lo - t0) / tau) - np.exp(-(hi - t0) / tau)), 0.0
    )


def numerical(a, b, t0, steps=4000):
    lo = np.maximum(a, t0)
    duration = np.maximum(0, b - lo)
    # Chunk independent shutter intervals to keep memory bounded.
    mids = (np.arange(steps, dtype=float) + 0.5) / steps
    out = np.empty_like(a)
    for i in range(0, len(a), 90):
        l = lo[i : i + 90, None]
        d = duration[i : i + 90, None]
        times = l + d * mids
        out[i : i + 90] = Q / tau * np.exp(-(times - t0) / tau).mean(1) * d[:, 0]
    return out


print(
    "flash_ms global_lux_s rolling_min rolling_max rolling_mean rows_below_1pct rows_above_99pct max_abs_diff"
)
for t0 in [0.001, 0.004, 0.009]:
    exact = integral(start, end, t0)
    numeric = numerical(start, end, t0)
    global_value = integral(
        np.array([t0 - exposure / 2]), np.array([t0 + exposure / 2]), t0
    )[0]
    assert np.max(np.abs(exact - numeric)) < 4e-7
    assert np.all((exact >= 0) & (exact <= Q + 1e-12))
    print(
        f"{t0 * 1000:.1f}",
        *(f"{v:.8f}" for v in (global_value, exact.min(), exact.max(), exact.mean())),
        int(np.sum(exact < 0.01 * Q)),
        int(np.sum(exact > 0.99 * Q)),
        f"{np.max(np.abs(exact - global_value)):.8f}",
    )
    assert np.max(np.abs(exact - global_value)) > 0.9
