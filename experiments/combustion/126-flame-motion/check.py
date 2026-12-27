"""Visibility of a moving flame behind a straight edge during a box shutter."""
import numpy as np

D, a, amplitude, hz = 0.60, 0.30, 0.005, 10.0
half_width = amplitude * (D - a) / a


def visibility(y, start, cycles):
    # Phases are in cycles. Visibility interval starts at the rising crossing.
    crossing = np.arcsin(np.clip(-y / half_width, -1, 1)) / (2 * np.pi)
    span = 0.5 - 2 * crossing

    def cumulative(t):
        periods, remainder = np.divmod(t - crossing, 1.0)
        return periods * span + np.minimum(remainder, span)

    return (cumulative(start + cycles) - cumulative(start)) / cycles


def midpoint(y, start, cycles, count):
    t = start[:, None] + (np.arange(count) + 0.5) * cycles / count
    flame = amplitude * np.sin(2 * np.pi * t)
    return ((D - a) * flame + a * y[:, None] > 0).mean(axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(126)
    y = rng.uniform(-half_width, half_width, 2048)
    start = rng.random(y.size)
    expected = 0.5 + np.arcsin(y / half_width) / np.pi
    assert np.allclose(visibility(y, start, 1), expected, atol=1e-14, rtol=0)
    assert np.allclose(visibility(np.array([-0.01, 0, 0.01]), 0, 1), [0, .5, 1])
    print("ms p95_1 max_1 p95_8 max_8 max_1024 (percentage points)")
    for cycles in (0.1, 0.5, 1, 8):
        v = visibility(y, start, cycles)
        errors = [100 * abs(midpoint(y, start, cycles, n) - v) for n in (1, 8, 1024)]
        e1, e8, dense = errors
        assert dense.max() <= 100 * np.ceil(cycles) / 1024 + 1e-10
        if cycles == 8:
            assert np.all((e8 == 100 * v) | (e8 == 100 * (1 - v)))
            assert e8.max() > 90
        if cycles == 1:
            assert e8.max() <= 100 / 8
        print(f"{1000*cycles/hz:g}", *(f"{x:.6f}" for x in (
            np.percentile(e1, 95), e1.max(), np.percentile(e8, 95), e8.max(), dense.max())))
