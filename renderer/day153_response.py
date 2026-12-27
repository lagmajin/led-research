"""Approximate the meter response to a scalar tabletop albedo multiplier."""

import numpy as np


def interpolate(black, half, nominal, q):
    q = np.asarray(q)
    if not np.all((q >= 0) & (q <= 1)):
        raise ValueError("Expected a reflectance multiplier in [0,1]")
    return (
        (1 - q) * black
        + q * nominal
        - 4 * q * (1 - q) * (0.5 * (black + nominal) - half)
    )


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).parent / "output153"
    data = np.loadtxt(path / "ablation.csv", delimiter=",").reshape(3, -1, 8)
    assert np.all(data[..., 2] == np.array([0, 0.5, 1])[:, None])
    assert np.all(data[..., [0, 1, 3, 4]] == data[:1, ..., [0, 1, 3, 4]])
    for i, q in enumerate([0, 0.5, 1]):
        assert np.allclose(interpolate(*data[:, :, 5:], q), data[i, :, 5:])
    import sys

    q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    out = data[0].copy()
    out[:, 2] = q
    out[:, 5:] = interpolate(*data[:, :, 5:], q)
    np.savetxt(path / f"estimate-{q}.csv", out, delimiter=",")
