"""Ideal circular aperture above a uniform circular detector."""

import numpy as np


def acceptance(angle, opening=2.5, slope=1.0):
    """angle in radians (0 to pi), opening and slope half angles in degrees."""
    if not 0 < slope < opening < 90:
        raise ValueError("invalid half angles")
    a = np.tan(np.deg2rad(opening))
    r = a - np.tan(np.deg2rad(slope))
    x = np.asarray(angle)
    d = np.clip(np.tan(np.minimum(x, np.pi / 2)), a - r, a + r)

    def segment(radius, other):
        t = np.arccos(np.clip((d * d + radius**2 - other**2) / (2 * d * radius), -1, 1))
        return radius**2 * (t - np.sin(t) * np.cos(t))

    f = (segment(a, r) + segment(r, a)) / (np.pi * r * r)
    return np.where(
        x <= np.deg2rad(slope), 1, np.where(x >= np.arctan(a + r), 0, np.clip(f, 0, 1))
    )
