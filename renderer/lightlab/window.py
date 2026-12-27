"""Horizontal illuminance on the centreline of a vertical 2 m by 1.5 m window."""

import numpy as np
from . import ROOT, gauss

bands = np.loadtxt(
    ROOT / "experiments/simulation/71-directional-window-brdf/window_tau.csv", delimiter=",", skiprows=1
)


def tau(theta):
    return bands[np.searchsorted(bands[:, 1], theta).clip(0, len(bands) - 1), 2]


def daylight(distance, altitude, dni=80000, sky_lux=10000, order=40):
    # Window relative to sensor: y in [-1,1], height .2 to 1.7 metres.
    x = np.asarray(distance, float)
    if np.any(x <= 0) or not 0 < altitude < 90 or min(dni, sky_lux) < 0:
        raise ValueError("invalid daylight geometry")
    y, wy = gauss([0, 1], order)
    z, wz = gauss([0.2, 1.7], order)
    h2 = y[:, None] ** 2 + z**2
    r2 = x[..., None, None] ** 2 + h2
    T = tau(np.degrees(np.arctan2(np.sqrt(h2), x[..., None, None])))
    sky = 2 * sky_lux / np.pi * x * np.sum(T * z * np.outer(wy, wz) / r2**2, axis=(-2, -1))
    # Uniform solar disk in slope space. Normalized to direct normal illuminance.
    a = np.deg2rad(altitude)
    t, w = gauss([-np.pi / 2, np.pi / 2], 3 * order)
    v = np.tan(np.deg2rad(0.266)) * np.sin(t)
    vertical = np.sin(a) + v * np.cos(a)
    front = np.cos(a) - v * np.sin(a)
    if np.any(front <= 0):
        raise ValueError("sun crosses grazing angle")
    zhit = x[..., None] * vertical / front
    if np.max(x) * 0.0047 / front.min() >= 1:
        raise ValueError("disk may cross side jamb")
    sun = dni * np.sum(
        ((zhit >= 0.2) & (zhit <= 1.7))
        * vertical
        * tau(altitude + np.degrees(np.arctan(v)))
        * w
        * 2
        * np.cos(t) ** 2
        / np.pi,
        axis=-1,
    )
    return sun, sky
