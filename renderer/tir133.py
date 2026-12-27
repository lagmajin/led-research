"""Estimate preceding event from vertex separation and #130's radial meniscus."""

import drjit as dr
import numpy as np
from candle128 import mi


def detector(level):
    r = np.linspace(0, 0.0454, 128)
    h = 0.00078 * np.i0(r / 0.0027) / np.i0(0.0445 / 0.0027)
    z, slope = mi.Float(h), mi.Float(np.gradient(h, r))

    def detect(si):
        w = si.to_world(si.wi)
        last = si.p + w * si.t
        x, y = last.x - 0.063, last.y + 0.088
        radius = dr.sqrt(x * x + y * y)
        i = mi.UInt32(dr.minimum(127, dr.round(radius * (127 / 0.0454))))
        g = dr.gather(mi.Float, slope, i)
        cosine = ((x * w.x + y * w.y) * (-g / dr.maximum(radius, 1e-7)) + w.z) * dr.rsqrt(1 + g * g)
        near = dr.abs(last.z - level - dr.gather(mi.Float, z, i)) < 0.00018
        return near & (radius < 0.0455) & (cosine > 0) & (1.333**2 * (1 - cosine * cosine) >= 1)

    return detect
