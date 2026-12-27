"""Knife-edge shadow on a vertical receiver. SI units."""
import numpy as np

D, H = 0.60, 0.030
rng = np.random.default_rng(125)


def primitive(t):
    return t / (D * np.hypot(D, t))


def integral(lo, hi, z):
    return (primitive(hi - z) - primitive(lo - z)) / H


def visible(a, z):
    lower = np.clip(-a * z / (D - a), -H/2, H/2)
    return integral(lower, H/2, z)


def midpoint(a, z, n):
    h = (np.arange(n) + .5) * (H/n) - H/2
    ray = z[:, None] - h
    clear = h + ray*(a/D) > 0
    return np.mean(clear * D / (D**2 + ray**2)**1.5, axis=1)


print("a_m width_mm max4096_pp point_p95_pp point_max_pp visible_length_max_pp")
for a in (.06, .30, .54):
    width = H * (D-a)/a
    z = rng.uniform(-width/2, width/2, 4096)
    full = integral(-H/2, H/2, z)
    exact = visible(a, z) / full
    assert np.allclose(visible(a, np.array([-width/2, 0., width/2])),
                       [0., integral(0., H/2, 0.), integral(-H/2, H/2, width/2)])
    ref = np.concatenate([midpoint(a, zz, 4096) for zz in np.split(z, 64)])
    err = np.max(abs(ref/full - exact))*100
    pt = np.abs((z > 0) - exact)*100
    ramp = np.max(abs(.5 + z/width - exact))*100
    assert err < .014 and 49 < pt.max() < 50 and ramp < .4
    print(f"{a:.2f} {1000*width:.6f} {err:.6f} {np.percentile(pt,95):.6f} "
          f"{pt.max():.6f} {ramp:.6f}")
