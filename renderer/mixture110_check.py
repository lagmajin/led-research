"""Detect accidental sharing of the two fixtures' spectral radiance dictionaries."""

import numpy as np
import sodium108, mixture110

cmf = np.loadtxt(
    sodium108.ROOT.parent / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
s = sodium108.load_spectrum()
w = np.arange(380.0, 781.0)
y = np.interp(w, cmf[:, 0], cmf[:, 2])
sp = np.interp(w, s[:, 0], s[:, 1])
val = 683 * np.trapezoid(sp * y, w)
scale = sodium108.LUMENS / (sodium108.AREA * sodium108.angular_integral() * val)
shared = {
    "type": "regular",
    "wavelength_min": 380.0,
    "wavelength_max": 780.0,
    "values": ", ".join(map(str, sp * scale)),
}
scene = {
    "nightfill": {"scale": 0},
    "face108_0": {"emitter": {"nested_emitter": {"radiance": shared}}},
    "face108_1": {"emitter": {"nested_emitter": {"radiance": shared}}},
}
print(
    "before_shared",
    int(
        scene["face108_0"]["emitter"]["nested_emitter"]["radiance"]
        is scene["face108_1"]["emitter"]["nested_emitter"]["radiance"]
    ),
)
before = shared["values"]
mixture110.apply(scene, "mixed")
r0 = scene["face108_0"]["emitter"]["nested_emitter"]["radiance"]
r1 = scene["face108_1"]["emitter"]["nested_emitter"]["radiance"]
assert r0 is not r1 and r0["values"] == before and r1["values"] != before
lum = []
for r in (r0, r1):
    v = np.array([float(x) for x in r["values"].split(",")])
    lum.append(
        683 * np.trapezoid(v * y, w) * sodium108.AREA * sodium108.angular_integral()
    )
assert np.allclose(lum, [sodium108.LUMENS] * 2, rtol=1e-12)
print("after_shared", int(r0 is r1))
print("distinct_spectra true")
print("sodium_model_lm", f"{lum[0]:.6f}", "led_model_lm", f"{lum[1]:.6f}")
