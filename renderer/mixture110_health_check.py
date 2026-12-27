"""Health controls use measured endpoint ratios, independent per source."""

import numpy as np
from copy import deepcopy
import sodium108, mixture110

cmf = np.loadtxt(
    sodium108.ROOT.parent / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
a = sodium108.load_spectrum()
w = np.arange(380.0, 781.0)
v = np.interp(w, a[:, 0], a[:, 1])
y = np.interp(w, cmf[:, 0], cmf[:, 2])
scale = sodium108.LUMENS / (
    sodium108.AREA * sodium108.angular_integral() * 683 * np.trapezoid(v * y, w)
)
shared = {
    "type": "regular",
    "wavelength_min": 380.0,
    "wavelength_max": 780.0,
    "values": ", ".join(map(str, v * scale)),
}
template = {
    "nightfill": {"scale": 0},
    "face108_0": {"emitter": {"nested_emitter": {"radiance": shared}}},
    "face108_1": {"emitter": {"nested_emitter": {"radiance": shared}}},
}


def make(health="fresh", sox="new"):
    scene = deepcopy(template)
    mixture110.apply(scene, "mixed", health, sox)
    out = []
    for n in (0, 1):
        rad = scene[f"face108_{n}"]["emitter"]["nested_emitter"]["radiance"]
        values = np.fromstring(rad["values"], sep=",")
        out.append(values)
    return out


base = make()
print("health led_ratio sox_ratio led_lm sox_lm")
for led, sox in [
    ("fresh", "new"),
    ("clean200a", "new"),
    ("dirty200a", "new"),
    ("fresh", "nominal5000"),
    ("dirty200a", "nominal5000"),
]:
    lps, white = make(led, sox)
    assert np.allclose(lps, base[0] * mixture110.SOX_HEALTH[sox])
    assert np.allclose(white, base[1] * mixture110.LED_HEALTH[led])
    print(
        led + "/" + sox,
        f"{mixture110.LED_HEALTH[led]:.9f}",
        f"{mixture110.SOX_HEALTH[sox]:.9f}",
        f"{sodium108.LUMENS * mixture110.LED_HEALTH[led]:.6f}",
        f"{sodium108.LUMENS * mixture110.SOX_HEALTH[sox]:.6f}",
    )
