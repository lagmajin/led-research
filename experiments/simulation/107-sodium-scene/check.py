import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
from sodium107_spectra import W, CMF, SODIUM, WHITE, PATCHES

ys = CMF[:, 1]
s = SODIUM @ ys
w = WHITE @ ys
assert np.isclose(s, w, rtol=1e-12)
assert np.all(SODIUM >= 0) and np.all(WHITE >= 0)
print("wave_min_nm wave_max_nm step_nm", int(W[0]), int(W[-1]), int(W[1] - W[0]))
print("normalization_Y sodium white", f"{s:.8f}", f"{w:.8f}")
print("patch sodium_reflectance white_reflectance sodium_over_white")
for name, r in PATCHES.items():
    sodium = (SODIUM * r) @ ys / s
    white = (WHITE * r) @ ys / w
    assert 0 <= sodium <= 1 and 0 <= white <= 1
    print(name, f"{sodium:.8f}", f"{white:.8f}", f"{sodium / white:.8f}")
assert ((SODIUM * PATCHES["blue"]) @ ys / s) < 0.05
assert ((SODIUM * PATCHES["red"]) @ ys / s) < ((SODIUM * PATCHES["yellow"]) @ ys / s)
