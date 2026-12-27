import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
import sodium108 as m

a = m.load_spectrum()
cmf = np.loadtxt(
    Path(__file__).resolve().parents[2] / "neon/74-neon/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
w = np.arange(380.0, 781.0)
spd = np.interp(w, a[:, 0], a[:, 1])
xyz = np.array(
    [np.trapezoid(spd * np.interp(w, cmf[:, 0], cmf[:, i]), w) for i in (1, 2, 3)]
)
xy = xyz[:2] / xyz.sum()
assert np.allclose(xy, [0.5735, 0.4247], atol=0.0001)
normalizer = m.LUMENS / (m.AREA * m.angular_integral() * 683 * xyz[1])
assert np.isclose(
    normalizer * m.AREA * m.angular_integral() * 683 * xyz[1], m.LUMENS, rtol=1e-12
)
# Independent midpoint rule for the angular integral.
mu = (np.arange(250000) + 0.5) / 250000
v = np.interp(np.degrees(np.arccos(mu)), m.ANGLES, m.VALUES) * np.minimum(1, mu / 0.1)
mid = 2 * np.pi * v.mean()
assert abs(mid / m.angular_integral() - 1) < 1e-7
scale = m.LUMENS / (12.25 * m.angular_integral())
print("wavelength_nm", int(w[0]), int(w[-1]), "step", int(w[1] - w[0]))
print("measured_xy", *(f"{x:.8f}" for x in xy))
print("angular_integral", f"{m.angular_integral():.8f}")
print(
    "target_lm",
    f"{m.LUMENS:.6f}",
    "reconstructed_lm",
    f"{normalizer * m.AREA * mid * 683 * xyz[1]:.6f}",
)
print("profile_normalization_factor", f"{scale:.8f}")
print("theta_deg reference_curve_cd_per_klm rendered_cd_per_klm")
for angle in [0, 30, 60, 70, 79, 90]:
    value = float(np.interp(angle, m.ANGLES, m.VALUES))
    rendered = value * scale * min(1, np.cos(np.deg2rad(angle)) / 0.1)
    print(f"{angle:3}", f"{value:.4f}", f"{rendered:.4f}")
