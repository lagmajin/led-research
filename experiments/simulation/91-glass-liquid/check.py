"""Direct transmitted beam without internally reflected paths, normal incidence."""

import numpy as np

air, glass, wine = 1.0, 1.52, 1.345


def R(a, b):
    return ((a - b) / (a + b)) ** 2


print("R_air_glass R_glass_wine R_air_wine")
print(*(f"{v:.8f}" for v in [R(air, glass), R(glass, wine), R(air, wine)]))
direct = (1 - R(air, glass)) ** 2 * (1 - R(glass, wine)) ** 2
gap = (1 - R(air, glass)) ** 4 * (1 - R(air, wine)) ** 2
assert 0 < gap < direct < 1
print("direct gap loss_pct")
print(f"{direct:.8f} {gap:.8f} {100 * (1 - gap / direct):.6f}")
print("mm trans_477.5 trans_595 trans_712.5")
for mm in (1.4, 2.7, 5.0):
    # Green glass, one ray traversing a cylindrical bottle through its centre.
    length = 2 * mm / 1000
    coeff = np.array([170.0, 44.0, 130.0])
    liquid = np.array([60.0, 48.0, 9.0])
    tau = coeff * length + liquid * (0.08 - length)
    expected = direct * np.exp(-tau)
    # Independent explicit sequence of interface transmission and segment loss.
    value = np.ones(3)
    for a, b, d, k in [
        (air, glass, length / 2, coeff),
        (glass, wine, 0.08 - length, liquid),
        (wine, glass, length / 2, coeff),
        (glass, air, 0.0, 0.0),
    ]:
        value *= 4 * a * b / (a + b) ** 2 * np.exp(-k * d)
    np.testing.assert_allclose(value, expected, rtol=1e-13, atol=0.0)
    print(f"{mm:.1f}", *(f"{v:.8f}" for v in value))

# Relative emission before flux normalization. No glass absorption in the neon model.
print("width_mm half_distance_mm mean_loss_pct")
for width in (0.038, 0.065, 0.093):
    x = np.arange(100000) * 1e-5
    half = width * np.sqrt(np.log(4.8 / np.log(2)))
    emission = np.exp(-4.8 * np.exp(-((x / width) ** 2)))
    assert abs(x[np.searchsorted(emission, 0.5)] - half) < 1e-5
    both = emission * emission[::-1]
    print(f"{1000 * width:.0f} {1000 * half:.5f} {100 * (1 - both.mean()):.5f}")
