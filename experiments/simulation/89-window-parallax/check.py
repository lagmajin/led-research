"""Front-facing pinhole control experiment, not the oblique render."""

import numpy as np

f = 960 / np.tan(np.deg2rad(69 / 2))
D = 10.6
b = 0.5


def pixel(x, z, c):
    return 960 + f * (x - c) / z


print("depth_m disparity_px card_error_px")
for d in [0, 1.2, 3.45, 5]:
    x = np.linspace(-3, 3, 101)
    card = x * D / (D + d)
    np.testing.assert_allclose(pixel(x, D + d, 0), pixel(card, D, 0))
    error = pixel(x, D + d, b) - pixel(card, D, b)
    expected = f * b * d / (D * (D + d))
    np.testing.assert_allclose(error, expected, rtol=0, atol=1e-12)
    print(f"{d:.2f} {expected:.5f} {np.max(abs(error)):.5f}")
assert expected > 20
# Best single plane for all depths, minimax in inverse distance
inv = (1 / D + 1 / (D + 5)) / 2
print(f"best_depth_m {1 / inv - D:.5f} worst_px {expected / 2:.5f}")
assert np.isclose(f * b * (1 / D - inv), expected / 2)
