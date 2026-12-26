"""Exposure and cell averaging for a sinusoidal traveling wave."""

import numpy as np

a = 0.48
phi = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
# Renderer cells are at most 12 mm, wavelength 180 mm.
x = (np.arange(1024) + 0.5) / 1024 - 0.5
print("cycles signed_amplitude max_time_error cell_rms cell_max uniform_max")
for cycles in (0, 0.2, 0.5, 1.0, 1.5, 4.0):
    mean = a * np.sinc(cycles)
    numerical = a * np.cos(phi[:, None] - 2 * np.pi * cycles * x).mean(1)
    exact = mean * np.cos(phi)
    err = np.max(abs(exact - numerical))
    assert err < 1e-6
    cell = np.cos(phi) * np.sinc(12 / 180)
    error = mean * (np.rint(cell * 3) / 3 - cell)
    assert np.max(abs(error)) <= abs(mean) / 6 + 1e-14
    assert np.allclose(
        np.cos(phi[:, None] + 2 * np.pi * x * 12 / 180).mean(1), cell, atol=1e-8
    )
    print(
        f"{cycles:.1f} {mean:.7f} {err:.2e} {np.sqrt(np.mean(error**2)):.7f} {np.max(abs(error)):.7f} {np.max(abs(exact)):.7f}"
    )
    if cycles in (1, 4):
        assert np.max(abs(numerical)) < 1e-14
    if cycles == 0.2:
        assert np.max(abs(error)) < 0.075 < mean
