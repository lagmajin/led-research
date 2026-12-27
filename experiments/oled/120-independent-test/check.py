"""Synchronous rolling capture of a temporally modulated hypothetical OLED."""
import numpy as np

N = 512
F_HZ = 120.0
EXPOSURE_S = 1.0 / 360.0
MODULATION = 0.5
ROWS = (np.arange(N, dtype=np.float64) + .5) / N
SUBSAMPLES = 4096

def analytic(scan_periods):
    phase = 2 * np.pi * (1 - scan_periods) * ROWS
    return 1 + MODULATION * np.sinc(F_HZ * EXPOSURE_S) * np.cos(phase + np.pi * F_HZ * EXPOSURE_S)

def quadrature(scan_periods):
    row_time = ROWS / F_HZ
    t = (np.arange(SUBSAMPLES) + .5) / SUBSAMPLES * EXPOSURE_S
    return np.mean(1 + MODULATION * np.cos(2*np.pi*F_HZ*(row_time[:,None] + t[None,:] - scan_periods*ROWS[:,None]/F_HZ)), axis=1)

print('scan_periods mean min max rms_error_constant max_error_constant quadrature_max_abs_error')
for scan in (0, 1, -1, .5):
    exact = analytic(scan); numeric = quadrature(scan); err = exact - 1
    delta = np.max(np.abs(exact-numeric))
    assert delta < 2e-8
    assert np.all(exact >= 0)
    if scan == 1:
        assert np.ptp(exact) < 1e-14
    print(f'{scan:>5g} {exact.mean():.9f} {exact.min():.9f} {exact.max():.9f} {np.sqrt(np.mean(err*err)):.9f} {np.max(np.abs(err)):.9f} {delta:.3e}')
