"""Spatially correlated noise under a hypothetical centre-surround filter."""
import numpy as np

N = 128
runs = 128
rng = np.random.default_rng(9201)
f = np.fft.fftfreq(N)
r2 = f[:, None]**2 + f[None, :]**2

def gauss(sigma_px):
    return np.exp(-2 * np.pi**2 * sigma_px**2 * r2)

def trial(label, rms, width, ppd):
    # Each real input pixel has unit variance. Orthonormal FFT preserves energy.
    g = gauss(width)
    g *= rms / np.sqrt(np.mean(g**2))
    h = gauss(.03 * ppd) - gauss(.12 * ppd)
    expected = np.mean((g * h)**2)
    # The symmetric operator is real. Trace of squared covariance gives variance.
    sd = np.sqrt(2 * np.sum((g * h)**4)) / N**2
    estimates = []
    for _ in range(runs):
        z = rng.normal(size=(N,N))
        noise = np.fft.ifft2(np.fft.fft2(z) * g).real
        response = np.fft.ifft2(np.fft.fft2(noise) * h).real
        estimates.append(np.mean(response**2))
    assert abs(np.mean(estimates) - expected) < 5 * sd / np.sqrt(runs)
    assert np.isclose(np.mean(g**2), rms**2)
    assert abs(np.std(estimates, ddof=1) / sd - 1) < .30
    print(f'{label} {ppd} {rms:.3f} {np.sqrt(expected):.7f} '
          f'{np.sqrt(np.mean(estimates)):.7f} {sd:.3e} '
          f'{np.std(estimates,ddof=1):.3e}')
    return np.sqrt(expected)

print('case px_per_deg in_RMS out_RMS MC_out_RMS sd_MSE MC_sd_MSE')
for ppd in (10,30,60,120):
    white = trial('white', .05, 0, ppd)
    smooth = trial('smooth', .03, 2, ppd)
    if ppd == 10:
        assert smooth < white
    if ppd == 60:
        assert smooth > white
        # For independent samples whose error power decreases as 1/spp.
        print(f'matched_response_sample_ratio_60 {(smooth/white)**2:.6f}')
