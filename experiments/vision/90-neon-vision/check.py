"""Neon-axis modulation through the illustrative 88/89 scatter and display."""
import numpy as np

np.random.seed(90)  # All samples below are deterministic.
width = 5
rows, cols = 512, 1024
x = np.arange(cols)
y = np.arange(rows) - rows // 2
strip = (abs(y) <= width // 2).astype(float)
layers = [(0.945, 0), (0.028, 4), (0.017, 15), (0.010, 50)]
mod = 0.20


def kernel(sigma):
    if sigma == 0:
        return np.ones(1)
    t = np.arange(-4 * sigma, 4 * sigma + 1)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def contrast(samples):
    hi, lo = samples.max(), samples.min()
    return (hi - lo) / (hi + lo)


print("period_px offset_px mean_linear modulation_linear modulation_after_peak max_abs_error")
for period in [8, 32, 128, 512]:
    phase = 2 * np.pi * x / period
    src = strip[:, None] * (1 + mod * np.cos(phase))
    out = np.zeros_like(src)
    a, b = np.zeros(rows), np.zeros(rows)
    for weight, sigma in layers:
        k = kernel(sigma)
        r = len(k) // 2
        a_y = np.convolve(strip, k, mode="same")
        a += weight * a_y
        b += weight * a_y * (k @ np.cos(2 * np.pi * np.arange(-r, r+1) / period))
        # Independent construction by 2D cyclic convolution. The strip is
        # further from the top/bottom edge than the largest kernel radius.
        psf = np.zeros_like(src)
        psf[:len(k), :len(k)] = k[:, None] * k[None, :]
        psf = np.roll(psf, (-r, -r), axis=(0, 1))
        out += weight * np.fft.irfft2(np.fft.rfft2(src) * np.fft.rfft2(psf))
    np.testing.assert_allclose(out.sum(), src.sum(), rtol=1e-13)
    exact = a[:, None] + mod * b[:, None] * np.cos(phase)
    err = np.max(abs(out - exact))
    assert err < 1e-13
    for offset in [0, 12]:
        i = rows // 2 + offset
        mean = a[i] * 50
        m = mod * abs(b[i]) / a[i]
        display_m = m / (1 + mean * (1 - m**2))
        peak = out[i] * 50
        np.testing.assert_allclose(contrast(peak), m, atol=1e-12, rtol=0)
        np.testing.assert_allclose(contrast(peak / (1 + peak)), display_m, atol=1e-12, rtol=0)
        if offset == 0:
            assert m > 0.19 and display_m < 0.005
        if period == 8 and offset == 12:
            assert m < 0.001
        print(f"{period} {offset} {mean:.7f} {m:.7f} {display_m:.7f} {err:.2e}")
