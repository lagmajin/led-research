"""AMICA Tables 1-2, https://arxiv.org/abs/1401.7642. Pixel-space transfer."""

import numpy as np

ALPHA = np.array([1.85, 1.41, 1.28])
A = 1e-4 * np.array(
    [
        [10, 1.5, 0.6, 0.8, 0.7, 0.6],
        [10, 1.5, 0.3, 0.4, 0.4, 0.5],
        [10, 1.5, 0.3, 0.4, 0.4, 0.5],
    ]
)
SIG = np.array([8, 16, 32, 64, 110, 710])
MASS = A @ SIG * np.sqrt(2 * np.pi)


def filters(h, w):
    # Signed offsets on the doubled grid: exact finite-frame linear convolution.
    from scipy.fft import rfft2

    y, x = [np.minimum(np.arange(2 * n), 2 * n - np.arange(2 * n)) for n in (h, w)]
    r = np.hypot(y[:, None], x)
    for alpha, a, s in zip(ALPHA, A, MASS):
        core = np.exp(-alpha * r)
        core /= core.sum()
        total = (1 - s) * core
        for amp, d in zip(a, SIG):
            g = lambda t: np.exp(-0.5 * (t / d) ** 2)
            total += amp / (np.sqrt(2 * np.pi) * d) * np.outer(g(y), g(x))
        yield tuple(rfft2(k.astype("f"), workers=4) for k in (core, total))


def camera(img, kernels):
    from scipy.fft import rfft2, irfft2

    h, w, _ = img.shape
    result = [np.empty_like(img, dtype="f") for _ in range(2)]
    for c, pair in enumerate(kernels):
        f = rfft2(img[:, :, c].astype("f"), s=(2 * h, 2 * w), workers=4)
        for dst, k in zip(result, pair):
            dst[:, :, c] = irfft2(f * k, workers=4)[:h, :w]
    return result
