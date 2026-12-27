"""Display transform only. Input is scene-linear Mitsuba RGB, no clipping in files."""

import numpy as np
from PIL import Image
from flame128_table import ref, folder

XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def adapt(kelvin):
    w = ref["xyz"](ref["planck"](ref["W"], kelvin))
    m = BRADFORD @ XYZ
    return np.linalg.inv(m) @ np.diag((m @ np.ones(3)) / (BRADFORD @ (w / w[1]))) @ m


def display(data, ev=0, white=3500, scatter=0.0015, convert=True):
    import cv2

    # Preserve negative sensor RGB until after chromatic adaptation.
    x = data @ np.float32(adapt(white).T) if white else data.copy()
    if scatter:
        # Two illustrative wings only, with reflected border extension.
        s = data.shape[1] / 1920
        blur = lambda sigma: cv2.GaussianBlur(x, (0, 0), sigmaX=sigma * s)
        x = (1 - scatter) * x + scatter * (0.75 * blur(6) + 0.25 * blur(25))
    x = x * (2.0**ev) * 75000
    Y = np.maximum(x @ np.float32(XYZ[1]), 0)
    # Bring out-of-gamut channels toward a neutral at fixed luminance.
    gain = Y / np.maximum(Y - np.minimum(x.min(2), 0), 1e-10)
    x = np.maximum(0, Y[..., None] + (x - Y[..., None]) * gain[..., None])
    # Shoulder in display RGB, smooth highlight desaturation.
    q = x**1.15
    q = q / (q + 1.0)
    srgb = np.where(q < 0.0031308, 12.92 * q, 1.055 * q ** (1 / 2.4) - 0.055)
    if not convert:
        return srgb
    return Image.fromarray(np.uint8(np.clip(srgb * 255 + 0.5, 0, 255)))


def save(name, im):
    im.save(folder / f"{name}.png")
    im.resize((800, 450), Image.Resampling.LANCZOS).save(folder / f"{name}-sm.png")
