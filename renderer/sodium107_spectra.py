"""Two spectra and ideal diffuse material reflectances on a common 1 nm grid."""

import numpy as np
from pathlib import Path

W = np.arange(380.0, 781.0)
CIE = np.loadtxt(
    Path(__file__).resolve().parent.parent
    / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
CMF = np.column_stack([np.interp(W, CIE[:, 0], CIE[:, i]) for i in (1, 2, 3)])


def gaussian(mu, sigma):
    return np.exp(-0.5 * ((W - mu) / sigma) ** 2)


# Broadened 1 nm Gaussian components approximate the sodium doublet on a 1 nm grid.
SODIUM = (2 * gaussian(589.0, 1.0) + gaussian(589.6, 1.0)) / 3
# A synthetic broad white source, not a measured LED.
WHITE = 0.30 * gaussian(450, 21) + 0.70 * gaussian(560, 67)
WHITE *= (SODIUM @ CMF[:, 1]) / (WHITE @ CMF[:, 1])

PATCHES = {
    "blue": 0.04 + 0.75 * gaussian(455, 32),
    "green": 0.04 + 0.75 * gaussian(535, 36),
    "red": 0.04 + 0.75 * gaussian(630, 35),
    "yellow": 0.04 + 0.75 * gaussian(580, 30),
    "neutral": np.full_like(W, 0.50),
}
