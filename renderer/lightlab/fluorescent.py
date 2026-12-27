"""Pierson EL_NL_FL fixture aperture or hypothetical bare T5 cylinder."""

import numpy as np
from . import ROOT, NM, WEIGHTS, gauss

DATA = ROOT / "experiments/fluorescent/137-tube-lab"


class Fluorescent:
    def __init__(self, *, bare=False, depth=0.0, edge=0.06):
        a = np.fromstring((DATA / "fl.ies").read_text().split("TILT=NONE")[1], sep=" ")
        if list(a[3:7]) != [19, 7, 1, 2] or not np.array_equal(a[13:39], np.r_[0:91:5, 0:91:15]):
            raise ValueError("expected Philips LVW1067900 quadrant")
        self.cd = a[39:].reshape(7, 19) * a[2]
        self.bare = bare
        self.length, self.width = (1.45, 0.016) if bare else (a[8], a[7])
        self.flux = a[0] * a[1]
        if not (0 <= depth <= 1 and 0 < edge < self.length / 2):
            raise ValueError("invalid end profile")
        self.edge, self.depth = edge, depth
        nm, p = np.loadtxt(DATA / "fl.txt").T
        s = np.interp(NM, nm, p, left=0, right=0)
        self.shape = s / (s @ WEIGHTS[:, 1])

    def profile(self, x):
        u = np.clip((self.length / 2 - np.abs(x)) / self.edge, 0, 1)
        return (1 - self.depth * (1 - u) ** 2) / (1 - 2 * self.edge * self.depth / (3 * self.length))

    def intensity(self, w):
        x, y, z = np.moveaxis(np.asarray(w), -1, 0)
        t = np.clip(np.degrees(np.arccos(z.clip(-1, 1))) / 5, 0, 18)
        p = np.degrees(np.arctan2(abs(y), abs(x))) / 15
        i, j = np.minimum(p.astype(int), 5), np.minimum(t.astype(int), 17)

        def row(k):
            return self.cd[k, j] * (1 - (t - j)) + self.cd[k, j + 1] * (t - j)

        return (1 - (p - i)) * row(i) + (p - i) * row(i + 1)

    def surface(self, order):
        if order < 2:
            raise ValueError("order >= 2")
        h = self.length / 2
        x, u = gauss(np.r_[-h, np.linspace(-h + self.edge, h - self.edge, 25), h], order)
        if self.bare:
            a, v = gauss(np.linspace(0, 2 * np.pi, 17), order)
            n = np.stack([a * 0, np.sin(a), np.cos(a)], -1)
            q = n * self.width / 2
            v *= self.width / 2
        else:
            y, v = gauss(np.linspace(-0.5, 0.5, 5) * self.width, order)
            q = np.stack([y * 0, y, y * 0], -1)
            n = np.broadcast_to([0.0, 0.0, 1.0], q.shape)
        pos = q[:, None, :] + x[None, :, None] * [1, 0, 0]
        return (
            pos.reshape(-1, 3),
            np.broadcast_to(n[:, None, :], pos.shape).reshape(-1, 3),
            np.outer(v, u).ravel(),
        )

    def luminance(self, xyz, omega, state):
        if state.kelvin is not None or state.hours or state.seconds:
            raise ValueError("uncalibrated state")
        z = np.asarray(omega)[..., 2]
        if self.bare:
            base = np.full_like(z, self.flux / (np.pi**2 * self.length * self.width), dtype=float)
        else:
            base = np.divide(
                self.intensity(omega),
                z * self.length * self.width,
                out=np.zeros_like(z, dtype=float),
                where=z > 1e-12,
            )
        return state.scale * base * self.profile(np.asarray(xyz)[..., 0])

    def radiance(self, xyz, omega, nm, state):
        return self.luminance(xyz, omega, state)[..., None] * np.interp(
            nm, NM, self.shape, left=0, right=0
        )
