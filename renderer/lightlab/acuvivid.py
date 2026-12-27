"""UL 11714176.22, absolute IES intensity and independently measured spectral shape."""

from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from . import NM, WEIGHTS, ROOT, gauss

if __package__.startswith("renderer."):
    from ..photometry import IESFullTypeC
    from ..fetch_acuvivid import specs
else:
    from photometry import IESFullTypeC
    from fetch_acuvivid import specs


class AcuVivid:
    size = np.array([11.75, 0.5]) * 0.0254

    def __init__(self, folder=None, *, contrast=0.0, lambert=False):
        # Optional zero-mean quadratic stress test; not a fitted spatial map.
        if not -0.5 <= contrast <= 1:
            raise ValueError("invalid contrast")
        self.contrast = contrast
        self.lambert = lambert
        folder = ROOT / "renderer/local-data" if folder is None else Path(folder)
        for _, _, name, digest in specs:
            path = folder / name
            if not path.exists():
                raise FileNotFoundError("Run python renderer/fetch_acuvivid.py first")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("unexpected data " + name)
        self.ies = IESFullTypeC(folder / "acuvivid.ies")
        tree = ET.parse(folder / "acuvivid.spdx")
        samples = tree.findall(".//{*}SpectralData")
        grid = np.array([float(x.attrib["wavelength"]) for x in samples])
        if not np.array_equal(grid, np.arange(350.0, 851.0)):
            raise ValueError("unexpected spectrum grid")
        self.spd = np.array([float(x.text) for x in samples])[10:481]
        self.xyz = self.spd @ WEIGHTS
        self.shape = self.spd / self.xyz[1]
        # Analytic integral of piecewise linear candela times sin(theta).
        t = np.deg2rad(self.ies.vertical)
        i = self.ies.values
        edges = i * np.cos(t)
        zones = edges[:, :-1] - edges[:, 1:] + np.diff(i, axis=1) * np.diff(np.sin(t)) / np.diff(t)
        self.flux = float(4 * np.trapezoid(zones.sum(1), np.deg2rad(self.ies.horizontal)))

    def surface(self, order):
        if order < 2:
            raise ValueError("order >= 2 required")
        x, u = gauss(np.linspace(-0.5, 0.5, 7) * self.size[0], order)
        y, v = gauss(self.size[1] * np.array([-0.5, 0.5]), order)
        a, b = np.meshgrid(x, y)
        pos = np.column_stack([a.ravel(), b.ravel(), np.zeros(a.size)])
        return pos, np.broadcast_to([0.0, 0.0, 1.0], pos.shape), np.outer(v, u).ravel()

    def luminance(self, xyz, omega, state):
        if state.kelvin is not None or state.seconds != 0 or state.hours != 0:
            raise ValueError(
                "Fixed-state measurement. Temperature, age and time response not calibrated."
            )
        w = np.asarray(omega)
        mu = w[..., 2]
        if self.lambert:
            cd = self.flux / np.pi * np.maximum(mu, 0.0)
        else:
            cd = self.ies.shape(w.reshape(-1, 3)).reshape(mu.shape) * self.ies.maximum
        x = np.asarray(xyz)[..., 0] / (self.size[0] / 2)
        profile = 1 + self.contrast * (3 * x * x - 1)
        return (
            state.scale
            * profile
            * np.divide(cd, mu * self.size.prod(), out=np.zeros_like(mu, dtype=float), where=mu > 1e-14)
        )

    def radiance(self, xyz, omega, nm, state):
        s = np.interp(nm, NM, self.shape, left=0.0, right=0.0)
        return self.luminance(xyz, omega, state)[..., None] * s
