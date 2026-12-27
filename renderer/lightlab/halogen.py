"""Gamma GU10 measured far-field spread on an equivalent 42 mm disk."""

import numpy as np
from . import NM, ROOT, WEIGHTS, gauss

folder = ROOT / "renderer/local-data/halogen114"


def prepare():
    import hashlib, urllib.request
    from PIL import Image

    folder.mkdir(exist_ok=True, parents=True)

    def fetch(name, suffix, digest):
        file = folder / name
        if not file.exists():
            url = "https://www.olino.org/wp-content/uploads/2009/02/gamma_35w_gu10_halogen_" + suffix
            data = urllib.request.urlopen(url, timeout=60).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(url)
            file.write_bytes(data)
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(file)
        return file

    ldt = fetch(
        "gamma-gu10.ldt",
        "eulumdat_c0_90degcw.ldt",
        "b9f15f65630e8c25573d8c907137216419254c24961cd502da28b2da768076a1",
    )
    chart = fetch(
        "gamma-spectrum.png",
        "powerspectrum.png",
        "d7f3784212870fef6b3f05387822a205a9a3ae6df0f0a5e183f350082c2df96a",
    )
    a = [s.strip() for s in ldt.read_text().splitlines() if s.strip()]
    assert float(a[15]) == 42 and float(a[28]) == 138
    im = np.asarray(Image.open(chart).convert("RGB"))
    nm = np.arange(390, 771, 10)
    values = []
    for w in nm:
        x = round(81 + (w - 380) * 694 / 400)
        y = np.where(np.all(im[38:383, x - 2 : x + 3] < 35, axis=2))[0] + 38
        assert y.size
        values.append((382 - np.median(y)) * 0.024 / 344)
    np.savez(
        folder / "spot.npz",
        angle=np.array(a[67:104], float),
        cd=np.array(a[104:141], float) * 0.138,
        nm=nm,
        s=values,
    )


class Halogen:
    radius = 0.021

    def __init__(self):
        with np.load(folder / "spot.npz") as z:
            self.angle, self.cd = z["angle"], z["cd"]
            raw = np.interp(NM, z["nm"], z["s"], left=0, right=0)
        self.raw = raw
        self.shape = raw / (raw @ WEIGHTS[:, 1])
        t = np.deg2rad(self.angle)
        self.flux = (
            2
            * np.pi
            * np.sum(
                self.cd[:-1] * np.cos(t[:-1])
                - self.cd[1:] * np.cos(t[1:])
                + np.diff(self.cd) / np.diff(t) * np.diff(np.sin(t))
            )
        )

    def surface(self, order):
        r, u = gauss(np.linspace(0, self.radius, 5), order)
        p, v = gauss(np.linspace(0, 2 * np.pi, 9), order)
        x, y = np.outer(np.cos(p), r), np.outer(np.sin(p), r)
        pos = np.stack([x, y, x * 0], -1).reshape(-1, 3)
        return pos, np.broadcast_to([0.0, 0.0, 1.0], pos.shape), np.outer(v, r * u).ravel()

    def luminance(self, xyz, omega, state):
        if state.hours or state.seconds or state.kelvin is not None:
            raise ValueError("uncalibrated state")
        mu = np.broadcast_arrays(np.asarray(omega)[..., 2], np.asarray(xyz)[..., 0])[0]
        cd = np.interp(np.degrees(np.arccos(mu.clip(-1, 1))), self.angle, self.cd)
        return state.scale * np.divide(
            cd, mu * np.pi * self.radius**2, out=np.zeros_like(mu, dtype=float), where=mu > 1e-12
        )

    def radiance(self, xyz, omega, nm, state):
        return self.luminance(xyz, omega, state)[..., None] * np.interp(
            nm, NM, self.shape, left=0, right=0
        )


if __name__ == "__main__":
    prepare()
