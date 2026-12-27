"""Two nominal 15 mm red neon tubes. Diffuse opaque sensitivity model."""

import numpy as np
from . import NM, ROOT, WEIGHTS, unit


class Neon:
    radius = 0.0075
    length = 0.48

    def __init__(self, *, bend=True, dark=True, rho=0.08, block=True, nx=64, na=16):
        if not 0 <= rho <= 0.5 or not block and rho:
            raise ValueError("invalid coupling")
        wave, s = np.loadtxt(ROOT / "renderer/local-data/getty-neon-reference.csv", delimiter=",").T
        assert np.array_equal(wave, NM) and s.min() >= 0
        self.shape = s / (s @ WEIGHTS[:, 1])
        self.bend, self.block = bend, block
        self.nx, self.na = nx, na
        h = self.length / 2
        x = ((np.arange(nx) + 0.5) / nx - 0.5) * self.length
        a = (np.arange(na) + 0.5) * 2 * np.pi / na
        x, a = np.meshgrid(x, a, indexing="ij")
        x, a = x.ravel(), a.ravel()
        self.side = np.repeat([-1.0, 1.0], len(x))
        x, a = np.tile(x, 2), np.tile(a, 2)
        y, m = self.center(x, self.side)
        self.pos = np.stack([x, y + self.radius * np.cos(a), self.radius * np.sin(a)], -1)
        raw = np.stack([-m * np.cos(a), np.cos(a), np.sin(a)], -1)
        self.normal = unit(raw)
        self.area = np.linalg.norm(raw, axis=1) * 2 * np.pi * self.radius * self.length / (nx * na)
        u = np.clip((h - abs(x) - 0.015) / 0.03, 0, 1)
        profile = u * u * (3 - 2 * u) if dark else np.ones_like(x)
        self.direct = profile * (193 * 2 * self.length / (np.pi * (profile @ self.area)))
        self.lv = self.direct.copy()
        self.flux = 193 * 2 * self.length
        self.intercept = 0.0
        if block:
            # Cosine kernel without area, symmetric under path reversal.
            n = len(x) // 2
            K = np.empty((n, n))
            for start in range(0, n, 128):
                sl = slice(start, min(start + 128, n))
                d = self.pos[n:] - self.pos[sl, None, :]
                r2 = np.einsum("ijk,ijk->ij", d, d)
                K[sl] = (
                    np.maximum(0, np.einsum("ijk,ik->ij", d, self.normal[sl]))
                    * np.maximum(0, -np.einsum("ijk,jk->ij", d, self.normal[n:]))
                    / (np.pi * r2**2)
                )

            def exchange(v):
                v = v * self.area
                return np.r_[np.einsum("ij,j->i", K, v[n:]), np.einsum("ij,i->j", K, v[:n])]

            self.intercept = exchange(np.ones_like(x))
            assert self.intercept.max() < 1
            for _ in range(12):
                self.lv = self.direct + rho * exchange(self.lv)
            self.flux = np.pi * ((self.lv * (1 - self.intercept)) @ self.area)
            self.balance = (
                self.flux
                + np.pi * (1 - rho) * ((self.lv * self.intercept) @ self.area)
                - 193 * 2 * self.length
            )

    def center(self, x, side):
        if not self.bend:
            return side * 0.0225, 0 * x
        k = 2 * np.pi / self.length
        t = k * x + 0.9 * side
        return side * 0.0225 + 0.004 * np.sin(t) + 0.001 * np.sin(2 * t + 0.5), k * (
            0.004 * np.cos(t) + 0.002 * np.cos(2 * t + 0.5)
        )

    def surface(self, order):
        # Fixed radiosity mesh. Refine via nx and na together.
        return self.pos, self.normal, self.area

    def visible(self, w, limit=np.inf):
        if not self.block:
            return True
        # Both swept tubes stay outside the open central strip.
        if np.ndim(limit) and np.all(abs(self.pos[:, 1] + w[..., 1] * limit) < 0.009999):
            return True
        return self._visibility(w, limit)

    def _visibility(self, w, limit):
        # Intersect the other swept tube using updated local tangents.
        dx, dy, dz = np.moveaxis(w, -1, 0)
        x, y, z = self.pos.T
        q = x
        for _ in range(3 if self.bend else 1):
            c, m = self.center(q, -self.side)
            offset = y - c - m * (x - q)
            v = dy - m * dx
            den = np.maximum(v * v + dz * dz, 1e-24)
            t = -(offset * v + z * dz) / den
            q = np.clip(x + t * dx, -self.length / 2, self.length / 2)
        disc = (self.radius**2 - (offset + t * v) ** 2 - (z + t * dz) ** 2) / den
        dt = np.sqrt(np.maximum(0, disc))

        def hit(s):
            return (s > 0) & (s < limit) & (abs(x + s * dx) <= self.length / 2)

        return ~((disc >= 0) & (hit(t - dt) | hit(t + dt)))

    def luminance(self, xyz, omega, state):
        if state.kelvin is not None or state.seconds or state.hours:
            raise ValueError("uncalibrated state")
        # Nearest radiosity patch in swept coordinates.
        if xyz is self.pos:
            return state.scale * self.lv
        x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
        side = np.where(y > 0, 1, -1)
        a = np.arctan2(z, y - self.center(x, side)[0]) % (2 * np.pi)
        j = np.clip(((x / self.length + 0.5) * self.nx).astype(int), 0, self.nx - 1)
        return (
            state.scale
            * self.lv[
                ((side > 0) * self.nx + j) * self.na + (a * self.na / (2 * np.pi)).astype(int) % self.na
            ]
        )

    def radiance(self, xyz, omega, nm, state):
        return self.luminance(xyz, omega, state)[..., None] * np.interp(
            nm, NM, self.shape, left=0, right=0
        )
