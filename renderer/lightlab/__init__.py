"""SI virtual photometry for unobstructed emitters. No renderer/GPU dependency."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CIE = np.loadtxt(ROOT / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv", delimiter=",")
NM = CIE[:, 0]
if not np.array_equal(NM, np.arange(360, 831)):
    raise ValueError("Expected 1 nm CIE 1931 grid")
# Trapezoid weights at 1 nm. W/nm -> photometric XYZ, Y in lumens.
WEIGHTS = 683 * CIE[:, 1:].copy()
WEIGHTS[[0, -1]] *= 0.5


@dataclass(frozen=True)
class State:
    seconds: float = 0.0
    kelvin: float | None = None
    hours: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        if (
            not np.isfinite([self.seconds, self.hours, self.scale]).all()
            or min(self.hours, self.scale) < 0
        ):
            raise ValueError("invalid emitter state")
        if self.kelvin is not None and (not np.isfinite(self.kelvin) or self.kelvin <= 0):
            raise ValueError("invalid temperature")


class Emitter(Protocol):
    def surface(self, order: int):
        """Return N positions in metres, N unit normals and N weights in m²."""
        ...

    def radiance(self, xyz, omega, nm, state: State):
        """Broadcast (...,3) surface points and unit outgoing directions to (...,W), W/(m² sr nm)."""
        ...


def unit(v):
    v = np.asarray(v, float)
    if v.shape[-1] != 3 or not np.all(np.isfinite(v)):
        raise ValueError("expected finite 3-vector")
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(r == 0):
        raise ValueError("zero direction")
    return v / r


def direction(theta, phi=0):
    """Degrees from +Z, azimuth +X toward +Y."""
    t, p = np.broadcast_arrays(np.deg2rad(theta), np.deg2rad(phi))
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)


def gauss(edges, order):
    x, w = np.polynomial.legendre.leggauss(order)
    a = np.asarray(edges[:-1])[:, None]
    half = np.diff(edges)[:, None] / 2
    return (a + half * (1 + x)).ravel(), (half * w).ravel()


class Lab:
    def __init__(self, source: Emitter, state=State(), order=4):
        self.source, self.state = source, state
        self.pos, self.normal, self.area = map(lambda x: np.asarray(x, float), source.surface(order))
        if (
            not all(np.isfinite(x).all() for x in (self.area, self.pos, self.normal))
            or self.pos.shape != self.normal.shape
            or self.pos.shape != (len(self.area), 3)
            or not self.area.size
            or self.area.ndim != 1
            or not np.all(self.area > 0)
            or not np.allclose(np.linalg.norm(self.normal, axis=1), 1)
        ):
            raise ValueError("invalid surface quadrature")
        self.visible = getattr(source, "visible", None)
        self.fast = getattr(source, "luminance", None)

    def luminance(self, xyz, omega):
        """cd/m². Optional analytic spectral integral for separable sources."""
        if self.fast is not None:
            return self.fast(xyz, omega, self.state)
        return self.source.radiance(xyz, omega, NM, self.state) @ WEIGHTS[:, 1]

    def spectrum(self, omega, nm=NM):
        """Directional spectroradiometer, W/(sr nm)."""
        w = unit(omega)[..., None, :]
        projected = np.maximum((self.normal * w).sum(-1), 0) * self.area
        if self.visible:
            projected *= self.visible(w)
        le = self.source.radiance(self.pos, w, np.asarray(nm), self.state)
        return (le * projected[..., None]).sum(-2)

    def scan(self, omega):
        """Return intensity (cd) and projected average luminance (cd/m²)."""
        w = unit(omega)[..., None, :]
        a = np.maximum((self.normal * w).sum(-1), 0) * self.area
        if self.visible:
            a *= self.visible(w)
        i = (self.luminance(self.pos, w) * a).sum(-1)
        ap = a.sum(-1)
        return i, np.divide(i, ap, out=np.full_like(i, np.nan), where=ap > 1e-14 * self.area.sum())

    def sphere(self, theta_step=5, phi_step=15, order=3):
        """Ideal integrating sphere via angular quadrature, lm."""
        if min(theta_step, phi_step) <= 0:
            raise ValueError("angular steps must be positive")
        t, tw = gauss(np.linspace(0, 180, int(np.ceil(180 / theta_step)) + 1), order)
        p, pw = gauss(np.linspace(0, 360, int(np.ceil(360 / phi_step)) + 1), order)
        tw = np.deg2rad(tw) * np.sin(np.deg2rad(t))
        pw = np.deg2rad(pw)
        total = 0.0
        for angle, weight in zip(p, pw):
            rays = direction(t, angle)
            batch = max(1, (65536 if self.fast else 4096) // len(self.area))
            for j in range(0, len(t), batch):
                total += weight * (tw[j : j + batch] @ self.scan(rays[j : j + batch])[0])
        return float(total)

    def lux(self, receiver, normal=(0, 0, -1), far=False):
        """Direct irradiance weighted by V(lambda). Point approximation uses origin."""
        q = np.asarray(receiver, float)
        n = unit(normal)
        if far:
            w = unit(q)
            return self.scan(w)[0] * np.maximum(0, -(n * w).sum(-1)) / (q * q).sum(-1)
        delta = q[..., None, :] - self.pos
        w = unit(delta)
        source = np.maximum(0, (w * self.normal).sum(-1))
        if self.visible:
            source *= self.visible(w, np.linalg.norm(delta, axis=-1))
        sensor = np.maximum(0, -(w * n[..., None, :]).sum(-1))
        return (self.luminance(self.pos, w) * source * sensor * self.area / (delta * delta).sum(-1)).sum(
            -1
        )
