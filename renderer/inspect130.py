"""Probe the actual cup mesh and the renderer-returned ray origin."""

from table130 import liquid, base
from silver130 import mesh
from study128_contact import part
import numpy as np
import json

mi = base.mi


def inspect():
    s = dict(type="scene", lathe_dummy=dict(bsdf=dict(type="roughplastic")))
    liquid(s, 0.35)
    scene = mi.load_dict(s)
    r = np.linspace(0.00001, 0.0445, 100)
    xs, angles = np.meshgrid(r, np.arange(128) * np.pi / 64)
    x = 0.063 + xs * np.cos(angles)
    y = -0.088 + xs * np.sin(angles)
    si = scene.ray_intersect(
        mi.Ray3f(mi.Point3f(mi.Float(x.ravel()), mi.Float(y.ravel()), 0.2), mi.Vector3f(0, 0, -1))
    )
    assert np.all(np.asarray(si.is_valid()))
    d = si.spawn_ray(mi.Vector3f(0, 0, -1)).o - si.p
    shift = np.linalg.norm(np.array(d), axis=0)
    # Cup section at the boundary of the liquid sheet. Include the handle in the search.
    v, f = part("cup_small_01", -46, refined=True)
    h = 0.0528 + 0.00078 * np.i0(0.0454 / 0.0027) / np.i0(0.0445 / 0.0027)
    t = v[f]
    a = t.reshape(-1, 3)
    b = np.roll(t, 1, axis=1).reshape(-1, 3)
    mask = (a[:, 2] < h) & (b[:, 2] >= h)
    a, b = a[mask], b[mask]
    points = a + (b - a) * ((h - a[:, 2]) / (b - a)[:, 2])[:, None]
    radii = np.linalg.norm(points[:, :2], axis=1)
    inner = radii[radii < 0.047].max()
    outer = radii[radii > 0.047].min()
    assert inner < 0.0454 * np.cos(np.pi / 256) < 0.0454 < outer
    m = mesh()
    p = m.vertices * 1000
    a = np.deg2rad(5.0)
    xy = p[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [74.0, -58.0]
    plate, _ = part("saucer_circular_03", refined=True)
    clearance = np.linalg.norm(xy, axis=1).min() - 1000 * np.linalg.norm(plate[:, :2], axis=1).max()
    result = dict(
        samples=shift.size,
        shift_um=(np.percentile(shift, [0, 50, 100]) * 1e6).tolist(),
        radius_mm=[inner * 1000, 45.4, outer * 1000],
        clearance_mm=clearance,
        volume_cm3=m.volume * 1e6,
        contact_mm=[p[p[:, 0] < 30, 2].min(), p[p[:, 0] > 70, 2].min()],
    )
    print(result)
    (base.folder / "geometry130.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    inspect()
