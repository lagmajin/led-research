"""Vertical support tests on the actual imported meshes (metres, Z up)."""

from functools import lru_cache
import numpy as np
from study128_materials import piece


def rotate(a, degrees):
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return a @ np.array([[c, s], [-s, c]])


@lru_cache(None)
def part(name, angle=0.0, scale=1.0, refined=False):
    family = "croissant" if name == "croissant" else "tea_set_01"
    mesh, origin = piece(family, name if name == "croissant" else family + "_" + name, refined)
    xyz = (mesh.vertices - origin)[:, [0, 2, 1]].copy()
    xyz[:, 1] *= -1
    xyz[:, 2] -= xyz[:, 2].min()
    xyz[:, :2] = rotate(xyz[:, :2], angle)
    return xyz * scale, mesh.faces


def support(triangles, xy, upper=True, partition=True):
    """Vertical rays. Evaluate barycentric coordinates of all nonvertical faces."""
    t = np.asarray(triangles, float)
    if partition and len(t) * len(xy) > 500000:
        # The union of the projected bounds in each bin is conservative.
        # All tests below it still use the original triangles.
        low, high = t[:, :, :2].min(1), t[:, :, :2].max(1)
        code = np.floor(xy / 0.006).astype(int)
        _, idx = np.unique(code, axis=0, return_inverse=True)
        out = np.full(len(xy), -np.inf if upper else np.inf)
        for i in range(idx.max() + 1):
            ids = np.flatnonzero(idx == i)
            pts = xy[ids]
            x, y = pts.min(0) - 1e-9
            X, Y = pts.max(0) + 1e-9
            mask = (high[:, 0] >= x) & (low[:, 0] <= X) & (high[:, 1] >= y) & (low[:, 1] <= Y)
            if mask.any():
                out[ids] = support(t[mask], pts, upper, False)
        return out
    p = t[:, 0, :]
    u, v = t[:, 1, :] - p, t[:, 2, :] - p
    den = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    ok = abs(den) > 1e-17
    p, u, v, den = (j[ok] for j in (p, u, v, den))
    out = np.empty(len(xy))
    for i in range(0, len(xy), 96):
        w = xy[i : i + 96]
        dx, dy = w[:, 0, None] - p[:, 0], w[:, 1, None] - p[:, 1]
        s = (dx * v[:, 1] - dy * v[:, 0]) / den
        b = (dy * u[:, 0] - dx * u[:, 1]) / den
        z = p[:, 2] + u[:, 2] * s + v[:, 2] * b
        valid = (s >= -1e-8) & (b >= -1e-8) & (s + b <= 1 + 1e-8)
        if upper:
            out[i : i + len(w)] = np.max(z, axis=1, where=valid, initial=-np.inf)
        else:
            out[i : i + len(w)] = np.min(z, axis=1, where=valid, initial=np.inf)
    return out


def bottom(part_name):
    return "saucer_circular_03" if part_name == "cup_small_01" else "plate_large_circular_03"


def plate_height(xy, angle, refined=False):
    v, f = part("plate_large_circular_03", refined=refined)
    return support(v[f], rotate(xy, -angle))


@lru_cache(None)
def offset(name, refined=False):
    scale = 0.71 if name == "croissant" else 1.0
    v, f = part(bottom(name), refined=refined)
    w, g = part(name, -7.0 if name == "croissant" else 0.0, scale, refined)
    # Any portion of the object above the highest point on the plate is clear.
    under = w[:, 2] < v[:, 2].max()
    plane = support(v[f], w[under, :2])
    h1 = np.max(plane - w[under, 2])
    low = w[g][np.any(under[g], axis=1)]
    floor = support(low, v[:, :2], False)
    h2 = np.max(v[:, 2] - floor)
    return float(max(h1, h2))


def liquid():
    """Radius that reaches the inside wall but remains inside the exterior."""
    v, f = part("cup_small_01")
    z = 0.0528
    edges = v[f][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
    a, b = edges[:, 0], edges[:, 1]
    mask = (a[:, 2] - z) * (b[:, 2] - z) < 0
    t = (z - a[mask, 2]) / (b[mask, 2] - a[mask, 2])
    p = a[mask] + t[:, None] * (b[mask] - a[mask])
    radii = np.linalg.norm(p[:, :2], axis=1)
    # Exclude handle. The two shells of this teacup have separate radius bands.
    print(
        "cup cross section radius mm",
        np.round(np.percentile(radii * 1000, [0, 5, 25, 50, 65, 75, 85, 100]), 4),
    )


if __name__ == "__main__":
    import json
    from study128_materials import folder

    contacts = {}
    for name, old in [("cup_small_01", 0.0032), ("croissant", 0.004)]:
        height = offset(name)
        print(name, "offset mm", height * 1e3, "estimated previous overlap mm", (height - old) * 1e3)
        assert 0.002 < height < 0.016
        height2 = offset(name, True)
        print(name, "refined offset mm", height2 * 1000)
        contacts[name] = dict(
            original_mm=old * 1000,
            offset_mm=height * 1e3,
            prior_overlap_mm=(height - old) * 1e3,
            refined_mm=height2 * 1000,
        )
        v, f = part(bottom(name))
        pts = np.random.default_rng(128).uniform(-0.065, 0.065, (1000, 2))
        assert np.array_equal(support(v[f], pts), support(v[f], pts, partition=False))
    liquid()
    tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 2.0]]])
    h = support(tri, np.array([[0.2, 0.35], [0.8, 0.8]]))
    assert abs(h[0] - 0.9) < 1e-12 and np.isneginf(h[1])
    (folder / "contacts.json").write_text(json.dumps(contacts, indent=2))
