"""Ideal two-sided Lambertian strips illuminating an opal shell. Coordinates in m."""

import numpy as np


def field(u, n=6):
    # Two 12 x 52 mm boards, equally bright on either side.
    normal = np.array([0.68, -0.7332121112, 0.0])
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1], normal[0], 0.0])
    a = (np.arange(n) + 0.5) / n - 0.5
    value = np.zeros(len(u))
    for delta in (-0.033, 0.033):
        for dx in a * 0.012:
            for z in a * 0.052:
                source = (delta + dx) * tangent + 0.058 * normal + [0, 0, 0.012 + z]
                d = u - source / 0.103
                r2 = np.sum(d * d, axis=1)
                value += 2 * np.abs(d @ normal) * np.sum(u * d, axis=1) / r2**2
    return 0.38 + 0.62 * value / (2 * n * n)


def split(rings, old, center, model=None):
    import trimesh

    g = trimesh.util.concatenate([a[0] for a in rings])
    normals = np.vstack([a[0].vertex_normals for a in rings])
    u = g.triangles_center - center
    u /= np.linalg.norm(u, axis=1)[:, None]
    power = sum(a[0].area * w for a, w in zip(rings, old))
    if model:
        if len(model) == 4:
            from model96 import project

            result = project(u, g.area_faces, *model)
        else:
            from model95 import project

            mode, phase, out = model
            result = project(u, g.area_faces, power, mode, phase, out)
        if result is None:
            raise SystemExit(0)
        label, y, scale, ref = result
    else:
        y = field(u)
        # Shared mesh, log luminance buckets with area-weighted means.
        label = np.minimum(
            31, (32 * np.log(y / y.min()) / np.log(y.max() / y.min())).astype(int)
        )
    parts = []
    weights = []
    areas = []
    for i in np.unique(label):
        mask = label == i
        inds, inv = np.unique(g.faces[mask].ravel(), return_inverse=True)
        part = trimesh.Trimesh(g.vertices[inds], inv.reshape(-1, 3), process=False)
        part.vertex_normals = normals[inds]
        copies = []
        for orig in rings[0]:
            sub = part.copy()
            sub.apply_translation(orig.vertices[0] - rings[0][0].vertices[0])
            sub.vertex_normals = normals[inds]
            copies.append(sub)
        parts.append(copies)
        weights.append(np.average(y[mask], weights=g.area_faces[mask]))
        areas.append(part.area)
    if model:
        sampling = np.bincount(label, g.area_faces * ref)
        return parts, np.array(weights) * scale, 7.2 * sampling / sampling.sum()
    weights = np.array(weights) * power / np.dot(areas, weights)
    assert np.isclose(np.dot(areas, weights), power, rtol=1e-10)
    print(
        "panel relative luminance",
        weights.min(),
        weights.max(),
        "integrated",
        power,
        flush=True,
    )
    return parts, weights, 7.2 * np.array(areas) * weights / power
