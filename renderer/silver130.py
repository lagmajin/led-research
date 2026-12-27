"""Joined teaspoon in mm, converted to m at export. Synthetic polished silver."""

import numpy as np
import trimesh
from study128_materials import cache, obj, T


def mesh():
    from scipy.interpolate import PchipInterpolator

    # Bowl, neck, stem and rounded handle tip share full cross-sections.
    xs = np.array(
        [
            -20,
            -19,
            -16,
            -12,
            -8,
            -4,
            0,
            4,
            8,
            12,
            16,
            19,
            22,
            25,
            32,
            45,
            60,
            80,
            97,
            106,
            111,
            115,
            117,
            118,
        ]
    )
    widths = [
        0,
        4.6,
        8.8,
        11.4,
        12.8,
        13.2,
        13.1,
        12.4,
        11.1,
        9.1,
        6.4,
        4.4,
        3.2,
        2.9,
        2.65,
        2.6,
        2.8,
        3.3,
        4.9,
        5.9,
        6,
        5,
        3.3,
        0,
    ]
    heights = [
        7.45,
        6.76,
        4.9,
        2.95,
        1.55,
        0.72,
        0.43,
        0.69,
        1.49,
        2.85,
        4.8,
        6.5,
        7.7,
        8.4,
        9.2,
        9.0,
        7.5,
        4.2,
        1.45,
        1.04,
        1.13,
        1.36,
        1.58,
        1.7,
    ]
    thickness = [
        0,
        0.41,
        0.43,
        0.43,
        0.43,
        0.43,
        0.43,
        0.43,
        0.43,
        0.43,
        0.45,
        0.54,
        0.70,
        0.81,
        0.86,
        0.88,
        0.91,
        0.92,
        0.94,
        1.0,
        1.0,
        0.94,
        0.75,
        0,
    ]
    x = np.r_[
        -20 + np.geomspace(0.003, 1, 12)[:-1],
        np.arange(-19, 117, 0.25),
        118 - np.geomspace(1, 0.003, 12),
    ][:, None]
    w, h, t = [PchipInterpolator(xs, np.square(a))(x) ** 0.5 for a in (widths, heights, thickness)]
    phi = np.arange(128) * 2 * np.pi / 128
    y = w * np.cos(phi)
    blend = np.clip((x - 13) / 14, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2 * blend)
    z = h + y * y * (0.040 * (1 - blend) - 0.0045 * blend) + t * np.sin(phi)
    v = np.stack(np.broadcast_arrays(x, y, z), axis=-1).reshape(-1, 3)
    n = len(phi)
    i = np.arange(len(v)).reshape(-1, n)
    j = np.roll(i, -1, axis=1)
    a, b = i[:-1].ravel(), j[:-1].ravel()
    f = np.vstack(
        (
            np.c_[a, b, a + n],
            np.c_[b, b + n, a + n],
            np.c_[np.full(n, len(v)), j[0], i[0]],
            np.c_[np.full(n, len(v) + 1), i[-1], j[-1]],
        )
    )
    v = np.vstack((v, [-20, 0, 7.45], [118, 0, 1.7]))
    # Rest the bowl and the handle on the same plane by rotating the rigid spoon.
    lo, hi = -0.03, 0.03
    for _ in range(36):
        q = (lo + hi) / 2
        heights = v[:, 2] + v[:, 0] * q
        if heights[v[:, 0] < 30].min() < heights[v[:, 0] > 70].min():
            hi = q
        else:
            lo = q
    v[:, [0, 2]] = v[:, [0, 2]] @ np.array([[1, q], [-q, 1]]) / np.hypot(1, q)
    v[:, 2] -= v[:, 2].min()
    m = trimesh.Trimesh(v * 0.001, f, process=False)
    assert m.is_volume and abs(v[v[:, 0] > 70, 2].min()) < 1e-7
    return m


def change(s, mode):
    metal = dict(
        type="roughconductor",
        material="Ag",
        distribution="ggx",
        alpha=0.021 if mode != "shape" else 0.064,
    )
    if mode == "polish":
        for k in ["spoon_bowl", "spoon_handle"]:
            s[k]["bsdf"] = metal
        return
    del s["spoon_bowl"], s["spoon_handle"]
    m = mesh()
    v = m.vertices
    spec = obj(cache / "silver130.obj", v, m.faces, v[:, :2], m.vertex_normals)
    tr = T.translate([0.137, -0.146, 0.0]) @ T.rotate([0, 0, 1], 5.0)
    s["silver130"] = dict(**spec, to_world=tr, bsdf=metal)


if __name__ == "__main__":
    m = mesh()
    a = np.radians(5)
    v = m.vertices[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [0.074, -0.058]
    print(
        "volume cm3, min saucer axis mm, z min mm",
        m.volume * 1e6,
        np.linalg.norm(v, axis=1).min() * 1000,
        m.bounds[0, 2] * 1000,
    )
