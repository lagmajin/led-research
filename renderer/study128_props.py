"""Secondary scale cues for a tabletop. Dimensions in metres."""

import numpy as np
import trimesh
from study128_materials import T, cache, matte, matref, coated, obj, model, box


def cloth(s, xy, angle, length=0.435, width=0.217, relaxed=False):
    # A folded napkin, nearly flat under the plate. Crenulation increases near its loose ends.
    nu, nv = 190, 98
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(-0.5, 0.5, nv))
    x, y = u * length, v * width
    edge = np.clip((abs(u) - 0.279) * 4.7, 0, 1) ** 2
    hem = 1.0 - np.abs(2 * v)
    z = 0.0025 + edge * (0.004 + 0.0028 * np.sin(150 * y + 8 * u) + 0.0035 * np.cos(96 * y - 7 * u))
    z += np.exp(-(((hem - 0.045) / 0.022) ** 2)) * 0.0011 + np.sin(u * 80 + 14) * 0.00018
    x += 0.003 * np.sin(20 * y + 4 * u) * edge
    y += 0.002 * np.sin(64 * x + 12 * v) + 0.005 * np.sin(31 * x - 2 * v) * edge
    if relaxed:
        # Sloping creases taper to a flat area below the foot of the plate.
        free = np.clip((np.hypot(x - 0.023, y - 0.008) - 0.043) / 0.066, 0.0, 1.0)
        free = free * free * (3 - 2 * free)
        z = 0.00268 + free * (0.00048 * np.cos(8 * u + 2 * v) + 0.00037 * np.sin(28 * v - 11 * u))
        for a, b, c, h, w in [
            (1.0, -0.63, -0.104, 0.0071, 0.012),
            (0.26, 1.0, -0.081, 0.0028, 0.007),
            (1.0, 0.32, 0.109, 0.0034, 0.009),
            (-0.67, 1.0, 0.014, 0.0019, 0.005),
        ]:
            z += free * h * np.exp(-(((a * x + b * y - c + 0.003 * np.sin(x * 45 + y * 29)) / w) ** 2))
        z += 0.00057 * np.exp(-(((hem - 0.045) / 0.017) ** 2))
        z = np.maximum(z, 0.0019)
    vert = np.c_[x.ravel(), y.ravel(), z.ravel()]
    idx = np.arange(nu * nv).reshape(nv, nu)
    a = idx[:-1, :-1].ravel()
    f = np.vstack([np.c_[a, a + 1, a + nu], np.c_[a + 1, a + 1 + nu, a + nu]])
    m = trimesh.Trimesh(vert, f, process=False)
    base = obj(
        cache / "linen-grid.obj",
        vert,
        f,
        np.c_[length * u.ravel(), width * v.ravel()] / 0.2707,
        m.vertex_normals,
    )
    transform = T.translate([*xy, 0]) @ T.rotate([0, 0, 1], angle)
    mat = matref(s, "rough_linen")
    for n in range(2):
        s[f"linen{n}"] = dict(
            **base,
            to_world=transform @ T.translate([0.002 * n, 0.001 * n, -0.0017 * n]),
            bsdf=dict(type="twosided", bsdf=mat),
        )
    # Two hem stitches along each long edge.
    for sign in (-1, 1):
        for i in [2, 4]:
            row = i if sign == -1 else nv - 1 - i
            for j in range(0, nu - 2, 2):
                p = vert[row * nu + j] + [0, 0, 0.00022]
                q = vert[row * nu + j + 1] + [0, 0, 0.00022]
                s["stitch_" + str(len(s))] = dict(
                    type="cylinder",
                    p0=list(p),
                    p1=list(q),
                    radius=0.00016,
                    bsdf=matte([0.55, 0.63, 0.71]),
                    to_world=transform,
                )


def spoon(s, xy, angle):
    # Double curved bowl with a shallow handle, no transparency tricks.
    tr = T.translate([*xy, 0.0]) @ T.rotate([0, 0, 1], angle)
    chrome = dict(type="roughconductor", material="Ag", alpha=0.064, distribution="ggx")
    # Parabolic spoon head with a rolled lip and a separate handle.
    radii = np.r_[np.linspace(0.001, 1, 18), 1.012, 1.019, 1.014, 1.0, np.linspace(0.96, 0.001, 18)]
    heights = 0.007 * radii**2 + np.r_[np.ones(18) * 0.001, 0.00081, 0.0005, 0.00025, 0.0, np.zeros(18)]
    # Revolve (radius,height) then nonuniformly scale the two axes.
    phi = np.arange(64) * np.pi / 32
    r = radii[:, None]
    v = np.stack(
        [
            0.020 * r * np.cos(phi),
            0.013 * r * np.sin(phi),
            np.broadcast_to(heights[:, None], (len(radii), 64)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    idx = np.arange(len(v)).reshape(-1, 64)
    i = idx[:-1].ravel()
    j = np.roll(idx[:-1], -1, axis=1).ravel()
    f = np.vstack([np.c_[i, i + 64, j], np.c_[j, i + 64, j + 64]])
    g = trimesh.Trimesh(v, f, process=False)
    bowl = obj(cache / "silver-spoon.obj", v, f, v[:, :2], g.vertex_normals)
    s["spoon_bowl"] = dict(**bowl, to_world=tr, bsdf=chrome)
    u = np.linspace(0, 1, 64)
    w = 0.0029 + 0.0025 * np.exp(-(((u - 0.93) / 0.18) ** 2))
    w *= np.sqrt(np.clip((1 - u) * 18, 1e-6, 1))
    z = 0.0073 + 0.0025 * np.sin(u * 4.5) - 0.003945 * u
    v = np.stack(
        [
            np.broadcast_to(0.019 + 0.099 * u[:, None], (len(u), 64)),
            w[:, None] * np.cos(phi),
            z[:, None] + 0.0009 * np.sin(phi),
        ],
        axis=-1,
    ).reshape(-1, 3)
    idx = np.arange(len(v)).reshape(-1, 64)
    i = idx[:-1].ravel()
    j = np.roll(idx[:-1], -1, axis=1).ravel()
    f = np.vstack([np.c_[i, j, i + 64], np.c_[j, j + 64, i + 64]])
    g = trimesh.Trimesh(v, f, process=False)
    handle = obj(cache / "silver-handle.obj", v, f, v[:, :2], g.vertex_normals)
    s["spoon_handle"] = dict(**handle, to_world=tr, bsdf=chrome)


def crumbs(s, xy, angle, z, refined=False, groups=False):
    from study128_contact import plate_height

    rng = np.random.default_rng(128)
    mat = coated([0.53, 0.225, 0.059], 0.32)
    if groups:
        pts = []
        # A broad scatter at the end of the pastry and two smaller clusters.
        for loc, sd, count in [
            ([0.06, -0.029], 0.009, 10),
            ([0.026, -0.044], 0.007, 6),
            ([-0.048, 0.041], 0.005, 4),
        ]:
            pts.extend(rng.normal(loc, sd, (count, 2)))
        pts = np.array([pt for pt in pts if np.linalg.norm(pt) < 0.085])
        heights = plate_height(pts, angle, refined)
        for j, (p, h) in enumerate(zip(pts, heights)):
            assert np.isfinite(h)
            r = rng.uniform(0.00039, 0.00134)
            scale = r * np.array(
                [rng.uniform(0.9, 1.8), rng.uniform(0.55, 0.82), rng.uniform(0.37, 0.82)]
            )
            tr = (
                T.translate([*(xy + p), z + h + scale[2]])
                @ T.rotate([0, 0, 1], rng.uniform(0.0, 180.0))
                @ T.scale(scale)
            )
            # A mesh is required for non-uniform scale under Mitsuba.
            if j == 0:
                m = trimesh.creation.icosphere(subdivisions=1)
                b = obj(cache / "flake.obj", m.vertices, m.faces, m.vertices[:, :2], m.vertex_normals)
            s["crumb_" + str(j)] = dict(**b, to_world=tr, bsdf=mat)
        return
    for j in range(31):
        phi = rng.uniform(-2.25, 0.72)
        d = rng.uniform(0.072, 0.090)
        r = rng.uniform(0.00036, 0.00165)
        p = d * np.array([np.cos(phi), np.sin(phi)])
        top = plate_height(np.array([p]), angle, refined)[0]
        assert np.isfinite(top)
        x, y = np.array(xy) + p
        s["crumb_" + str(j)] = dict(type="sphere", center=[x, y, z + top + r], radius=float(r), bsdf=mat)


def plant(s):
    wood = matref(s, "wood_table_001")
    box(s, [-0.765, 0.86, -0.124], [0.44, 0.43, 0.053], wood, r=0.004)
    for x in [-0.94, -0.59]:
        box(s, [x, 0.85, -0.44], [0.042, 0.29, 0.67], wood, r=0.004)
    model(
        s,
        "potted_plant_02",
        ["potted_plant_02_pot", "potted_plant_02_dirt", "potted_plant_02_leaves"],
        [-0.765, 0.86, -0.0975],
        angle=-43,
        scale=0.89,
    )
