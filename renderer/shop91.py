"""Experiment 91. Dimensions in metres, absorption in inverse metres."""

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline


def bottle(scene, out, key, source, kind):
    name = kind.split("_")[-1]
    height, glass, wine = {
        "green": (0.208, [170, 44, 130], [60, 48, 9]),
        "clear": (0.154, [3, 2, 3], [32, 16, 3]),
        "yellow": (0.188, [120, 25, 10], [6, 2, 1]),
        "orange": (0.131, [160, 80, 16], [75, 54, 8]),
    }[name]

    def medium(label, values):
        scene[key + label] = dict(
            type="homogeneous",
            albedo=0.0,
            sigma_t=dict(
                type="regular",
                wavelength_min=360.0,
                wavelength_max=830.0,
                values=", ".join(map(str, [values[0], *values, values[-1]])),
            ),
        )
        return dict(type="ref", id=key + label)

    solid = medium("glass", glass)
    fluid = medium("wine", wine)

    def cut(sign):
        v, f, _ = trimesh.intersections.slice_faces_plane(
            source.vertices,
            source.faces,
            np.array([0.0, sign, 0]),
            np.array([0.0, height, 0.0]),
        )
        return trimesh.Trimesh(v, f)

    lower = cut(-1.0).split(only_watertight=False, repair=False)
    assert len(lower) == 2
    wet, outer = sorted(lower, key=lambda m: m.bounds[0, 1], reverse=True)
    dry = trimesh.util.concatenate([outer, cut(1.0)])
    dry.merge_vertices()
    shell = trimesh.util.concatenate([dry, wet])
    shell.merge_vertices()
    assert shell.is_volume
    wet.invert()
    # Reverse the directed boundary edges to cap the liquid without duplicating its walls.
    edges = wet.edges[trimesh.grouping.group_rows(wet.edges_sorted, require_count=1)]
    rim = wet.vertices[edges[:, 0]]
    assert np.allclose(rim[:, 1], height)
    center = rim.mean(0)
    cap = trimesh.Trimesh(
        np.vstack([wet.vertices, center]),
        np.c_[edges[:, 1], edges[:, 0], np.full(len(edges), len(wet.vertices))],
    )
    fluid_mesh = trimesh.util.concatenate([wet, cap])
    fluid_mesh.merge_vertices()
    assert fluid_mesh.is_volume and (cap.face_normals[:, 1] > 0.99).all()
    print(name, "ml", fluid_mesh.volume * 1e6, "glass_ml", shell.volume * 1e6)
    group = dict(type="shapegroup")
    for part, g, ni, no, inside, outside in [
        ("dry", dry, 1.52, 1.0, solid, None),
        ("wet", wet, 1.345, 1.52, fluid, solid),
        ("top", cap, 1.345, 1.0, fluid, None),
    ]:
        file = out / (key + part + ".ply")
        g.export(file, vertex_normal=True)
        shape = dict(
            type="ply",
            filename=str(file.resolve()),
            bsdf=dict(type="dielectric", int_ior=ni, ext_ior=no),
            interior=inside,
        )
        if outside:
            shape["exterior"] = outside
        group[part] = shape
    scene[key] = group


def neon(scene, out, lines, spd, bend=True, dark=True):
    rng = np.random.default_rng(91)
    bins = [[] for _ in range(10)]
    for i, line in enumerate(lines):
        p = np.asarray(line)
        closed = np.allclose(p[0], p[-1])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], int(np.ceil(s[-1] / 0.007)) + 1)
        center = np.column_stack([np.interp(t, s, k) for k in p.T])
        if bend:
            if closed:
                center[:-1] = gaussian_filter1d(center[:-1], 4, axis=0, mode="wrap")
                center[-1] = center[0]
            else:
                center = gaussian_filter1d(center, 4, axis=0, mode="nearest")
                center[[0, -1]] = p[[0, -1]]

        def wander(step):
            u = np.linspace(0, t[-1], max(4, int(t[-1] / step) + 1))
            r = rng.uniform(-1, 1, len(u))
            r[0] = r[-1] = 0
            return CubicSpline(u, r, bc_type="natural")(t)

        drift = wander(0.23)
        depth = wander(0.31)
        variation = wander(0.13)
        tangent = np.gradient(center, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        if bend:
            center += 0.009 * drift[:, None] * np.c_[-tangent[:, 1], tangent[:, 0]]
        c = np.c_[center[:, 0], -0.23 + 0.006 * depth * bend, center[:, 1]]
        axis = np.gradient(c, axis=0)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        right = np.cross([0.0, 1.0, 0.0], axis)
        right /= np.linalg.norm(right, axis=1)[:, None]
        up = np.cross(axis, right)
        phi = np.arange(16) * np.pi / 8
        r = 0.016 * (1 + 0.085 * variation * bend)
        xyz = c[:, None, :] + r[:, None, None] * (
            np.cos(phi)[:, None] * right[:, None, :]
            + np.sin(phi)[:, None] * up[:, None, :]
        )
        a = np.arange(16)
        b = (a + 1) % 16
        faces = np.vstack([np.c_[a, b, a + 16], np.c_[b, b + 16, a + 16]])
        mid = (t[:-1] + t[1:]) / 2
        # Each stroked section ends at assumed electrode positions, even at a loop seam.
        widths = rng.uniform(0.038, 0.093, 2)
        d = np.minimum(mid / widths[0], (t[-1] - mid) / widths[1])
        tau = 4.8 * np.exp(-(d**2)) if dark else np.zeros_like(d)
        # Thin emitting cylinder proxy: projected mean brightness proportional to radius.
        values = np.exp(-tau) * (r[:-1] + r[1:]) / 0.032
        levels = np.array([0, 0.04, 0.13, 0.28, 0.5, 0.72, 0.88, 0.95, 1, 1.09])
        ids = np.argmin(abs(values[:, None] - levels), axis=1)
        for k in np.unique(ids):
            idx = np.flatnonzero(ids == k)
            mesh = trimesh.Trimesh(
                xyz.reshape(-1, 3),
                (faces + idx[:, None, None] * 16).reshape(-1, 3),
                process=False,
            )
            mesh.remove_unreferenced_vertices()
            bins[k].append(mesh)
    base = scene.pop("neon")
    meshes = {
        k: trimesh.util.concatenate(parts) for k, parts in enumerate(bins) if parts
    }
    weighted = sum(levels[k] * m.area for k, m in meshes.items())
    for k, m in meshes.items():
        f = out / f"tube{k}.ply"
        m.export(f)
        obj = dict(type="ply", filename=str(f.resolve()), bsdf=base["bsdf"])
        if k and "emitter" in base:
            obj["emitter"] = dict(
                type="area",
                radiance=dict(
                    base["emitter"]["radiance"],
                    values=", ".join(map(str, spd * levels[k] / weighted)),
                ),
            )
        scene[f"tube{k}"] = obj
    return sum(m.area for k, m in meshes.items() if k)


def furniture(g, out, prefix, color):
    # glTF metallic-roughness G channel is linear.
    mat = g.visual.material
    if mat.metallicRoughnessTexture is None:
        return None
    path = out / (prefix + "-rough.png")
    mat.metallicRoughnessTexture.getchannel("G").save(path)
    bsdf = dict(
        type="principled",
        base_color=color,
        roughness=dict(type="bitmap", raw=True, filename=str(path.resolve())),
    )
    metal = out / (prefix + "-metal.png")
    mat.metallicRoughnessTexture.getchannel("B").save(metal)
    if mat.normalTexture is not None:
        path = out / (prefix + "-normal.png")
        mat.normalTexture.convert("RGB").save(path)
        bsdf = dict(
            type="normalmap",
            normalmap=dict(type="bitmap", raw=True, filename=str(path.resolve())),
            bsdf=bsdf,
        )
    return bsdf


def lighting(scene, root):
    w = np.arange(380, 781)
    cmf = np.loadtxt(
        root.parent / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv",
        delimiter=",",
    )
    y = np.interp(w, cmf[:, 0], cmf[:, 2])
    for prefix, file, power in [
        ("bulb", "CIE_std_illum_A_1nm.csv", 0.022),
        ("pool", "hdm-kf55.csv", 0.0026),
        ("strip", "hdm-kf55.csv", 0.0135),
    ]:
        sp = np.loadtxt(root / "local-data" / file, delimiter=",")
        v = np.interp(w, sp[:, 0], sp[:, 1])
        v *= power * np.trapezoid(y, w) / np.trapezoid(v * y, w)
        for k, obj in scene.items():
            if k.startswith(prefix) and k[len(prefix) :].isdigit():
                obj["emitter"]["radiance"] = dict(
                    type="regular",
                    wavelength_min=380.0,
                    wavelength_max=780.0,
                    values=", ".join(map(str, v)),
                )


def relief(scene, root, out):
    from PIL import Image
    from scipy.ndimage import map_coordinates

    path = root / "local-data/outdoor87"
    h = np.asarray(Image.open(path / "brick91.png"), float) / 65535
    normals = (
        np.asarray(Image.open(path / "brick_wall_02_nor_gl_2k.jpg"), float) / 127.5 - 1
    )
    dy, dx = np.gradient(h, 2 / 2048)
    scales = []
    for j, g in enumerate((dx, -dy)):
        valid = (normals[:, :, 2] > 0.7) & (abs(g) < 12)
        slope = -normals[:, :, j][valid] / normals[:, :, 2][valid]
        scales.append(np.mean(g[valid] * slope) / np.mean(g[valid] ** 2))
    print("relief m/unit", scales)
    h = (h - h.mean()) * np.mean(scales)
    for k, width, height in [
        ("rear", 8, 3),
        ("side0", 5, 3),
        ("side1", 5, 3),
        ("upper", 26, 5.74),
    ]:
        wall = scene[k]
        # Coarser sampling for the broad exterior wall.
        columns = int(width / (0.018 if k == "upper" else 0.009)) + 1
        rows = int(height / 0.009) + 1
        u, v = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, rows))
        z = map_coordinates(
            h,
            [v * height / 2 * 2048 - 0.5, u * 0.475 * width * 2048 - 0.5],
            order=1,
            mode="grid-wrap",
        )
        idx = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
        faces = np.vstack(
            [
                np.c_[idx, idx + 1, idx + columns],
                np.c_[idx + 1, idx + 1 + columns, idx + columns],
            ]
        )
        # Original wall transform scales only x,y. Mitsuba PLY reads the supplied u,v.
        mesh = trimesh.Trimesh(
            np.c_[2 * u.ravel() - 1, 2 * v.ravel() - 1, z.ravel()], faces, process=False
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.c_[u.ravel(), v.ravel()])
        f = out / (k + ".ply")
        mesh.export(f, vertex_normal=True)
        scene[k] = dict(
            type="ply",
            filename=str(f.resolve()),
            to_world=wall["to_world"],
            bsdf=wall["bsdf"]["bsdf"],
        )
