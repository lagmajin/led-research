"""Optional cafe details and fixed-exposure discharge experiment."""

from pathlib import Path
import numpy as np
import trimesh


def details(scene, out, T, material):
    scene["floor"] = dict(
        type="rectangle",
        to_world=T.translate([0, 2.5, 0.12]) @ T.scale([4, 2.5, 1]),
        bsdf=material("wood_floor_worn", (3.2, 2.0)),
    )

    def place(name, g, x, y, z, angle, bsdf):
        file = out / (name + ".obj")
        g.export(file, write_texture=False)
        scene[name] = dict(
            type="obj",
            filename=str(file.resolve()),
            to_world=T.translate([x, y, z]) @ T.rotate([0, 0, 1], angle),
            bsdf=bsdf,
        )

    def prop(name, asset, x, y, z, angle):
        model = trimesh.load_scene(
            Path(__file__).parent / "local-data/shop90" / asset / "scene.gltf"
        )
        g = max(model.dump(), key=lambda m: m.extents[0])
        tex = out / (asset + ".png")
        g.visual.material.baseColorTexture.convert("RGB").save(tex)
        g.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        g.apply_translation([*(-g.bounds.mean(0)[:2]), -g.bounds[0, 2]])
        place(
            name,
            g,
            x,
            y,
            z,
            angle,
            dict(
                type="twosided",
                bsdf=dict(
                    type="diffuse",
                    reflectance=dict(type="bitmap", filename=str(tex.resolve())),
                ),
            ),
        )

    def ceramic(color):
        return dict(
            type="roughplastic",
            alpha=0.085,
            diffuse_reflectance=dict(type="rgb", value=color),
        )

    ivory = ceramic([0.78, 0.68, 0.53])
    for j, (x, y, z) in enumerate(
        [(-3, 1.2, 0.815), (-1, 1.2, 0.815), (3.02, 1.36, 0.815), (-1.43, 3.37, 1.145)]
    ):
        if j in [0, 2]:
            prop(
                "book" + str(j),
                "binder_notebook",
                x,
                y + 0.068,
                z,
                16 if j == 0 else -23,
            )
        else:
            plate = trimesh.creation.revolve(
                [
                    [0, 0],
                    [0.084, 0],
                    [0.126, 0.013],
                    [0.126, 0.018],
                    [0.09, 0.008],
                    [0, 0.008],
                ]
            )
            place("plate" + str(j), plate, x - 0.065, y, z, 0, ivory)
            prop("pastry" + str(j), "croissant", x - 0.065, y, z + 0.009, 32 * j)
        cx = x + (0.14 if j != 0 else -0.1)
        cy = y - 0.15
        cup = trimesh.creation.revolve(
            [
                [0, 0],
                [0.036, 0],
                [0.049, 0.093],
                [0.045, 0.093],
                [0.032, 0.009],
                [0, 0.009],
            ]
        )
        handle = trimesh.creation.torus(major_radius=0.026, minor_radius=0.005)
        handle.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        )
        handle.apply_translation([0.046, 0, 0.048])
        place(
            "cup" + str(j),
            trimesh.util.concatenate([cup, handle]),
            cx,
            cy,
            z,
            31 * j,
            ivory if j != 2 else ceramic([0.04, 0.23, 0.21]),
        )
        scene["coffee" + str(j)] = dict(
            type="disk",
            to_world=T.translate([cx, cy, z + 0.073]) @ T.scale(0.042),
            bsdf=ceramic([0.035, 0.01, 0.004]),
        )


def discharge(scene, out, polys, v, cycles):
    # Quantize the mean luminance over each short axial interval.
    bins = [[] for _ in range(7)]
    for i, line in enumerate(polys):
        distance = 0.0
        for p, q in zip(line, line[1:]):
            dx, dz = np.subtract(q, p)
            length = np.hypot(dx, dz)
            if length < 1e-8:
                continue
            n = int(np.ceil(length / 0.012))
            t = np.linspace(0, 1, n + 1)
            phi = np.arange(12) * np.pi / 6
            axis = np.array([dx, 0, dz])
            normal = np.array([-dz, 0, dx]) / length
            ring = 0.016 * (
                np.cos(phi)[:, None] * [0, 1, 0] + np.sin(phi)[:, None] * normal
            )
            points = np.array([p[0], -0.23, p[1]]) + t[:, None, None] * axis + ring
            a = np.arange(12)
            b = (a + 1) % 12
            faces = np.vstack([np.c_[a, b, a + 12], np.c_[b, b + 12, a + 12]])
            phase = (
                2 * np.pi * (distance + (np.arange(n) + 0.5) * length / n) / 0.18
                + i * 1.3
            )
            ids = np.rint(3 + 3 * np.sinc(length / n / 0.18) * np.cos(phase)).astype(
                int
            )
            for k in np.unique(ids):
                cells = np.flatnonzero(ids == k)
                bins[k].append(
                    trimesh.Trimesh(
                        points.reshape(-1, 3),
                        (faces + cells[:, None, None] * 12).reshape(-1, 3),
                        process=False,
                    )
                )
            distance += length
    base = scene.pop("neon")
    meshes = [trimesh.util.concatenate(parts) for parts in bins]
    areas = np.array([m.area for m in meshes])
    weights = 1 + 0.48 * np.sinc(cycles) * np.linspace(-1, 1, 7)
    scale = weights / (weights @ areas)
    assert np.isclose(scale @ areas, 1)
    for k, m in enumerate(meshes):
        f = out / f"band{k}.ply"
        m.export(f)
        entry = dict(type="ply", filename=str(f.resolve()), bsdf=base["bsdf"])
        if "emitter" in base:
            sp = dict(
                base["emitter"]["radiance"], values=", ".join(map(str, v * scale[k]))
            )
            entry["emitter"] = dict(type="area", radiance=sp)
        scene[f"band{k}"] = entry
    return float(areas.sum())
