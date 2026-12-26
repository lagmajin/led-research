"""A window into a 5 m deep cafe. Units are metres."""

from shop89_fetch import ROOT, ASSETS
import trimesh
import numpy as np


def build(scene, out, T, box, material, glass=False, filled=False):
    for key in list(scene):
        if key.startswith("bay") and key.split("_")[0] in (
            "bay3",
            "bay4",
            "bay5",
            "bay6",
        ):
            suffix = key.split("_")[1]
            if suffix.startswith(("1lit", "1item", "1shelf")) or suffix == "1":
                del scene[key]
    del scene["facade"]

    def wall(key, x, y, z, w, h, angle=0):
        scene[key] = dict(
            type="rectangle",
            to_world=T.translate([x, y, z])
            @ T.rotate([0, 0, 1], angle)
            @ T.rotate([1, 0, 0], 90)
            @ T.scale([w, h, 1]),
            bsdf=material("brick_wall_02", (w * 0.95, h)),
        )

    wall("upper", 0, 0, 5.13, 13, 2.87)
    wall("rear", 0, 5, 1.5, 4, 1.5)
    for i, d in enumerate((-1, 1)):
        wall("side" + str(i), 4 * d, 2.5, 1.5, 2.5, 1.5, -90 * d)
        wall("wing" + str(i), 8.5 * d, 0, 1.14, 4.5, 1.14)
    for i in range(5):
        box("pier" + str(i), [-4 + 2 * i, -0.06, 1.14], [0.11, 0.125, 1.14], 0.045)
    box("base", [0, 0, 0.11], [4, 0.23, 0.11], 0.08)
    box("floor", [0, 2.5, 0.06], [4, 2.5, 0.06], 0.26, 0.19)
    box("ceiling", [0, 2.5, 2.79], [4, 2.5, 0.08], 0.43)
    box("bar", [-1.5, 3.47, 0.60], [2.25, 0.37, 0.48], 0.075)
    box("bartop", [-1.5, 3.45, 1.1], [2.33, 0.48, 0.045], 0.34, 0.13)
    for j in range(65):
        box("slat" + str(j), [-3.7 + 0.069 * j, 3.09, 0.58], [0.021, 0.024, 0.45], 0.15)
    for j, z in enumerate((0.82, 1.33, 1.84)):
        box("rack" + str(j), [-1.4, 4.74, z], [2.42, 0.22, 0.025], 0.12)

    def light(key, x, y, z, w, h, power):
        scene[key] = dict(
            type="rectangle",
            to_world=T.translate([x, y, z])
            @ T.rotate([1, 0, 0], 180)
            @ T.scale([w, h, 1]),
            emitter=dict(
                type="area",
                radiance=dict(type="rgb", value=[power, power * 0.54, power * 0.23]),
            ),
        )

    for j, (x, y) in enumerate(
        [(-3, 1.2), (-1, 1.25), (2.93, 1.2), (-2.6, 3.45), (-0.6, 3.45), (2.35, 3.85)]
    ):
        scene["wire" + str(j)] = dict(
            type="cylinder", p0=[x, y, 1.94], p1=[x, y, 2.72], radius=0.009
        )
        scene["bulb" + str(j)] = dict(
            type="sphere",
            center=[x, y, 1.88],
            radius=0.103,
            emitter=dict(
                type="area", radiance=dict(type="rgb", value=[0.038, 0.019, 0.006])
            ),
        )
        light("pool" + str(j), x, y, 2.65, 0.43, 0.29, 0.004)
    for j in range(3):
        light("strip" + str(j), -1.4, 4.52, 1.29 + 0.51 * j, 2.35, 0.064, 0.021)
    groups = [
        [
            (-3, 1.2, 0.12, 78, 0.95),
            (-1, 1.2, 0.12, 104, 0.95),
            (3.02, 1.36, 0.12, 67, 0.95),
            (2.36, 3.69, 0.12, 105, 1),
        ],
        [
            (x, 4.69, z + 0.025, 0, 1)
            for z in (0.82, 1.33, 1.84)
            for x in (-3.18, -2.26, -1.45, -0.52, 0.44)
        ]
        + [(-3, 3.48, 1.145, 0, 1)],
        [
            (-2, 0.53, 0.12, 0, 1.36),
            (2.3, 0.42, 0.12, 95, 1.28),
            (1.39, 4.2, 0.12, 9, 1.8),
            (-0.02, 3.5, 1.145, 0, 0.84),
        ],
        [(x, 2.63, 0.12, 0, 1) for x in (-3.13, -2.17, -1.23, -0.25)],
    ]
    add_assets(scene, out, T, groups, glass, filled)


def add_assets(scene, out, T, groups, glass=True, filled=True):
    for index, positions in enumerate(groups):
        model = trimesh.load_scene(ROOT / ASSETS[index] / "scene.gltf")
        offset = model.bounds.mean(0)
        offset[1] = model.bounds[0, 1]
        for j, g in enumerate(model.dump()):
            mat = g.visual.material
            if mat.baseColorTexture is None:
                continue
            prefix = f"asset{index}_{j}"
            obj = out / (prefix + ".obj")
            tex = out / (prefix + ".png")
            mat.baseColorTexture.convert("RGB").save(tex)
            g.apply_translation(-offset)
            g.export(obj, write_texture=False)
            color = dict(type="bitmap", filename=str(tex.resolve()))
            if "glass" in mat.name:
                color = dict(type="rgb", value=[0.04, 0.075, 0.025])
            bsdf = dict(type="roughplastic", alpha=0.19, diffuse_reflectance=color)
            if filled and index in (0, 3):
                from shop91 import furniture

                bsdf = furniture(g, out, prefix, color) or bsdf
            if mat.doubleSided:
                bsdf = dict(type="twosided", bsdf=bsdf)
            if glass and "glass" in mat.name:
                tint = (
                    [0.53, 0.81, 0.42] if "green" in mat.name else [0.96, 0.985, 0.99]
                )
                bsdf = dict(
                    type="dielectric",
                    int_ior=1.52,
                    ext_ior=1.0,
                    specular_transmittance=dict(type="rgb", value=tint),
                )
            scene[prefix] = dict(
                type="shapegroup",
                shape=dict(type="obj", filename=str(obj.resolve()), bsdf=bsdf),
            )
            if filled and "glass" in mat.name:
                from shop91 import bottle

                bottle(scene, out, prefix, g, mat.name)
            for n, (x, y, z, angle, size) in enumerate(positions):
                transform = (
                    T.translate([x, y, z])
                    @ T.rotate([0, 0, 1], angle)
                    @ T.rotate([1, 0, 0], 90)
                    @ T.scale(size)
                )
                scene[f"{prefix}_{n}"] = dict(
                    type="instance",
                    to_world=transform,
                    shapegroup=dict(type="ref", id=prefix),
                )
