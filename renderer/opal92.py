"""Diffuse globe with an offset point source and cavity return."""

import numpy as np
import trimesh


def apply(scene, T, out, panels=False):
    # Equal-area belts on the sphere. Positive z faces the socket.
    edges = np.linspace(-1, 1, 17)
    R = 0.103
    a = 0.38
    rho = 0.38

    def primitive(u):
        return (u - a) / np.sqrt(1 + a * a - 2 * a * u)

    weights = (1 - rho) * np.diff(primitive(edges)) / np.diff(edges) + rho
    assert np.isclose(weights.mean(), 1)
    # Merge equal bands across fixtures, so the number of emitters is independent of fixture count.
    rings = [[] for _ in weights]
    centers = []
    for i in range(6):
        bulb = scene.pop(f"bulb{i}")
        center = np.array(bulb["center"])
        centers.append(center)
        if i == 0:
            first_center = center.copy()
        scene[f"socket{i}"] = dict(
            type="cylinder",
            p0=center + [0, 0, 0.094],
            p1=center + [0, 0, 0.127],
            radius=0.035,
            bsdf=dict(type="roughconductor", material="Al", alpha=0.22),
        )
        scene[f"cap{i}"] = dict(
            type="disk",
            to_world=T.translate(center + [0, 0, 0.127]) @ T.scale(0.035),
            bsdf=dict(type="roughconductor", material="Al", alpha=0.22),
        )
        for k, (u, v) in enumerate(zip(edges, edges[1:])):
            z = np.linspace(u, v, 6)
            z = z[z <= 0.936]
            if k == 15:
                z = np.array([u, 0.91, 0.936])
            g = trimesh.creation.revolve(
                R * np.c_[np.sqrt(np.maximum(0.0, 1 - z * z)), z],
                sections=72,
                cap=False,
            )
            g.vertex_normals = g.vertices / R
            g.apply_translation(center)
            rings[k].append(g)
    sampling = weights * 0.45
    texture = None
    if isinstance(panels, tuple) and len(panels) == 5:
        if panels[4] == 98:
            from globe98 import build
        else:
            from globe97 import build

        rings, weights, sampling, texture = build(
            rings, centers, bulb["emitter"]["radiance"], panels[:4]
        )
    elif panels:
        from panels94 import split

        rings, weights, sampling = split(
            rings, weights, first_center, panels if isinstance(panels, tuple) else None
        )
    base = bulb["emitter"]["radiance"]
    spec = np.fromstring(base["values"], sep=",")
    for k, parts in enumerate(rings):
        path = out / f"globe{k}.ply"
        mesh = trimesh.util.concatenate(parts)
        mesh.vertex_normals = np.vstack([m.vertex_normals for m in parts])
        mesh.export(path, vertex_normal=True)
        scene[f"globe{k}"] = dict(
            type="ply",
            filename=str(path.resolve()),
            bsdf=dict(
                type="roughplastic", alpha=0.115, int_ior=1.52, diffuse_reflectance=0.32
            ),
            emitter=dict(
                type="area",
                radiance=texture
                if texture is not None
                else dict(base, values=", ".join(map(str, spec * weights[k]))),
                sampling_weight=float(sampling[k]),
            ),
        )
    for i in range(4):
        scene[f"coffee{i}"]["bsdf"] = dict(
            type="plastic",
            int_ior=1.333,
            ext_ior=1.0,
            diffuse_reflectance=dict(type="rgb", value=[0.035, 0.01, 0.004]),
        )
    for key, obj in scene.items():
        if key.startswith(("cup", "plate")):
            obj["bsdf"].update(alpha=0.045, int_ior=1.50)
        if key.startswith("strip") and key[5:].isdigit():
            obj["emitter"]["sampling_weight"] = 3.0
        if key.startswith("pool") and key[4:].isdigit():
            obj["emitter"]["sampling_weight"] = 1.3
    finish_assets(scene, out)


def finish_assets(scene, out):
    for key, obj in scene.items():
        if key.startswith(("asset0_", "asset3_")) and obj.get("type") == "shapegroup":
            bsdf = obj["shape"]["bsdf"]
            while "bsdf" in bsdf:
                bsdf = bsdf["bsdf"]
            if bsdf["type"] == "principled":
                from PIL import Image

                metal = out / (key + "-metal.png")
                paint = out / (key + "-finish.png")
                with Image.open(metal) as im:
                    im.point(lambda v: 0.4 * (255 - v)).save(paint)
                bsdf.update(
                    metallic=dict(
                        type="bitmap", filename=str(metal.resolve()), raw=True
                    ),
                    clearcoat=dict(
                        type="bitmap", filename=str(paint.resolve()), raw=True
                    ),
                    clearcoat_gloss=0.68,
                )
