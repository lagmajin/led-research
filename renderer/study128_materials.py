"""CC0 surface data and metric geometry for the paired lighting experiments."""

from functools import lru_cache
import numpy as np
from PIL import Image
import trimesh
from study128_fetch import base
from flame128 import mi, folder

if mi.variant() is None:
    mi.set_variant("scalar_rgb")
cache = folder / "objects"
cache.mkdir(exist_ok=True)
T = mi.ScalarTransform4f


def rgb(c):
    return dict(type="rgb", value=list(c))


def matte(c):
    return dict(type="diffuse", reflectance=rgb(c))


def coated(c, a=0.14):
    return dict(
        type="roughplastic", distribution="ggx", int_ior=1.49, alpha=float(a), diffuse_reflectance=rgb(c)
    )


def tex(f, raw=False):
    return dict(type="bitmap", filename=str(f.resolve()), raw=raw)


def source(name):
    if name == "potted_plant_02":
        return base.parent / "shop89" / name
    return base.parent / "shop90" / name if name == "croissant" else base / name


def material(name, which=None, kind="generic", normals=True):
    prefix = which or name
    root = source(name) / "textures"

    def match(k):
        return next(root.glob(prefix + "_" + k + "_*"), None)

    color = tex(match("diff"))
    arm = match("arm")
    if arm:
        rough = cache / (prefix + "-rough.png")
        metal = cache / (prefix + "-metal.png")
        if not rough.exists() or not metal.exists() or Image.open(rough).info.get("icc_profile"):
            with Image.open(arm) as f:
                Image.fromarray(np.asarray(f.getchannel("G"))).save(rough)
                Image.fromarray(np.asarray(f.getchannel("B"))).save(metal)
    else:
        rough = match("rough") or match("roughness")
    if kind == "glaze":
        bsdf = dict(
            type="roughplastic", alpha=0.046, distribution="ggx", diffuse_reflectance=color, int_ior=1.51
        )
    elif kind == "chalk":
        bsdf = dict(type="diffuse", reflectance=color)
    else:
        bsdf = dict(
            type="principled",
            base_color=color,
            metallic=tex(metal, True) if kind == "metal" and arm else 0.0,
            roughness=tex(rough, True) if rough else 0.6,
        )
    if normals and match("nor_gl"):
        bsdf = dict(type="normalmap", normalmap=tex(match("nor_gl"), True), bsdf=bsdf)
    return bsdf


def matref(scene, name, which=None, kind="generic", normals=True):
    key = "surf_" + (which or name) + "_" + kind + str(int(normals))
    if key not in scene:
        scene[key] = material(name, which, kind, normals)
    return dict(type="ref", id=key)


def obj(path, v, f, uv, n):
    """Unified position, normal, and UV indices. Faces always have positive winding."""
    import hashlib

    # Avoid stale geometry after changing a support, a mesh or its UVs. The OBJ
    # loader uses single precision and rejects strings that would underflow.
    v, uv, n = [np.ascontiguousarray(np.where(abs(a) < 1e-30, 0.0, a), np.float32) for a in (v, uv, n)]
    digest = hashlib.sha256()
    for a in (v, f, uv, n):
        digest.update(np.ascontiguousarray(a).tobytes())
    path = path.with_stem(path.stem + "-" + digest.hexdigest()[:16])
    if not path.exists():
        with path.open("w") as fp:
            np.savetxt(fp, v, fmt="v %.9g %.9g %.9g")
            np.savetxt(fp, uv, fmt="vt %.8g %.8g")
            np.savetxt(fp, n, fmt="vn %.8g %.8g %.8g")
            np.savetxt(fp, np.repeat(f + 1, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    return dict(type="obj", filename=str(path), flip_tex_coords=True)


@lru_cache(None)
def geometry(name):
    s = trimesh.load(source(name) / "scene.gltf", process=False)
    meshes = {}
    for n in s.graph.nodes_geometry:
        t, part = s.graph[n]
        mesh = s.geometry[part].copy().apply_transform(t)
        if name == "brass_candleholders":
            n = mesh.visual.material.name
        meshes[n] = (mesh, t[:3, 3])
    return meshes


@lru_cache(None)
def piece(name, key, refined=False):
    g, p = geometry(name)[key]
    if refined:
        from study128_surface import refine

        return refine(g)[0], p
    return g, p


def model(
    s, name, nodes, loc, angle=0, scale=1.0, kind="generic", pose="standing", flat=False, refined=False
):
    """Keep multipart pivots (lids, paper, hands) and place their common base on the support."""
    items = [piece(name, k, refined) for k in nodes]
    pivot = items[0][1].copy()
    if name == "brass_candleholders":
        pivot[0] = -0.4
        pivot[2] = 0
    if name.startswith("book_"):
        pivot[2] = 0.0195
    mat = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    if pose == "flatbook":
        mat = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
        pivot[1] = 0.1187
    if pose == "watch":
        mat = np.eye(3)
        pivot[:] = 0
    all_v = [(g.vertices - pivot) @ mat.T for g, _ in items]
    if name == "brass_candleholders":
        # Discard the authored candle mesh and sprite. Only the brass base is used.
        keep = np.max(items[0][0].vertices[items[0][0].faces, 1], axis=1) < 0.201
        all_v[0] = all_v[0][np.unique(items[0][0].faces[keep])]
    bottom = min(v[:, 2].min() for v in all_v)
    top = max(v[:, 2].max() for v in all_v)
    tr = (
        T.translate(list(loc))
        @ T.rotate([0, 0, 1], angle)
        @ T.scale(scale)
        @ T.translate([0, 0, -float(bottom)])
    )
    for (g, _), key in zip(items, nodes):
        path = cache / (name + "-" + key + "-" + pose + "-2.obj")
        mat_name = g.visual.material.name
        if mat_name.endswith("_glass"):
            bsdf = dict(type="thindielectric", int_ior=1.51)
        elif flat:
            bsdf = matte([0.34, 0.29, 0.22])
        else:
            kind1 = "chalk" if mat_name.endswith("_paper") else kind
            bsdf = matref(
                s,
                name,
                which=mat_name if name not in ("tea_set_01", "vintage_pocket_watch") else name,
                kind=kind1,
            )
        if mat_name.endswith("_leaves"):
            bsdf = dict(type="twosided", bsdf=bsdf)
        faces = g.faces[keep] if name == "brass_candleholders" else g.faces
        vert = (g.vertices - pivot) @ mat.T
        spec = obj(path, vert, faces, g.visual.uv, np.asarray(g.vertex_normals) @ mat.T)
        s["item_" + str(len(s))] = dict(**spec, to_world=tr, bsdf=bsdf)
    return float(loc[2] + (top - bottom) * scale)


def box(s, pos, size, bsdf, angle=0, r=0, tile=1.0, shift=(0.0, 0.0)):
    """Rounded rectangular prism; true circular edge fillets, local planar UVs."""
    transform = T.translate(list(pos)) @ T.rotate([0, 0, 1], float(angle))
    if not r and tile == 1.0:
        shape = dict(type="cube", to_world=transform @ T.scale(np.array(size) / 2))
    else:
        import hashlib

        key = hashlib.sha1(repr((tuple(size), r, tile, shift)).encode()).hexdigest()[:15]
        path = cache / f"round-{key}.obj"
        a = np.array(size, dtype=float) * 0.5
        r = min(float(r), float(min(a)) * 0.99)
        verts = []
        normals = []
        uvs = []
        faces = []
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            for side in (-1, 1):

                def ticks(x):
                    if not r:
                        return [-x, x]
                    chord = np.linspace(x - r, x, 5)
                    return np.r_[-chord[::-1], chord]

                u, v = np.meshgrid(ticks(a[i]), ticks(a[j]))
                p = np.empty((u.size, 3))
                p[:, i] = side * u.ravel()
                p[:, j] = v.ravel()
                p[:, k] = side * a[k]
                if r:
                    core = np.clip(p, -a + r, a - r)
                    n = p - core
                    n /= np.linalg.norm(n, axis=1, keepdims=True)
                    p = core + r * n
                else:
                    n = np.zeros_like(p)
                    n[:, k] = side
                idx = np.arange(u.size).reshape(u.shape) + sum(map(len, verts))
                a0, b, c, d = [
                    t.ravel() for t in (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1])
                ]
                faces.extend([np.c_[a0, b, c], np.c_[a0, c, d]])
                verts.append(p)
                normals.append(n)
                uvs.append(p[:, [i, j]] / tile + np.array(shift) + 0.5)
        shape = dict(
            **obj(path, np.vstack(verts), np.vstack(faces), np.vstack(uvs), np.vstack(normals)),
            to_world=transform,
        )
    s["block_" + str(len(s))] = dict(**shape, bsdf=bsdf)


def lathe(s, name, profile, pos, bsdf, segments=96, warp=0.0, melt=None):
    """Profile in (radius,height) from bottom centre to top centre."""
    import hashlib

    key = hashlib.sha1(repr((profile, segments, warp, melt, "drips1")).encode()).hexdigest()[:12]
    path = cache / f"{name}-closed-{key}.obj"
    ang = np.arange(segments) * 2 * np.pi / segments
    rows = []
    for r, z in profile:
        rr = max(r, 1e-7) * (1 + warp * (np.cos(ang * 3 + z * 19) + 0.4 * np.sin(ang * 9 + 0.32)))
        zz = z + warp * 0.04 * np.minimum(1.0, r / 0.008) * np.sin(ang * 3 + 0.4)
        if melt:
            # A tilted lip around a flat pool. Rounded rivulets confined to the
            # outer wall. No intersection with the empty flame enclosure.
            skin = np.clip((r - 0.0057) / 0.0016, 0.0, 1.0)
            edge = skin * np.exp(-((max(0.0, melt - z) / 0.009) ** 2))
            zz = z + edge * (
                0.00145 * np.cos(ang - 0.45)
                + 0.00048 * np.cos(ang * 4 + 1.8)
                + 0.00028 * np.sin(ang * 7 - 0.68)
                + 0.00014 * np.sin(ang * 13 + 2.0)
            )
            zz += np.zeros_like(ang)
            rr += edge * (0.00024 * np.sin(5 * ang + 0.83) + 0.00013 * np.cos(8 * ang - 0.12))
            for phi, length, width, bias in [
                (-0.81, 0.014, 0.00085, 0.11),
                (-2.62, 0.009, 0.00068, -0.07),
                (-0.65, 0.0042, 0.00048, 0.02),
            ]:
                dz = melt - z
                da = ang - phi + bias * np.clip(dz / length, 0.0, 1.0)
                dist = 2 * 0.0093 * np.sin(da / 2)
                bulge = np.exp(-(((dz - length + 0.0015) / 0.00135) ** 2))
                ribbon = np.exp(-0.5 * (dist / (width * (0.65 + 0.68 * bulge))) ** 2)
                extent = (1 + np.tanh((length - dz) / 0.00097)) * (1 + np.tanh(dz / 0.00052)) * 0.25
                rr += (
                    width
                    * (0.78 + 1.17 * bulge)
                    * ribbon
                    * extent
                    * np.clip((r - 0.0086) / 0.00068, 0.0, 1.0)
                )
        rows.append(np.c_[rr * np.cos(ang), rr * np.sin(ang), zz])
    v = np.vstack(rows)
    ix = np.arange(len(v)).reshape(len(rows), segments)
    a = ix[:-1].ravel()
    b = np.roll(ix[:-1], -1, axis=1).ravel()
    f = np.vstack([np.c_[a, b, b + segments], np.c_[a, b + segments, a + segments]])
    if profile[0][0] == 0 and profile[-1][0] == 0:
        v[:segments, :2] = 0
        v[-segments:, :2] = 0
        v[:segments, 2] = profile[0][1]
        v[-segments:, 2] = profile[-1][1]
    g = trimesh.Trimesh(v, f, process=True)
    g.update_faces(g.nondegenerate_faces(height=1e-10))
    g.remove_unreferenced_vertices()
    assert g.is_volume
    mesh = obj(path, g.vertices, g.faces, g.vertices[:, :2], g.vertex_normals)
    shape = dict(**mesh, to_world=T.translate(pos), bsdf=bsdf)
    s["lathe_" + str(len(s))] = shape
    return shape
