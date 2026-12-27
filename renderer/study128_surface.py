"""Two midpoint refinements using the edge cubic of Curved PN Triangles.
Source of the edge construction: https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Vlachos01.pdf
The midpoint limit, repeated refinement and crease rule are additional approximations.
"""

import numpy as np
import trimesh


def shared_normals(v, f):
    # Smooth geometry across UV seams without ever blending the UV coordinates.
    positions, ids = np.unique(np.round(v, 9), axis=0, return_inverse=True)
    m = trimesh.Trimesh(positions, ids[f], process=False)
    return m, np.asarray(m.vertex_normals)[ids]


def refine(g, levels=2, limit=0.09):
    v = np.asarray(g.vertices, float)
    uv = np.asarray(g.visual.uv, float)
    f = np.asarray(g.faces)
    original, _ = shared_normals(v, f)
    worst = 1.0
    delta = []
    for level in range(levels):
        _, normal = shared_normals(v, f)
        index, ids = np.unique(
            np.sort(f[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2), axis=0, return_inverse=True
        )
        i, j = index.T
        d = v[j] - v[i]
        n0, n1 = normal[i], normal[j]
        dot = lambda a, b: np.sum(a * b, axis=-1, keepdims=True)
        bend = (dot(d, n1) * n1 - dot(d, n0) * n0) * 0.125
        # Preserve ridges on the thin lip and the narrow handle.
        gain = np.clip((dot(n0, n1) - 0.1) / 0.55, 0.0, 1.0)
        gain = np.minimum(
            gain,
            limit
            * np.linalg.norm(d, axis=1, keepdims=True)
            / np.maximum(1e-12, np.linalg.norm(bend, axis=1, keepdims=True)),
        )
        mids = 0.5 * (v[i] + v[j])
        _, group = np.unique(mids.round(10), axis=0, return_inverse=True)
        h = bend * gain
        a, b, c = f.T
        ab, bc, ca = (ids.reshape(-1, 3) + len(v)).T
        pieces = np.stack(
            [
                np.stack([a, ab, ca], axis=1),
                np.stack([ab, b, bc], axis=1),
                np.stack([ca, bc, c], axis=1),
                np.stack([ab, bc, ca], axis=1),
            ],
            axis=1,
        )
        old = np.cross(v[b] - v[a], v[c] - v[a])[:, None, :]
        # Inspect all four child facets, shortening the same shared edge on
        # both sides if a child would reverse orientation.
        for _ in range(12):
            vertices = np.vstack([v, mids + h])
            A, B, C = vertices[pieces].transpose(2, 0, 1, 3)
            ratio = (dot(np.cross(B - A, C - A), old) / np.maximum(dot(old, old), 1e-30))[..., 0]
            bad = np.any(ratio < 0.085, axis=1)
            if not bad.any():
                break
            h[np.isin(group, group[ids.reshape(-1, 3)[bad].ravel()])] *= 0.5
        assert not bad.any()
        worst = min(worst, float(ratio.min()))
        delta.extend(np.linalg.norm(h, axis=1).tolist())
        v = vertices
        f = pieces.reshape(-1, 3)
        uv = np.vstack([uv, (uv[i] + uv[j]) * 0.5])
    final, n = shared_normals(v, f)
    assert np.array_equal(g.vertices, v[: len(g.vertices)])
    assert np.array_equal(g.visual.uv, uv[: len(g.vertices)])
    assert final.is_volume and original.is_volume
    assert abs(final.volume / original.volume - 1) < 0.08
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=g.visual.material)
    result = trimesh.Trimesh(v, f, vertex_normals=n, visual=visual, process=False)
    return result, dict(
        faces=len(g.faces),
        refined=len(f),
        closed=bool(final.is_volume),
        min_projected_fraction=worst,
        delta_volume_percent=100 * (float(final.volume / original.volume) - 1),
        max_midpoint_mm=1000 * max(delta),
        max_edge_mm=1000 * float(original.edges_unique_length.max()),
        max_after_mm=1000 * float(final.edges_unique_length.max()),
    )


if __name__ == "__main__":
    from study128_materials import geometry, folder
    import json

    values = {}
    for family in ("tea_set_01", "croissant"):
        for key, (m, origin) in geometry(family).items():
            if any(
                k in key
                for k in (
                    "teapot_01",
                    "cup_small_01",
                    "saucer_circular_03",
                    "plate_large_circular_03",
                    "croissant",
                )
            ):
                _, v = refine(m)
                values[key] = v
                print(key, v, flush=True)
    (folder / "mesh-tests.json").write_text(json.dumps(values, indent=2))
