"""Variants of the #128 table. Positions and optical coefficients in SI."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import candle128 as base
from study128_materials import obj, cache, T
from study128_contact import offset
import trimesh


def liquid(s, strength):
    # Only the top is a water-air transition. The opaque cup closes the sides and bottom.
    (key,) = [k for k, v in s.items() if k.startswith("lathe_") and v["bsdf"]["type"] == "roughplastic"]
    del s[key]
    z = offset("cup_small_01", True) + 0.0528
    n = 256
    phi = np.arange(n) * 2 * np.pi / n
    r = np.linspace(0.0005, 0.0454, 128)[:, None]
    h = 0.00078 * np.i0(r / 0.0027) / np.i0(0.0445 / 0.0027)
    v = np.stack(np.broadcast_arrays(r * np.cos(phi), r * np.sin(phi), h), axis=-1).reshape(-1, 3)
    v = np.vstack((v, [0, 0, 0]))
    i = np.arange(len(v) - 1).reshape(-1, n)
    j = np.roll(i, -1, axis=1)
    a, b = i[:-1].ravel(), j[:-1].ravel()
    f = np.vstack(
        (np.c_[a, a + n, b + n], np.c_[a, b + n, b], np.c_[np.full(n, len(v) - 1), i[0], j[0]])
    )
    g = trimesh.Trimesh(v, f, process=False)
    assert (g.face_normals[:, 2] > 0.90).all()
    spec = obj(cache / "liquid130.obj", v, f, v[:, :2], g.vertex_normals)
    mu = np.array([260, 172, 105, 58, 30, 17, 12, 10, 9, 8, 7], float) * strength
    medium = dict(
        type="homogeneous",
        albedo=0.0,
        sigma_t=dict(
            type="regular", wavelength_min=360.0, wavelength_max=830.0, values=",".join(map(str, mu))
        ),
    )
    s["liquid130"] = dict(
        **spec,
        to_world=T.translate([0.063, -0.088, z]),
        bsdf=dict(type="dielectric", int_ior=1.333, ext_ior=1.0),
        interior=medium,
    )


def run(a):
    cfg = json.loads((base.folder / "cafe-ch-test.json").read_bytes())
    for k in ["seconds", "setup"]:
        cfg.pop(k)
    cfg.update(
        name=a.name, blocks=a.blocks, spp=a.spp, width=a.width, seed=a.seed, tea=a.tea, metal=a.metal
    )
    if a.off:
        cfg["off"] = True
    if a.detail:
        cfg["detail"] = True

    def build(args):
        s = base.build(args)
        if args.tea:
            liquid(s, args.tea)
        if args.metal != "original":
            from silver130 import change

            change(s, args.metal)
        if a.detail:
            s["sensor"].update(
                to_world=T.look_at(
                    origin=[0.180, -0.427, 0.180], target=[0.103, -0.103, 0.037], up=[0, 0, 1]
                ),
                fov=35.0,
                focus_distance=0.359,
                aperture_radius=0.002,
            )
        if a.patch:
            if a.detail or a.width != 1920:
                raise ValueError("Use the master frame.")
            s["sensor"]["film"].update(
                crop_offset_x=912, crop_offset_y=672, crop_width=320, crop_height=128
            )
            args.patch = [912, 672, 320, 128]
        return s

    base.render(SimpleNamespace(**cfg), build)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--tea", type=float, default=0.0)
    p.add_argument("--metal", choices=["original", "polish", "shape", "silver"], default="original")
    p.add_argument("--blocks", type=int, default=48)
    p.add_argument("--seed", type=int, default=12800)
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--off", action="store_true")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--patch", action="store_true")
    a = p.parse_args()
    if (
        not a.name.replace("-", "").isalnum()
        or not 0 <= a.tea <= 10
        or a.blocks < 2
        or a.blocks % 2
        or a.spp < 1
        or a.width < 160
    ):
        p.error("invalid capture")
    run(a)
